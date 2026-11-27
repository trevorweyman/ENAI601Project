
import os
import cv2
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

import Preprocessing


def calculate_volume_proxy(tracing):
    """
    Calculate LV geometric volume proxy using the Method of Discs.

    Row 0: Major-axis segment.
    Rows 1-20: Short-axis diameter segments.

    Returns:
        Volume proxy in pixel-based cubic units (px^3).
    """

    tracing = np.asarray(tracing, dtype=np.float32)

    if tracing.shape != (21, 4):
        raise ValueError(
            f"Expected tracing shape (21, 4), got {tracing.shape}"
        )

    if not np.isfinite(tracing).all():
        raise ValueError("Tracing contains NaN or infinite coordinates.")

    # Calculate major-axis length
    major_axis = tracing[0]

    L = np.linalg.norm(
        major_axis[2:4] - major_axis[0:2]
    )

    # Calculate the 20 short-axis diameters
    diameters = tracing[1:]

    diameter_lengths = np.linalg.norm(
        diameters[:, 2:4] - diameters[:, 0:2],
        axis=1
    )

    K = len(diameter_lengths)

    if L <= 0 or np.any(diameter_lengths <= 0):
        raise ValueError("Tracing contains zero-length segments.")

    # Method of Discs
    volume = (np.pi * L / (4 * K)) * np.sum(
        diameter_lengths ** 2
    )

    return float(volume)


class EchoNetDataset(Dataset):
    """
    Loads EchoNet-Dynamic videos and their expert annotations.

    Filtering criteria:
    - Exactly two valid annotated frames per video.
    - Each valid annotation must have shape (21, 4).

    ED and ES are inferred using geometric volume proxies.
    """

    def __init__(self, dataset_path, split="TRAIN"):

        self.dataset_path = dataset_path
        self.split = split.upper()

        filelist_path = os.path.join(
            dataset_path, "FileList.csv"
        )

        volume_tracings_path = os.path.join(
            dataset_path, "VolumeTracings.csv"
        )

        file_list = pd.read_csv(filelist_path)

        file_list["Split"] = (
            file_list["Split"].astype(str).str.upper()
        )

        self.df = file_list[
            file_list["Split"] == self.split
        ].copy().reset_index(drop=True)

        volume_tracings = pd.read_csv(volume_tracings_path)

        volume_tracings["FileName"] = (
            volume_tracings["FileName"]
            .astype(str)
            .str.replace(r"\.avi$", "", regex=True)
        )

        volume_tracings = volume_tracings[
            volume_tracings["FileName"].isin(self.df["FileName"])
        ]

        self.video_dir = os.path.join(
            dataset_path, "Videos"
        )

        self.tracings = {}

        for (filename, frame_idx), group in volume_tracings.groupby(
            ["FileName", "Frame"]
        ):

            coordinates = group[
                ["X1", "Y1", "X2", "Y2"]
            ].to_numpy(dtype=np.float32)

            self.tracings.setdefault(
                filename, {}
            )[int(frame_idx)] = coordinates

        self.df, self.valid_tracings = (
            Preprocessing.filter_valid_videos(
                self.df,
                self.tracings
            )
        )

        eligible_video_count = len(self.df)

        # print(f"\nEchoNet {self.split} Dataset")
        # print("-" * 40)
        # print("Eligible videos:", eligible_video_count)
        # print("Segmentation samples:", eligible_video_count * 2)
        # print("-" * 40)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        filename = row["FileName"]

        # Original annotations
        tracings = self.tracings.get(filename, {})

        # Valid 21-row annotations
        valid_tracings = self.valid_tracings[filename]

        valid_frames = sorted(valid_tracings.keys())

        # Safety check
        if len(valid_frames) != 2:
            raise RuntimeError(
                f"Unexpected valid frame count for {filename}: "
                f"{len(valid_frames)}"
            )

        volume_proxies = {
            frame: calculate_volume_proxy(
                valid_tracings[frame]
            )
            for frame in valid_frames
        }

        # Infer ED and ES based on geometric volume
        ed_frame = max(
            volume_proxies,
            key=volume_proxies.get
        )

        es_frame = min(
            volume_proxies,
            key=volume_proxies.get
        )

        video_path = os.path.join(
            self.video_dir,
            filename + ".avi"
        )

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        images = {}

        try:

            for frame_idx in [ed_frame, es_frame]:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_idx
                )

                ret, frame = cap.read()

                if not ret:
                    raise RuntimeError(
                        f"Could not read frame {frame_idx} "
                        f"from {filename}"
                    )

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                if gray.shape != (112, 112):
                    raise ValueError(
                        f"Unexpected image shape {gray.shape} "
                        f"for {filename}, frame {frame_idx}"
                    )

                images[frame_idx] = gray

        finally:
            cap.release()

        return {
            # Video information
            "filename": filename,

            # Clinical metadata
            "ef": torch.tensor(
                row["EF"], dtype=torch.float32
            ),

            "edv": torch.tensor(
                row["EDV"], dtype=torch.float32
            ),

            "esv": torch.tensor(
                row["ESV"], dtype=torch.float32
            ),

            "num_frames": int(row["NumberOfFrames"]),

            # Annotation information
            "traced_frames": sorted(tracings.keys()),

            "tracings": tracings,

            "valid_tracings": valid_tracings,

            "excluded_frames": [
                frame
                for frame in tracings
                if frame not in valid_tracings
            ],

            # Inferred cardiac phases
            "ed_frame": ed_frame,
            "es_frame": es_frame,

            "ed_tracing": valid_tracings[ed_frame],
            "es_tracing": valid_tracings[es_frame],

            # Geometric volume proxies
            "volume_proxies_px3": volume_proxies,

            # Original grayscale images
            "images": images,

            "frame_label_method": (
                "larger/smaller geometric volume proxy"
            )
        }
class EchoNetSegmentationDataset(Dataset):
    """
    Cached PyTorch dataset for LV segmentation.

    Each eligible video contributes:
        1. ED image and mask
        2. ES image and mask

    Video decoding and mask generation happen only once
    during initialization.

    Cached images and masks are stored as uint8 arrays.
    """

    def __init__(self, base_dataset):

        self.base_dataset = base_dataset
        self.samples = []

        cached_images = []
        cached_masks = []

        print("\nBuilding segmentation cache...", flush=True)

        total_videos = len(base_dataset)

        for i in range(total_videos):

            row = base_dataset.df.iloc[i]
            filename = row["FileName"]

            valid_tracings = base_dataset.valid_tracings[filename]

            # Calculate volume proxies once per video
            volume_proxies = {
                frame: calculate_volume_proxy(tracing)
                for frame, tracing in valid_tracings.items()
            }

            # Infer ED and ES
            ed_frame = max(volume_proxies, key=volume_proxies.get)
            es_frame = min(volume_proxies, key=volume_proxies.get)

            video_path = os.path.join(
                base_dataset.video_dir,
                filename + ".avi"
            )

            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open video: {video_path}"
                )

            try:
                for phase, frame_idx in [
                    ("ED", ed_frame),
                    ("ES", es_frame)
                ]:

                    # Decode requested frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()

                    if not ret:
                        raise RuntimeError(
                            f"Could not read frame {frame_idx} "
                            f"from {filename}"
                        )

                    # Convert to grayscale
                    image = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2GRAY
                    )

                    if image.shape != (112, 112):
                        raise ValueError(
                            f"Unexpected image shape {image.shape} "
                            f"for {filename}"
                        )

                    # Generate ground-truth mask
                    tracing = valid_tracings[frame_idx]

                    mask = Preprocessing.tracing_to_mask(
                        tracing,
                        image_shape=image.shape
                    )

                    # Store compact uint8 arrays
                    cached_images.append(image.astype(np.uint8))
                    cached_masks.append(
                        (mask > 0).astype(np.uint8)
                    )

                    # Store sample metadata
                    self.samples.append({
                        "filename": filename,
                        "phase": phase,
                        "frame": frame_idx
                    })

            finally:
                cap.release()

            # Show cache-building progress
            if (i + 1) % 500 == 0 or (i + 1) == total_videos:
                print(
                    f"Cached videos: {i + 1}/{total_videos}",
                    flush=True
                )

        # Stack cached arrays
        self.cached_images = np.stack(cached_images)
        self.cached_masks = np.stack(cached_masks)

        print("\nCache successfully built!", flush=True)
        print("Total samples:", len(self.samples))
        print("Image cache shape:", self.cached_images.shape)
        print("Mask cache shape:", self.cached_masks.shape)

        cache_size_mb = (
            self.cached_images.nbytes +
            self.cached_masks.nbytes
        ) / (1024 ** 2)

        print(
            f"Cache memory usage: {cache_size_mb:.2f} MB",
            flush=True
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        # Retrieve directly from memory
        image = self.cached_images[index]
        mask = self.cached_masks[index]

        # Convert image to float and normalize
        image = torch.from_numpy(
            image.astype(np.float32) / 255.0
        ).unsqueeze(0)

        # Convert mask to float tensor
        mask = torch.from_numpy(
            mask.astype(np.float32)
        ).unsqueeze(0)

        sample_info = self.samples[index]

        return {
            "image": image,
            "mask": mask,
            "filename": sample_info["filename"],
            "phase": sample_info["phase"],
            "frame": sample_info["frame"]
        }
