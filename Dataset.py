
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
    def get_clinical_labels(dataset_path):
        """
        Load clinical reference values from FileList.csv.
        """

        import os
        import pandas as pd

        filelist_path = os.path.join(dataset_path, "FileList.csv")

        df = pd.read_csv(filelist_path)

        df["FileName"] = (
            df["FileName"].astype(str).str.replace(".avi", "", regex=False)
        )

        return df[[
            "FileName",
            "EF",
            "EDV",
            "ESV",
            "Split"
        ]]

class EchoNetSegmentationDataset(Dataset):
    """
    Loads preprocessed images and ground-truth masks
    from the permanent GroundTruth directory.
    """

    def __init__(self, ground_truth_dir, split="TRAIN"):

        self.ground_truth_dir = ground_truth_dir
        self.split = split.upper()

        self.split_dir = os.path.join(
            ground_truth_dir,
            self.split
        )

        metadata_path = os.path.join(
            self.split_dir,
            "metadata.csv"
        )

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Ground-truth metadata not found: {metadata_path}"
            )

        self.metadata = pd.read_csv(metadata_path)

        if self.metadata.empty:
            raise ValueError(
                f"No samples found for split {self.split}"
            )

        # Verify that all referenced files exist
        for _, row in self.metadata.iterrows():

            image_path = os.path.join(
                ground_truth_dir,
                row["image_path"]
            )

            mask_path = os.path.join(
                ground_truth_dir,
                row["mask_path"]
            )

            if not os.path.exists(image_path):
                raise FileNotFoundError(image_path)

            if not os.path.exists(mask_path):
                raise FileNotFoundError(mask_path)

        print(
            f"{self.split} dataset loaded: "
            f"{len(self.metadata)} samples",
            flush=True
        )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):

        row = self.metadata.iloc[index]

        image_path = os.path.join(
            self.ground_truth_dir,
            row["image_path"]
        )

        mask_path = os.path.join(
            self.ground_truth_dir,
            row["mask_path"]
        )

        # Load preprocessed arrays
        image = np.load(image_path)
        mask = np.load(mask_path)

        # Convert image to normalized float tensor
        image = torch.from_numpy(
            image.astype(np.float32) / 255.0
        ).unsqueeze(0)

        # Convert mask to float tensor
        mask = torch.from_numpy(
            mask.astype(np.float32)
        ).unsqueeze(0)

        return {
            "image": image,
            "mask": mask,
            "filename": row["filename"],
            "phase": row["phase"],
            "frame": int(row["frame"])
        }
