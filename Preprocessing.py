
import numpy as np
import cv2


import os
import pandas as pd


def calculate_tracing_volume(tracing):
    """
    Calculate geometric LV volume proxy using Method of Discs.

    Row 0: Major axis.
    Rows 1-20: Short-axis diameters.
    """

    tracing = np.asarray(tracing, dtype=np.float32)

    if tracing.shape != (21, 4):
        raise ValueError(
            f"Expected (21, 4), got {tracing.shape}"
        )

    major_axis = tracing[0]

    length = np.linalg.norm(
        major_axis[2:4] - major_axis[0:2]
    )

    diameters = np.linalg.norm(
        tracing[1:, 2:4] - tracing[1:, 0:2],
        axis=1
    )

    if length <= 0 or np.any(diameters <= 0):
        raise ValueError("Invalid tracing geometry.")

    return float(
        (np.pi * length / (4 * len(diameters)))
        * np.sum(diameters ** 2)
    )


def generate_ground_truth_dataset(
    base_dataset,
    output_dir,
    overwrite=False
):
    """
    Generate a permanent image/mask dataset for one split.

    Each eligible video contributes:
        - One ED image and segmentation mask.
        - One ES image and segmentation mask.

    Images and masks are saved as uint8 .npy files.

    Args:
        base_dataset: Initialized EchoNetDataset for one split.
        output_dir: Root GroundTruth directory.
        overwrite: Whether to regenerate existing samples.

    Returns:
        pandas DataFrame containing sample metadata.
    """

    split = base_dataset.split

    split_dir = os.path.join(output_dir, split)

    images_dir = os.path.join(split_dir, "images")
    masks_dir = os.path.join(split_dir, "masks")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    metadata = []

    total_videos = len(base_dataset)

    print(f"\nGenerating {split} ground truth", flush=True)
    print("-" * 50)

    for i in range(total_videos):

        row = base_dataset.df.iloc[i]

        filename = row["FileName"]

        valid_tracings = base_dataset.valid_tracings[filename]

        # Calculate volume proxies
        volume_proxies = {
            frame: calculate_tracing_volume(tracing)
            for frame, tracing in valid_tracings.items()
        }

        # Infer ED and ES
        ed_frame = max(
            volume_proxies,
            key=volume_proxies.get
        )

        es_frame = min(
            volume_proxies,
            key=volume_proxies.get
        )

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

                sample_name = f"{filename}_{phase}"

                image_path = os.path.join(
                    images_dir,
                    sample_name + ".npy"
                )

                mask_path = os.path.join(
                    masks_dir,
                    sample_name + ".npy"
                )

                # Reuse existing files when possible
                if (
                    not overwrite
                    and os.path.exists(image_path)
                    and os.path.exists(mask_path)
                ):

                    metadata.append({
                        "filename": filename,
                        "phase": phase,
                        "frame": int(frame_idx),
                        "image_path": os.path.relpath(
                            image_path, output_dir
                        ),
                        "mask_path": os.path.relpath(
                            mask_path, output_dir
                        )
                    })

                    continue

                # Decode requested frame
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

                # Grayscale conversion
                image = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                if image.shape != (112, 112):
                    raise ValueError(
                        f"Unexpected image shape {image.shape} "
                        f"for {filename}"
                    )

                # Generate expert-derived ground-truth mask
                tracing = valid_tracings[frame_idx]

                mask = tracing_to_mask(
                    tracing,
                    image_shape=image.shape
                )

                # Save image and mask
                np.save(
                    image_path,
                    image.astype(np.uint8)
                )

                np.save(
                    mask_path,
                    (mask > 0).astype(np.uint8)
                )

                metadata.append({
                    "filename": filename,
                    "phase": phase,
                    "frame": int(frame_idx),
                    "image_path": os.path.relpath(
                        image_path, output_dir
                    ),
                    "mask_path": os.path.relpath(
                        mask_path, output_dir
                    )
                })

        finally:
            cap.release()

        if (i + 1) % 100 == 0 or (i + 1) == total_videos:

            print(
                f"Processed {i + 1}/{total_videos} videos",
                flush=True
            )

    # Save metadata
    metadata_df = pd.DataFrame(metadata)

    metadata_path = os.path.join(
        split_dir,
        "metadata.csv"
    )

    metadata_df.to_csv(
        metadata_path,
        index=False
    )

    print("\nGround-truth generation complete!")
    print("Split:", split)
    print("Videos:", total_videos)
    print("Segmentation samples:", len(metadata_df))
    print("Metadata:", metadata_path)

    return metadata_df



def validate_tracing(tracing):
    """
    Validate a standard EchoNet annotation.

    Expected shape: (21, 4)
    - Row 0: Major-axis segment
    - Rows 1-20: Short-axis diameter segments
    """

    tracing = np.asarray(tracing, dtype=np.float32)

    if tracing.shape != (21, 4):
        return False

    if not np.isfinite(tracing).all():
        return False

    lengths = np.linalg.norm(
        tracing[:, 2:4] - tracing[:, 0:2],
        axis=1
    )

    if np.any(lengths <= 0):
        return False

    return True


def get_valid_tracings(tracings):
    """
    Keep only frame annotations with shape (21, 4).
    """

    return {
        frame: tracing
        for frame, tracing in tracings.items()
        if validate_tracing(tracing)
    }

def filter_valid_videos(file_list, tracings):
    """
    Keep only videos containing exactly two valid
    annotated frames.

    Returns:
        filtered_file_list: DataFrame containing eligible videos
        valid_tracings: Dictionary containing valid annotations
    """

    valid_tracings = {}

    for filename, frames in tracings.items():

        valid_tracings[filename] = get_valid_tracings(frames)

    # Count valid frames for each video
    file_list = file_list.copy()

    file_list["ValidFrameCount"] = file_list["FileName"].map(
        lambda filename: len(
            valid_tracings.get(filename, {})
        )
    )

    original_count = len(file_list)

    # Keep videos with exactly two valid frames
    filtered_file_list = file_list[
        file_list["ValidFrameCount"] == 2
    ].copy()

    filtered_file_list = filtered_file_list.reset_index(drop=True)

    print("\nAnnotation Filtering")
    print("-" * 40)
    print("Original videos:", original_count)
    print("Eligible videos:", len(filtered_file_list))
    print("Excluded videos:", original_count - len(filtered_file_list))
    print("-" * 40)

    return filtered_file_list, valid_tracings


def tracing_to_mask(tracing, image_shape=(112, 112)):
    """
    Generate a binary LV segmentation mask from a valid tracing.
    """

    tracing = np.asarray(tracing, dtype=np.float32)

    if not validate_tracing(tracing):
        raise ValueError(
            f"Invalid tracing shape or coordinates: {tracing.shape}"
        )

    side_1 = tracing[1:, 0:2]
    side_2 = tracing[1:, 2:4]

    polygon = np.vstack([
        side_1,
        side_2[::-1]
    ])

    height, width = image_shape

    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)

    polygon = np.round(polygon).astype(np.int32)

    mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillPoly(mask, [polygon], color=1)

    return mask

def generate_sample_masks(sample):
    """
    Generate ground-truth masks for ED and ES frames.
    """

    masks = {}

    for frame in [sample["ed_frame"], sample["es_frame"]]:

        tracing = sample["valid_tracings"][frame]
        image = sample["images"][frame]

        masks[frame] = tracing_to_mask(
            tracing,
            image_shape=image.shape
        )

    return masks
