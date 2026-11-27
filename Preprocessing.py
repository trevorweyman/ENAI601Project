
import numpy as np
import cv2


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
