
import numpy as np
import cv2


def calculate_mask_volume(mask, num_slices=20):
    """
    Estimate LV volume from a predicted binary segmentation mask.

    Uses PCA to identify the approximate LV long axis,
    then estimates cross-sectional diameters using the
    method of discs.

    Parameters:
        mask: Binary segmentation mask (H, W).
        num_slices: Number of discs.

    Returns:
        Approximate volume proxy in px^3.
    """

    # Convert tensor to NumPy if necessary
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()

    mask = np.squeeze(np.asarray(mask))

    if mask.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask, received {mask.shape}"
        )

    binary_mask = (mask > 0.5).astype(np.uint8)

    # Remove small disconnected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8
    )

    if num_labels <= 1:
        return 0.0

    largest_component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    binary_mask = (labels == largest_component).astype(np.uint8)

    # Extract LV pixel coordinates
    y_coords, x_coords = np.where(binary_mask)

    if len(x_coords) < 3:
        return 0.0

    points = np.column_stack((x_coords, y_coords)).astype(float)

    # Center coordinates
    center = points.mean(axis=0)
    centered_points = points - center

    # PCA: identify dominant longitudinal direction
    covariance = np.cov(centered_points, rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    long_axis = eigenvectors[:, np.argmax(eigenvalues)]

    # Perpendicular short axis
    short_axis = np.array([
        -long_axis[1],
        long_axis[0]
    ])

    # Project pixels onto both axes
    longitudinal = centered_points @ long_axis
    transverse = centered_points @ short_axis

    # Longitudinal extent
    min_length = longitudinal.min()
    max_length = longitudinal.max()

    length = max_length - min_length

    if length <= 0:
        return 0.0

    # Divide the LV into equally spaced discs
    slice_edges = np.linspace(
        min_length,
        max_length,
        num_slices + 1
    )

    delta_l = length / num_slices

    volume = 0.0

    for i in range(num_slices):

        lower = slice_edges[i]
        upper = slice_edges[i + 1]

        slice_indices = (
            (longitudinal >= lower) &
            (longitudinal <= upper if i == num_slices - 1
             else longitudinal < upper)
        )

        if not np.any(slice_indices):
            continue

        slice_widths = transverse[slice_indices]

        diameter = (
            slice_widths.max() - slice_widths.min() + 1
        )

        # Volume of one disc
        disc_volume = (
            (np.pi / 4) *
            diameter**2 *
            delta_l
        )

        volume += disc_volume

    return float(volume)



def estimate_edv_esv(ed_mask, es_mask, num_slices=20):
    """
    Estimate EDV and ESV from predicted binary masks.
    """

    edv = calculate_mask_volume(
        ed_mask,
        num_slices=num_slices
    )

    esv = calculate_mask_volume(
        es_mask,
        num_slices=num_slices
    )

    return {
        "predicted_edv": edv,
        "predicted_esv": esv
    }



def calculate_ef(edv, esv):
    """
    Calculate ejection fraction.

    EF = ((EDV - ESV) / EDV) * 100
    """

    if edv <= 0 or esv < 0:
        return np.nan

    return ((edv - esv) / edv) * 100



def estimate_ef_from_masks(ed_mask, es_mask, num_slices=20):
    """
    Estimate EDV, ESV and EF directly from predicted masks.
    """

    volumes = estimate_edv_esv(
        ed_mask,
        es_mask,
        num_slices=num_slices
    )

    edv = volumes["predicted_edv"]
    esv = volumes["predicted_esv"]

    ef = calculate_ef(edv, esv)

    return {
        "predicted_edv": edv,
        "predicted_esv": esv,
        "predicted_ef": ef
    }
