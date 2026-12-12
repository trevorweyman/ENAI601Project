import matplotlib.pyplot as plt

import Preprocessing

def plot_ground_truth_masks(sample):
    """
    Display ED and ES echocardiograms alongside their
    ground-truth binary masks and segmentation overlays.
    """

    masks = Preprocessing.generate_sample_masks(sample)

    frames = [sample["ed_frame"], sample["es_frame"]]

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))

    for i, frame in enumerate(frames):

        image = sample["images"][frame]
        mask = masks[frame]

        phase = "ED" if frame == sample["ed_frame"] else "ES"

        # Original echocardiogram
        axes[i, 0].imshow(image, cmap="gray")
        axes[i, 0].set_title(f"{phase} - Original Image")

        # Ground-truth binary mask
        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title(f"{phase} - Ground Truth Mask")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.show()



def plot_mask_overlay(sample):
    """
    Overlay ground-truth LV masks on original echocardiograms.
    """

    masks = Preprocessing.generate_sample_masks(sample)

    frames = [sample["ed_frame"], sample["es_frame"]]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, frame in zip(axes, frames):

        image = sample["images"][frame]
        mask = masks[frame]

        phase = "ED" if frame == sample["ed_frame"] else "ES"

        ax.imshow(image, cmap="gray")

        # Display mask boundary
        ax.contour(
            mask,
            levels=[0.5],
            colors=["red"],
            linewidths=1.5
        )

        ax.set_title(f"{phase} - Ground Truth Overlay")
        ax.axis("off")

    plt.tight_layout()
    plt.show()




def plot_tracings(sample):
    """For a given sample in the dataset, extracts the coordinates and plots them using 
    MatPlotLib"""

    #Extract traced frames from the provided sample
    frames = sample["traced_frames"]

    #Instantiate figure to plot both traced frames side by side
    fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 4))

    #Defines a figure for each frame to plot with seperate axes 
    for ax, f in zip(axes, frames):
        #Extracts the tracing for the current frame from the sample
        print('hello')
        t = sample["valid_tracings"][f]

        # trace on actual image
        ax.imshow(sample["images"][f], cmap="gray")
        
        #Plot the Major Axis in red (First Row)
        ax.plot(t[0, [0, 2]], t[0, [1, 3]], color="tab:red")
        
        #Plot points (X1,Y1) in green
        ax.scatter(t[1:, 0], t[1:, 1], s=8, color="tab:green", label="X1, Y1")

        #Plot points (X2,Y2) in orange
        ax.scatter(t[1:, 2], t[1:, 3], s=8, color="tab:orange", label="X2, Y2")

        #Plot each disc K=20 in blue between (X1,Y1) and (X2,Y2)
        for x1, y1, x2, y2 in t[1:]:
            ax.plot([x1, x2], [y1, y2], color="tab:blue")

        #Define 112x112 pixel map, y increases downwards to match image convention
        ax.set_xlim(0, 112)
        ax.set_ylim(112, 0)
        
        
        phase = "ED" if f == sample["ed_frame"] else "ES"
        ax.set_title(
            f"{phase} | Frame: {f}\n"
            f"Volume Proxy: {sample['volume_proxies_px3'][f]:.2f} px³"
        )

        #Clean up figure, add title and legend
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="lower right")

    #Finalize and display
    plt.tight_layout()
    plt.show()


def plot_unet_prediction_comparison(prediction, figsize=(16, 5)):
    """
    Visualize one U-Net prediction against its expert GroundTruth.

    Displays:
        1. Original echocardiogram image.
        2. Expert GroundTruth mask.
        3. U-Net predicted mask.
        4. Overlay of expert and predicted contours.

    Expected prediction dictionary:
        image
        ground_truth_mask
        predicted_mask
        filename
        phase
        frame
        dice (optional)
    """

    import numpy as np
    import matplotlib.pyplot as plt

    if "image" not in prediction:
        raise ValueError(
            "Original image is missing. Attach it to the "
            "prediction dictionary before visualization."
        )

    image = np.asarray(prediction["image"]).squeeze()
    ground_truth = np.asarray(
        prediction["ground_truth_mask"]
    ).squeeze() > 0.5

    predicted = np.asarray(
        prediction["predicted_mask"]
    ).squeeze() > 0.5

    filename = prediction["filename"]
    phase = prediction["phase"]
    frame = prediction["frame"]

    dice = prediction.get("dice", None)

    fig, axes = plt.subplots(
        1, 4,
        figsize=figsize
    )

    # Original echocardiogram.
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Image")

    # Expert GroundTruth.
    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(
        ground_truth,
        cmap="Greens",
        alpha=0.5
    )
    axes[1].set_title("Expert GroundTruth")

    # U-Net prediction.
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(
        predicted,
        cmap="Reds",
        alpha=0.5
    )
    axes[2].set_title("U-Net Prediction")

    # Contour comparison.
    axes[3].imshow(image, cmap="gray")

    if ground_truth.any():
        axes[3].contour(
            ground_truth.astype(float),
            levels=[0.5],
            colors=["lime"],
            linewidths=1.5
        )

    if predicted.any():
        axes[3].contour(
            predicted.astype(float),
            levels=[0.5],
            colors=["red"],
            linewidths=1.5
        )

    axes[3].set_title(
        "Expert (Green) vs U-Net (Red)"
    )

    for ax in axes:
        ax.axis("off")

    title = f"{filename} | {phase} | Frame {frame}"

    if dice is not None:
        title += f" | Dice: {dice:.4f}"

    fig.suptitle(title, fontsize=13)

    plt.tight_layout()
    plt.show()


def plot_segmentation_metrics_distribution(segmentation_results):
    """
    Plot distributions of Dice, IoU, precision, and recall
    across the TEST dataset.
    """

    import matplotlib.pyplot as plt

    metrics = ["dice", "iou", "precision", "recall"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):
        ax.hist(
            segmentation_results[metric],
            bins=30,
            edgecolor="black",
            alpha=0.8
        )

        ax.axvline(
            segmentation_results[metric].mean(),
            linestyle="--",
            label=f"Mean: {segmentation_results[metric].mean():.3f}"
        )

        ax.set_title(f"{metric.upper()} Distribution")
        ax.set_xlabel(metric.upper())
        ax.set_ylabel("Number of samples")
        ax.legend()
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()


def plot_volume_scatter(volume_results):
    """
    Compare U-Net predicted EDV/ESV proxies against
    expert GroundTruth mask-derived volume proxies.
    """

    import matplotlib.pyplot as plt

    comparisons = [
        ("reference_edv_px3", "predicted_edv_px3", "EDV"),
        ("reference_esv_px3", "predicted_esv_px3", "ESV")
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (reference, predicted, title) in zip(
        axes, comparisons
    ):

        x = volume_results[reference]
        y = volume_results[predicted]

        ax.scatter(x, y, alpha=0.4)

        lower = min(x.min(), y.min())
        upper = max(x.max(), y.max())

        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            label="Ideal agreement"
        )

        ax.set_xlabel(f"Expert {title} (px³)")
        ax.set_ylabel(f"U-Net {title} (px³)")
        ax.set_title(f"{title}: Predicted vs Expert")
        ax.legend()
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()


def plot_volume_error_distribution(volume_results):
    """
    Plot the distribution of EDV and ESV errors.

    Error = U-Net prediction - expert reference.
    """

    import matplotlib.pyplot as plt

    edv_error = (
        volume_results["predicted_edv_px3"]
        - volume_results["reference_edv_px3"]
    )

    esv_error = (
        volume_results["predicted_esv_px3"]
        - volume_results["reference_esv_px3"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, error, title in [
        (axes[0], edv_error, "EDV"),
        (axes[1], esv_error, "ESV")
    ]:

        ax.hist(error, bins=35, edgecolor="black", alpha=0.8)

        ax.axvline(0, linestyle="--", label="Zero error")

        ax.axvline(
            error.mean(),
            linestyle="-.",
            label=f"Mean bias: {error.mean():.1f}"
        )

        ax.set_title(f"{title} Error Distribution")
        ax.set_xlabel("Error (px³)")
        ax.set_ylabel("Number of videos")
        ax.legend()
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()


def plot_clinical_ef_comparison(ef_results):
    """
    Compare U-Net predicted-mask EF and expert-mask EF
    against clinical EF.
    """

    import matplotlib.pyplot as plt

    if ef_results.empty:
        print("No EF comparison results available.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    comparisons = [
        ("predicted_ef", "U-Net predicted-mask EF"),
        ("reference_ef", "Expert GroundTruth-mask EF")
    ]

    for ax, (column, title) in zip(axes, comparisons):

        x = ef_results["clinical_ef"]
        y = ef_results[column]

        ax.scatter(x, y, alpha=0.4)

        lower = min(x.min(), y.min())
        upper = max(x.max(), y.max())

        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            label="Ideal agreement"
        )

        ax.set_xlabel("Clinical EF (%)")
        ax.set_ylabel("Estimated EF (%)")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

