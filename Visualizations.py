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