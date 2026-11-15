import matplotlib.pyplot as plt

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
        t = sample["tracings"][f]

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