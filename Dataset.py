import numpy as np
import pandas as pd
import torch
import os
from torch.utils.data import Dataset
import cv2
from pathlib import Path

import Visualizations


def calculate_volume_proxy(tracing, K=20):
    """
    Calculate a geometric LV volume proxy from an EchoNet tracing.

    tracing:
        Shape (21, 4)
        Row 0: LV major axis
        Rows 1-20: LV diameters

    Returns:
        Approximate volume in pixel-cubed units.
    """

    tracing = np.asarray(tracing, dtype=np.float32)

    if tracing.shape != (21, 4):
        raise ValueError(
            f"Expected tracing shape (21, 4), got {tracing.shape}"
        )

    # Calculate major axis length
    major_axis = tracing[0]

    L = np.sqrt(
        (major_axis[2] - major_axis[0]) ** 2
        + (major_axis[3] - major_axis[1]) ** 2
    )

    # Calculate the 20 diameter lengths
    diameters = tracing[1:]

    d = np.sqrt(
        (diameters[:, 2] - diameters[:, 0]) ** 2
        + (diameters[:, 3] - diameters[:, 1]) ** 2
    )

    # Method of discs
    volume = (np.pi * L / (4 * K)) * np.sum(d ** 2)

    return float(volume)


class EchoNetDataset(Dataset):
    def __init__(self, dataset_path, split="TRAIN"):
        """Initialize a PyTorch dataset given the directory of the dataset"""
        #Set dataset file paths from dataset directory
        filelist_path = os.path.join(dataset_path, "FileList.csv")
        volume_tracings_path = os.path.join(dataset_path, "VolumeTracings.csv")

        #Open FileList.csv, create a dataset according to testcase split
        file_list = pd.read_csv(filelist_path)
        file_list["Split"] = file_list["Split"].str.upper()
        self.df = file_list[file_list["Split"] == split].reset_index(drop=True)

        #Open VolumeTracings.csv, acquire a list of videos in the dataset
        volume_tracings = pd.read_csv(volume_tracings_path)
        volume_tracings["FileName"] = volume_tracings["FileName"].str.replace(".avi", "", regex=False)
        volume_tracings = volume_tracings[volume_tracings["FileName"].isin(self.df["FileName"])] 

        self.video_dir = os.path.join(dataset_path, "Videos")

        #Define tracings dictionary by file name and traced frame 
        #coresponding to tracing coordinates
        self.tracings = {}
        for (name, frame), group in volume_tracings.groupby(["FileName", "Frame"]):
            coordinates = group[["X1", "Y1", "X2", "Y2"]].to_numpy(dtype="float32")
            self.tracings.setdefault(name, {})[int(frame)] = coordinates

    def __len__(self):
        """Return number of entries in the dataset"""
        return len(self.df)

    def __getitem__(self, i):
        """Returns the specified sample i"""
        #Identifies tabular data stored in dataframe for the given entry
        row = self.df.iloc[i]
        
        #Identifies the tracings from the defined tracing dictionary 
        tracings = self.tracings.get(row["FileName"], {})
        traced_frames = sorted(tracings.keys()) 
        
        
        if len(traced_frames) != 2:
            raise ValueError(
                f"Expected 2 annotated frames for {row['FileName']}, "
                f"but found {len(traced_frames)}: {traced_frames}"
            )

        # Calculate geometric volume proxy for each annotated frame
        volume_proxies = {}

        for frame_idx in traced_frames:

            volume_proxies[frame_idx] = calculate_volume_proxy(
                tracings[frame_idx]
            )

        # Larger geometry -> ED
        # Smaller geometry -> ES
        ed_frame = max(
            volume_proxies,
            key=volume_proxies.get
        )

        es_frame = min(
            volume_proxies,
            key=volume_proxies.get
        ) 

        #TODO Load still image/video data on demand rather than at initialization, i.e.
        #only when requested

        video_path = os.path.join(
            self.video_dir, row["FileName"] + ".avi"
        )

        cap = cv2.VideoCapture(video_path)

        images = {}

        for f in [ed_frame, es_frame]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ret, frame = cap.read()

            if ret:
                images[f] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cap.release()
        
        #Return all relevant data for the specified sample
        return {
            "filename": row["FileName"],
            "ef": torch.tensor(row["EF"], dtype=torch.float32),
            "edv": torch.tensor(row["EDV"], dtype=torch.float32),
            "esv": torch.tensor(row["ESV"], dtype=torch.float32),
            "num_frames": int(row["NumberOfFrames"]),
            "traced_frames": traced_frames,
            "tracings": tracings,
            
            # Inferred ED/ES annotations
            "ed_frame": ed_frame,
            "es_frame": es_frame,

            "ed_tracing": tracings[ed_frame],
            "es_tracing": tracings[es_frame],

            # Geometric volume proxies
            "volume_proxies_px3": volume_proxies,

            # Image
            "images": images,

            "frame_label_method": "method_of_discs_proxy"
        }
