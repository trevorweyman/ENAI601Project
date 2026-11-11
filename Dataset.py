import numpy as np
import pandas as pd
import torch
import os
from torch.utils.data import Dataset
import cv2
from pathlib import Path

import Visualizations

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

        #TODO Load still image/video data on demand rather than at initialization, i.e.
        #only when requested
        
        #Return all relevant data for the specified sample
        return {
            "filename": row["FileName"],
            "ef": torch.tensor(row["EF"], dtype=torch.float32),
            "edv": torch.tensor(row["EDV"], dtype=torch.float32),
            "esv": torch.tensor(row["ESV"], dtype=torch.float32),
            "num_frames": int(row["NumberOfFrames"]),
            "traced_frames": traced_frames,
            "tracings": tracings,
        }

training_set = EchoNetDataset("EchoNet-Dynamic", "TRAIN")
testing_set = EchoNetDataset("EchoNet-Dynamic", "TEST")
validation_set = EchoNetDataset("EchoNet-Dynamic", "VAL")


#Test Print
print(training_set[0])
#Test Tracing
Visualizations.plot_tracings(training_set[0])
