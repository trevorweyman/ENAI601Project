# ENAI 601 — Left Ventricular Segmentation and Ejection Fraction Estimation

## 1. Project Overview

This project focuses on **Left Ventricular (LV) segmentation and Ejection Fraction (EF) estimation** from echocardiographic videos using deep learning.

The project uses the **EchoNet-Dynamic dataset** and implements a U-Net architecture to segment the left ventricle in two important cardiac phases:

- **End-Diastole (ED):** When the left ventricle is maximally filled with blood.
- **End-Systole (ES):** When the left ventricle has contracted and contains less blood.

The predicted segmentation masks are subsequently used to estimate:

- End-Diastolic Volume (EDV).
- End-Systolic Volume (ESV).
- Ejection Fraction (EF).

The overall pipeline consists of:

1. Dataset loading and exploration.
2. Expert annotation processing and GroundTruth generation.
3. Image preprocessing and preparation.
4. U-Net model training and validation.
5. LV segmentation evaluation.
6. Volume estimation using a PCA-based method of discs.
7. EF calculation and comparison against clinical reference values.

---

## 2. Repository Structure

```text
ENAI601Project/
│
├── GroundTruth/
│   ├── TRAIN/
│   ├── VAL/
│   └── TEST/
│
├── results/
│   └── expert_annotations/
│       ├── expert_annotation_ef_metrics.csv
│       └── expert_annotation_ef_results.csv
│
├── Dataset.py
├── Model.py
├── Preprocessing.py
├── Train.py
├── Evaluate.py
├── Visualizations.py
├── VolumeEstimation.py
│
├── ENAI_601_project.ipynb
├── make_ground_truth.ipynb
├── model_train_test.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

### External Storage

The trained model checkpoint is stored in a separate `checkpoints/` directory **outside the ENAI601Project repository folder**.

This keeps the trained model artifact separate from the source code, notebooks, generated GroundTruth data, and evaluation results.

The checkpoint directory must remain accessible to the notebook or script when loading the trained model.

---

## 3. Dataset Organization

### 3.1 Original EchoNet-Dynamic Dataset

The project uses the EchoNet-Dynamic dataset as its source of echocardiographic videos and expert annotations.

The original dataset contains:

- Echocardiographic video recordings.
- `FileList.csv`: Video-level metadata, including train/validation/test split assignments and clinical measurements such as EF, EDV, and ESV.
- `VolumeTracings.csv`: Expert-provided LV volume tracing annotations for selected cardiac frames.

The original dataset is maintained separately from the generated GroundTruth directory. Its location is supplied to the dataset-loading pipeline through the configured dataset path.

The original videos and annotation CSV files are not duplicated inside this repository.

### 3.2 Generated GroundTruth Dataset

The `GroundTruth/` directory contains the preprocessed dataset generated from the original EchoNet-Dynamic data.

```text
GroundTruth/
│
├── TRAIN/
│   ├── metadata.csv
│   ├── [Generated image arrays]
│   └── [Generated binary mask arrays]
│
├── VAL/
│   ├── metadata.csv
│   ├── [Generated image arrays]
│   └── [Generated binary mask arrays]
│
└── TEST/
    ├── metadata.csv
    ├── [Generated image arrays]
    └── [Generated binary mask arrays]
```

Each video contributes two samples:

- One End-Diastolic (ED) image and its corresponding expert-generated segmentation mask.
- One End-Systolic (ES) image and its corresponding expert-generated segmentation mask.

Images and masks are stored as NumPy arrays (`.npy` files).

**GroundTruth generation process:**

1. Expert volume tracings are loaded from `VolumeTracings.csv`.
2. Tracings are validated and grouped by video and frame.
3. ED and ES frames are identified using tracing-derived volume proxies.
4. Expert tracing coordinates are converted into binary segmentation masks.
5. Selected frames are preprocessed and resized to 112 × 112 pixels.
6. Images, masks, and associated metadata are saved under the corresponding dataset split.

The generated GroundTruth dataset is reused during training and evaluation, avoiding the need to regenerate masks every time the notebook is executed.

---

## 4. Python Modules

### 4.1 Dataset.py

Responsible for dataset loading and data management.

Main responsibilities:

- Reading EchoNet-Dynamic metadata.
- Loading video-level clinical information.
- Reading and organizing expert volume tracings.
- Identifying valid videos and selected ED/ES frames.
- Loading generated GroundTruth images and masks.
- Providing PyTorch Dataset classes for model training and evaluation.

### 4.2 Preprocessing.py

Responsible for converting expert annotations into segmentation GroundTruth.

Main responsibilities:

- Validating expert volume tracings.
- Filtering invalid annotations and videos.
- Calculating tracing-derived volume proxies.
- Converting tracing coordinates into binary LV masks.
- Generating ED and ES GroundTruth samples.
- Saving preprocessed images, masks, and metadata.

This module generates the permanent `GroundTruth/` dataset.

### 4.3 Model.py

Contains the U-Net segmentation architecture.

The model performs pixel-level binary segmentation of the left ventricle.

**Model initialization:**

```python
model = Model.UNet(
    in_channels=1,
    out_channels=1
).to(device)
```

- Input channels: 1 (grayscale echocardiographic images).
- Output channels: 1 (binary LV segmentation).
- Input resolution: 112 × 112 pixels.
- Output: One-channel segmentation logits with spatial dimensions of 112 × 112 pixels.

#### U-Net Architecture

The implemented U-Net consists of:

1. Four encoder blocks.
2. One bottleneck block.
3. Four decoder blocks.
4. Skip connections between corresponding encoder and decoder stages.

Each encoder, bottleneck, and decoder block uses a `DoubleConv` structure.

**DoubleConv block:**

Each DoubleConv block consists of two consecutive convolutional layers, with a ReLU activation after each convolution:

```text
Input
  |
Conv2D (3 × 3)
  |
ReLU
  |
Conv2D (3 × 3)
  |
ReLU
  |
Output
```

This allows the network to learn increasingly complex features from the echocardiographic images.

#### Encoder

The encoder extracts spatial and semantic features while progressively reducing the spatial resolution through max-pooling.

| Block | Input Channels | Output Channels | Spatial Resolution |
|---|---:|---:|---:|
| Input | 1 | 1 | 112 × 112 |
| Encoder 1 | 1 | 32 | 112 × 112 |
| Encoder 2 | 32 | 64 | 56 × 56 |
| Encoder 3 | 64 | 128 | 28 × 28 |
| Encoder 4 | 128 | 256 | 14 × 14 |

Each encoder block contains two convolutional layers followed by ReLU activations.

After each encoder block, a MaxPool2D operation reduces the spatial dimensions by a factor of two.

#### Bottleneck

The bottleneck is the deepest feature-extraction stage of the network.

| Block | Input Channels | Output Channels | Spatial Resolution |
|---|---:|---:|---:|
| Bottleneck | 256 | 512 | 7 × 7 |

It uses a DoubleConv block with two convolutional layers and two ReLU activations.

#### Decoder

The decoder reconstructs spatial resolution using transposed convolutions and combines the upsampled features with corresponding encoder features through skip connections.

| Block | Upsampling Channels | Output Channels | Spatial Resolution |
|---|---:|---:|---:|
| Decoder 4 | 512 → 256 | 256 | 14 × 14 |
| Decoder 3 | 256 → 128 | 128 | 28 × 28 |
| Decoder 2 | 128 → 64 | 64 | 56 × 56 |
| Decoder 1 | 64 → 32 | 32 | 112 × 112 |

Each decoder block uses:

- A transposed convolution (`ConvTranspose2d`) for upsampling.
- A skip connection from the corresponding encoder block.
- A DoubleConv block consisting of two convolutional layers and two ReLU activations.

#### Final Segmentation Layer

The final segmentation layer uses a 1 × 1 convolution:

```python
self.output_conv = nn.Conv2d(
    32, out_channels, kernel_size=1
)
```

It maps the 32 feature channels to a single output channel containing raw segmentation logits.

During inference, sigmoid converts logits into probabilities, followed by a threshold of 0.5 to generate the binary segmentation mask.

During training, `BCEWithLogitsLoss` is used, which internally handles the sigmoid operation in a numerically stable manner. Therefore, sigmoid is not applied before this loss function.

#### U-Net Architecture Summary

Assuming the DoubleConv implementation uses two Conv2D layers, each followed by ReLU, the architecture contains:

| Component | Count |
|---|---:|
| Encoder DoubleConv blocks | 4 |
| Bottleneck DoubleConv blocks | 1 |
| Decoder DoubleConv blocks | 4 |
| Total DoubleConv blocks | 9 |
| Conv2D layers inside DoubleConv blocks | 18 |
| Final 1 × 1 Conv2D layer | 1 |
| Total regular Conv2D layers | 19 |
| ReLU activations | 18 |
| MaxPool2D operations | 4 |
| ConvTranspose2D operations | 4 |
| Skip connections | 4 |

**Convolution count clarification:** The network has 19 regular Conv2D layers and 4 transposed convolution layers, giving 23 convolution operations when both types are counted.

**Activation function:** ReLU is used throughout the DoubleConv blocks. The final output layer produces raw logits without ReLU or sigmoid.

**Skip connections:** The four skip connections transfer spatial information from encoder stages to their corresponding decoder stages, helping preserve localization details during reconstruction.

### 4.4 Train.py

Responsible for model training and validation.

Main responsibilities:

- Loading training and validation datasets.
- Initializing the U-Net architecture.
- Configuring the optimizer and loss functions.
- Performing forward and backward propagation.
- Calculating segmentation performance during training.
- Saving trained model checkpoints.

The training objective combines:

- Binary Cross-Entropy with Logits Loss (`BCEWithLogitsLoss`).
- Dice Loss.

### 4.5 Evaluate.py

Contains the evaluation pipeline for segmentation and downstream volume/EF estimation.

Main responsibilities:

- Calculating Dice, IoU, precision, and recall.
- Evaluating the trained U-Net on the held-out test dataset.
- Supporting GPU-based batch evaluation.
- Grouping ED and ES predictions by video.
- Estimating volumes using predicted and expert GroundTruth masks.
- Comparing estimated EF against clinical EF.
- Calculating MAE, RMSE, bias, and correlation.
- Saving evaluation results and metric summaries.

### 4.6 VolumeEstimation.py

Responsible for estimating LV volumes from binary segmentation masks.

The project implements a **PCA-based method of discs** to approximate LV volume.

The process is:

1. Extract foreground pixel coordinates from the binary segmentation mask.
2. Apply Principal Component Analysis (PCA) to identify the dominant longitudinal axis.
3. Project the mask coordinates onto the principal axis.
4. Divide the longitudinal extent into 20 slices.
5. Calculate the transverse diameter of each slice.
6. Approximate each slice as a circular disc.
7. Calculate and sum the volume of all discs.

The estimated volume is calculated as:

\[
V = \sum_{i=1}^{20} \frac{\pi d_i^2}{4}\Delta l
\]

Where:

- \(d_i\) represents the estimated diameter of the \(i\)-th slice.
- \(\Delta l\) represents the slice thickness.

The resulting EDV and ESV estimates are used to calculate EF:

\[
EF = \frac{EDV-ESV}{EDV}\times100
\]

**Important:** These volume estimates are geometric proxies expressed in cubic pixels (px³), not clinically calibrated volumes in milliliters (mL). This is an approximate 2D method and is not equivalent to clinical biplane Simpson's method.

### 4.7 Visualizations.py

Contains visualization utilities for inspecting the dataset, segmentation results, and evaluation performance.

Main responsibilities:

- Displaying expert GroundTruth masks.
- Visualizing expert tracing annotations.
- Generating image and segmentation-mask overlays.
- Comparing U-Net predictions against expert masks.
- Plotting Dice and IoU distributions.
- Visualizing predicted versus reference EDV and ESV.
- Plotting volume estimation error distributions.
- Comparing predicted-mask EF and expert-mask EF against clinical EF.

---

## 5. Jupyter Notebooks

### ENAI_601_project.ipynb

Main project notebook.

Used for overall project experimentation, dataset exploration, pipeline execution, and consolidated results.

### make_ground_truth.ipynb

Used to generate the permanent GroundTruth dataset.

Executes the preprocessing pipeline and saves the selected ED/ES images, expert segmentation masks, and metadata under `GroundTruth/`.

### model_train_test.ipynb

Used to train and test the U-Net model.

Coordinates the Dataset, Model, Train, Evaluate, VolumeEstimation, and Visualizations modules.

The notebook also executes segmentation evaluation, volume estimation, and EF comparison workflows.

---

## 6. Model Checkpoints

The trained model checkpoint is stored outside the `ENAI601Project/` directory in a separate `checkpoints/` folder.

This keeps the trained model artifact separate from the source code, notebooks, generated GroundTruth data, and evaluation results.

The checkpoint can be loaded for inference or further evaluation using the U-Net architecture defined in `Model.py`.

The checkpoint directory must remain accessible to the notebook or script when loading the trained model. The configured checkpoint path should point to its actual external location.

---

## 7. Results and Evaluation Outputs

The `results/` directory stores generated evaluation outputs and analysis artifacts.

### Expert Annotation Results

```text
results/
│
└── expert_annotations/
    ├── expert_annotation_ef_metrics.csv
    └── expert_annotation_ef_results.csv
```

These files contain the evaluation outputs for EF calculated from expert annotation-derived GroundTruth.

- **expert_annotation_ef_metrics.csv:** Stores the summarized evaluation metrics.
- **expert_annotation_ef_results.csv:** Stores individual evaluation results.

The expert annotation evaluation provides a reference for assessing the consistency of the volume-estimation pipeline against clinical EF values.

Additional evaluation outputs, including U-Net segmentation, volume estimation, and predicted-mask EF results, can also be saved under the results directory when generated.

### Evaluation Categories

**1. Segmentation Performance**

The U-Net predictions are compared against expert-generated GroundTruth masks using:

- Dice Similarity Coefficient.
- Intersection over Union (IoU).
- Precision.
- Recall.

**2. Volume Estimation**

Predicted-mask-derived EDV and ESV are compared against volumes calculated from expert GroundTruth masks using the same geometric estimation method.

Metrics include:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Bias.
- Correlation.

**3. Ejection Fraction Estimation**

EF calculated from U-Net-predicted masks and expert GroundTruth masks is compared against clinical EF from the dataset.

This comparison helps evaluate how segmentation errors affect downstream EF estimation.

---

## 8. Installation and Dependencies

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

The project uses Python and PyTorch, along with supporting libraries for:

- Numerical computation.
- Image processing.
- Data manipulation.
- Model evaluation.
- Visualization.

For GPU-based training and evaluation, a compatible CUDA-enabled PyTorch environment is recommended.

---

## 9. Execution Workflow

The recommended project execution order is:

**Step 1 — Prepare the dataset**

Download and extract the EchoNet-Dynamic dataset. Configure the dataset path so that the original videos and annotation CSV files can be accessed.

**Step 2 — Generate GroundTruth**

Run:

```text
make_ground_truth.ipynb
```

This generates the preprocessed ED/ES images and expert segmentation masks under `GroundTruth/`.

This step only needs to be repeated if the GroundTruth dataset needs to be regenerated.

**Step 3 — Train the U-Net**

Run:

```text
model_train_test.ipynb
```

Execute the training workflow using the generated GroundTruth dataset.

The trained model checkpoint is saved in the external `checkpoints/` directory.

**Step 4 — Evaluate segmentation performance**

Load the trained checkpoint and evaluate the U-Net against the held-out test GroundTruth masks.

**Step 5 — Estimate LV volumes and EF**

Use the predicted ED and ES masks to estimate EDV, ESV, and EF through `VolumeEstimation.py`.

**Step 6 — Analyze and visualize results**

Use `Evaluate.py` and `Visualizations.py` to generate evaluation metrics, plots, and saved results.

---

## 10. Important Methodological Notes

- ED and ES frame selection is based on expert tracing-derived volume proxies.
- The test split is held out for final evaluation and should not be used for model tuning.
- Segmentation evaluation compares U-Net masks against expert-generated masks.
- Volume evaluation compares predicted-mask-derived estimates against expert-mask-derived estimates using the same volume estimation method.
- Clinical EF is used as an additional reference for downstream EF evaluation.
- Volume estimates are in px³ and should not be interpreted as calibrated clinical volumes in mL.
- The PCA-based method of discs is an approximation based on 2D segmentation masks.
- The expert-mask EF comparison is a pipeline consistency check, not independent clinical validation, because the expert masks originate from expert tracing annotations.

---

## 11. Project Summary

This project implements an end-to-end pipeline for left ventricular segmentation and ejection fraction estimation from echocardiographic images.

It combines expert annotation processing, U-Net-based segmentation, PCA-based geometric volume estimation, and quantitative evaluation against expert and clinical references.

The modular architecture separates dataset handling, preprocessing, model training, evaluation, volume estimation, and visualization to make the project easier to understand, reproduce, and extend.

**Course:** ENAI 601  
**Project:** Left Ventricular Segmentation and Ejection Fraction Estimation using U-Net  
**Dataset:** EchoNet-Dynamic