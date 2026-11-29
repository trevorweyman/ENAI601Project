
# ============================================================
# Evaluate.py
# ENAI 601 - EchoNet-Dynamic LV Segmentation Project
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm

import VolumeEstimation


# ============================================================
# SECTION 1: GENERAL HELPER FUNCTIONS
# ============================================================

def _to_scalar(value):
    """Convert tensors and NumPy values to Python scalars."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()

    if isinstance(value, np.ndarray):
        return value.item()

    return value


def _normalise_filename(filename):
    """Standardise filenames for matching across datasets."""

    filename = os.path.basename(str(filename))

    if filename.lower().endswith(".avi"):
        filename = filename[:-4]

    return filename


def _calculate_regression_metrics(actual, predicted):
    """
    Calculate regression metrics.

    Bias = mean(predicted - actual)
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return {
            "samples_evaluated": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "bias": np.nan,
            "correlation": np.nan
        }

    errors = predicted - actual

    correlation = np.nan

    if len(actual) >= 2:
        if np.std(actual) > 0 and np.std(predicted) > 0:
            correlation = float(np.corrcoef(actual, predicted)[0, 1])

    return {
        "samples_evaluated": len(actual),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors)),
        "correlation": correlation
    }


# ============================================================
# SECTION 2: EXPERT-ANNOTATION EVALUATION
# ============================================================
#
# Evaluates expert tracing-derived volume proxies against
# clinical EF values from FileList.csv.
#
# This is separate from U-Net evaluation.
#
# IMPORTANT:
# Volume proxies are in px^3, not calibrated mL.
# ============================================================



def _extract_ed_es_volumes(sample):
    """
    Extract EDV and ESV using the frame numbers supplied
    by the existing EchoNetDataset.

    volume_proxies_px3 uses frame numbers as dictionary keys.
    """

    volume_proxies = sample["volume_proxies_px3"]

    ed_frame = int(_to_scalar(sample["ed_frame"]))
    es_frame = int(_to_scalar(sample["es_frame"]))

    if not isinstance(volume_proxies, dict):
        raise TypeError(
            "volume_proxies_px3 must be a dictionary."
        )

    # Match frame numbers regardless of whether keys are
    # stored as integers or strings.
    normalised = {
        int(key): value
        for key, value in volume_proxies.items()
    }

    if ed_frame not in normalised:
        raise KeyError(
            f"ED frame {ed_frame} not found. "
            f"Available frames: {list(normalised.keys())}"
        )

    if es_frame not in normalised:
        raise KeyError(
            f"ES frame {es_frame} not found. "
            f"Available frames: {list(normalised.keys())}"
        )

    edv = float(_to_scalar(normalised[ed_frame]))
    esv = float(_to_scalar(normalised[es_frame]))

    return edv, esv



def calculate_ef(ed_volume, es_volume):
    """
    Calculate EF from EDV and ESV.

    EF = ((EDV - ESV) / EDV) * 100
    """

    ed_volume = float(_to_scalar(ed_volume))
    es_volume = float(_to_scalar(es_volume))

    if ed_volume <= 0:
        return np.nan

    return ((ed_volume - es_volume) / ed_volume) * 100


def evaluate_sample(sample):
    """
    Evaluate one sample using expert tracing-derived volumes.

    Compares the EF calculated from expert tracing volume proxies
    against the clinical EF.
    """

    filename = _normalise_filename(sample["filename"])

    edv, esv = _extract_ed_es_volumes(sample)

    expert_ef = calculate_ef(edv, esv)

    clinical_ef = float(_to_scalar(sample["ef"]))

    return {
        "filename": filename,
        "expert_edv_px3": edv,
        "expert_esv_px3": esv,
        "expert_ef": expert_ef,
        "clinical_ef": clinical_ef,
        "ef_error": expert_ef - clinical_ef,
        "absolute_ef_error": abs(expert_ef - clinical_ef)
    }


def evaluate_dataset(dataset, num_samples=None):
    """
    Evaluate expert tracing-derived EF estimates.

    IMPORTANT:
    Returns a DataFrame, preserving compatibility with
    the original notebook code.

    Example:
        results = Evaluate.evaluate_dataset(training_set, 100)
        metrics = Evaluate.calculate_metrics(results)
    """

    results = []

    total_samples = len(dataset)

    if num_samples is not None:
        total_samples = min(num_samples, total_samples)

    for index in range(total_samples):
        sample = dataset[index]
        results.append(evaluate_sample(sample))

    return pd.DataFrame(results)


def calculate_metrics(results):
    """
    Calculate expert annotation EF regression metrics.

    Preserves the original function name and notebook usage.
    """

    if results.empty:
        return _calculate_regression_metrics([], [])

    # Support both the original and updated column naming.
    if "clinical_ef" in results.columns:
        actual_column = "clinical_ef"
    elif "actual_ef" in results.columns:
        actual_column = "actual_ef"
    else:
        raise KeyError("Clinical EF column not found in results.")

    if "expert_ef" in results.columns:
        predicted_column = "expert_ef"
    elif "predicted_ef" in results.columns:
        predicted_column = "predicted_ef"
    else:
        raise KeyError("Expert/predicted EF column not found in results.")

    return _calculate_regression_metrics(
        results[actual_column],
        results[predicted_column]
    )


def plot_ef_comparison(results):
    """Plot expert tracing-derived EF against clinical EF."""

    if results.empty:
        print("No results available to plot.")
        return

    plt.figure(figsize=(7, 6))

    plt.scatter(
        results["clinical_ef"],
        results["expert_ef"],
        alpha=0.6
    )

    min_value = min(
        results["clinical_ef"].min(),
        results["expert_ef"].min()
    )

    max_value = max(
        results["clinical_ef"].max(),
        results["expert_ef"].max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Ideal agreement"
    )

    plt.xlabel("Clinical EF (%)")
    plt.ylabel("Expert tracing-derived EF (%)")
    plt.title("Expert Annotation EF vs Clinical EF")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# SECTION 3: U-NET SEGMENTATION EVALUATION
# ============================================================
#
# Compares U-Net predicted masks against expert GroundTruth masks.
#
# Metrics:
#   - Dice coefficient
#   - Intersection over Union (IoU)
#   - Precision
#   - Recall
#
# Predictions are retained for downstream analysis.
# ============================================================


def calculate_segmentation_metrics(predicted_mask, ground_truth_mask):
    """Calculate segmentation metrics for one image."""

    if isinstance(predicted_mask, torch.Tensor):
        predicted_mask = predicted_mask.detach().cpu().numpy()

    if isinstance(ground_truth_mask, torch.Tensor):
        ground_truth_mask = ground_truth_mask.detach().cpu().numpy()

    predicted_mask = np.asarray(predicted_mask).squeeze() > 0.5
    ground_truth_mask = np.asarray(ground_truth_mask).squeeze() > 0.5

    if predicted_mask.shape != ground_truth_mask.shape:
        raise ValueError(
            f"Mask shape mismatch: {predicted_mask.shape} vs "
            f"{ground_truth_mask.shape}"
        )

    tp = int(np.logical_and(predicted_mask, ground_truth_mask).sum())
    fp = int(np.logical_and(predicted_mask, ~ground_truth_mask).sum())
    fn = int(np.logical_and(~predicted_mask, ground_truth_mask).sum())

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn

    dice = (
        1.0 if dice_denominator == 0
        else (2 * tp) / dice_denominator
    )

    iou = (
        1.0 if iou_denominator == 0
        else tp / iou_denominator
    )

    precision = (
        0.0 if tp + fp == 0
        else tp / (tp + fp)
    )

    recall = (
        0.0 if tp + fn == 0
        else tp / (tp + fn)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "tp": tp,
        "fp": fp,
        "fn": fn
    }




def evaluate_segmentation_model(
      model,
      dataloader,
      device,
      threshold=0.5,
      max_batches=None,
      store_images=False
  ):
      """
      GPU-optimized U-Net segmentation evaluation.

      Metrics are calculated on GPU in batches.
      Predicted and expert masks are retained for downstream
      volume estimation and visualization.
      """

      from tqdm.auto import tqdm
      import time

      model.eval()

      predictions = []
      results = []

      total_tp = 0
      total_fp = 0
      total_fn = 0

      total_inference_time = 0.0

      total_batches = len(dataloader)

      if max_batches is not None:
          total_batches = min(max_batches, total_batches)

      progress_bar = tqdm(
          enumerate(dataloader),
          total=total_batches,
          desc="Evaluating U-Net",
          unit="batch"
      )

      with torch.inference_mode():

          for batch_index, batch in progress_bar:

              if max_batches is not None and batch_index >= max_batches:
                  break

              images = batch["image"].to(
                  device,
                  non_blocking=True
              )

              masks = batch["mask"].to(
                  device,
                  non_blocking=True
              )

              # Measure model inference separately.
              if device.type == "cuda":
                  torch.cuda.synchronize()

              start_time = time.perf_counter()

              logits = model(images)

              if batch_index == 0:
                  print("\nGPU placement verification")
                  print("--------------------------")
                  print("Images:", images.device)
                  print("Masks:", masks.device)
                  print("Model output:", logits.device)
                  print("Model:", next(model.parameters()).device)

              if device.type == "cuda":
                  torch.cuda.synchronize()

              total_inference_time += (
                  time.perf_counter() - start_time
              )

              # Generate binary predictions.
              predicted_masks = (
                  torch.sigmoid(logits) >= threshold
              )

              ground_truth_masks = masks >= 0.5

              # Vectorized GPU metric calculation.
              predicted_bool = predicted_masks.bool()
              ground_truth_bool = ground_truth_masks.bool()

              tp = (
                  predicted_bool & ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              fp = (
                  predicted_bool & ~ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              fn = (
                  ~predicted_bool & ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              dice_denominator = 2 * tp + fp + fn
              iou_denominator = tp + fp + fn

              dice = torch.where(
                  dice_denominator > 0,
                  (2 * tp) / dice_denominator.clamp(min=1),
                  torch.ones_like(tp)
              )

              iou = torch.where(
                  iou_denominator > 0,
                  tp / iou_denominator.clamp(min=1),
                  torch.ones_like(tp)
              )

              precision = torch.where(
                  tp + fp > 0,
                  tp / (tp + fp).clamp(min=1),
                  torch.zeros_like(tp)
              )

              recall = torch.where(
                  tp + fn > 0,
                  tp / (tp + fn).clamp(min=1),
                  torch.zeros_like(tp)
              )

              # Transfer batch results to CPU once.
              metric_arrays = torch.stack(
                  [dice, iou, precision, recall, tp, fp, fn],
                  dim=1
              ).cpu().numpy()

              predicted_arrays = (
                  predicted_masks.to(torch.uint8).cpu().numpy()
              )

              ground_truth_arrays = (
                  ground_truth_masks.to(torch.uint8).cpu().numpy()
              )

              image_arrays = None

              if store_images:
                  image_arrays = images.cpu().numpy()

              for index in range(images.shape[0]):

                  sample_metrics = metric_arrays[index]

                  sample_dice = float(sample_metrics[0])
                  sample_iou = float(sample_metrics[1])
                  sample_precision = float(sample_metrics[2])
                  sample_recall = float(sample_metrics[3])

                  sample_tp = int(sample_metrics[4])
                  sample_fp = int(sample_metrics[5])
                  sample_fn = int(sample_metrics[6])

                  filename = _normalise_filename(
                      batch["filename"][index]
                  )

                  phase = str(
                      batch["phase"][index]
                  ).upper()

                  frame = int(
                      _to_scalar(batch["frame"][index])
                  )

                  results.append({
                      "filename": filename,
                      "phase": phase,
                      "frame": frame,
                      "dice": sample_dice,
                      "iou": sample_iou,
                      "precision": sample_precision,
                      "recall": sample_recall,
                      "tp": sample_tp,
                      "fp": sample_fp,
                      "fn": sample_fn
                  })

                  total_tp += sample_tp
                  total_fp += sample_fp
                  total_fn += sample_fn

                  prediction_item = {
                      "filename": filename,
                      "phase": phase,
                      "frame": frame,
                      "ground_truth_mask": ground_truth_arrays[index].squeeze(),
                      "predicted_mask": predicted_arrays[index].squeeze()
                  }

                  if store_images:
                      prediction_item["image"] = (
                          image_arrays[index].squeeze().astype(np.float32)
                      )

                  predictions.append(prediction_item)

              # Running mean without recalculating all previous samples.
              progress_bar.set_postfix({
                  "images": len(results),
                  "mean_dice": round(
                      np.mean([r["dice"] for r in results]), 4
                  ),
                  "inference_s": round(total_inference_time, 2)
              })

      results_df = pd.DataFrame(results)

      if results_df.empty:
          metrics = {
              "samples_evaluated": 0,
              "mean_dice": np.nan,
              "mean_iou": np.nan,
              "mean_precision": np.nan,
              "mean_recall": np.nan,
              "micro_precision": np.nan,
              "micro_recall": np.nan,
              "total_inference_time_seconds": total_inference_time
          }

          return predictions, results_df, metrics

      metrics = {
          "samples_evaluated": len(results_df),
          "mean_dice": float(results_df["dice"].mean()),
          "mean_iou": float(results_df["iou"].mean()),
          "mean_precision": float(results_df["precision"].mean()),
          "mean_recall": float(results_df["recall"].mean()),
          "micro_precision": (
              total_tp / (total_tp + total_fp)
              if total_tp + total_fp > 0 else 0.0
          ),
          "micro_recall": (
              total_tp / (total_tp + total_fn)
              if total_tp + total_fn > 0 else 0.0
          ),
          "threshold": threshold,
          "total_inference_time_seconds": total_inference_time,
          "average_inference_time_per_image": (
              total_inference_time / len(results_df)
          )
      }

      return predictions, results_df, metrics

# evaluate segmenation model on gpu:


def evaluate_segmentation_model_gpu(
      model,
      dataloader,
      device,
      threshold=0.5,
      batch_size=32,
      max_samples=None,
      store_images=False
  ):
      """
      GPU-resident U-Net segmentation evaluation.

      Pipeline:
          1. Load all images and GroundTruth masks.
          2. Transfer the complete dataset to GPU memory.
          3. Run batched U-Net inference on GPU.
          4. Calculate segmentation metrics on GPU.
          5. Transfer final predictions and results to CPU.

      Parameters
      ----------
      model:
          Trained U-Net model.

      dataloader:
          DataLoader containing GroundTruth samples.

      device:
          CUDA device, preferably cuda:0.

      threshold:
          Probability threshold for binary segmentation.

      batch_size:
          Number of images processed simultaneously on GPU.

      max_samples:
          Optional limit on the number of images.
          Use 32 for initial comparison, None for the full dataset.

      store_images:
          Whether to retain original images for visualization.

      Returns
      -------
      predictions:
          Predicted masks, expert masks, and metadata.

      results_df:
          Per-image segmentation metrics.

      metrics:
          Aggregate segmentation metrics.
      """

      import time
      from tqdm.auto import tqdm

      if not torch.cuda.is_available():
          raise RuntimeError(
              "CUDA is unavailable. GPU evaluation cannot proceed."
          )

      device = torch.device(device)

      if device.type != "cuda":
          raise ValueError(
              "Please provide a CUDA device, such as cuda:0."
          )

      if batch_size < 1:
          raise ValueError("batch_size must be at least 1.")

      if max_samples is not None and max_samples < 1:
          raise ValueError("max_samples must be at least 1.")

      model = model.to(device)
      model.eval()

      # --------------------------------------------------------
      # STAGE 1: LOAD DATA INTO GPU MEMORY
      # --------------------------------------------------------

      print("\nStage 1: Loading test dataset into GPU memory...")

      image_batches = []
      mask_batches = []
      metadata = []

      total_loaded = 0

      for batch in tqdm(dataloader, desc="Preloading dataset"):

          images = batch["image"]
          masks = batch["mask"]

          current_batch_size = images.shape[0]

          # Respect the optional sample limit.
          if max_samples is not None:
              remaining = max_samples - total_loaded

              if remaining <= 0:
                  break

              images = images[:remaining]
              masks = masks[:remaining]

              current_batch_size = images.shape[0]

          # Transfer tensors directly to GPU.
          images = images.to(
              device=device,
              dtype=torch.float32,
              non_blocking=True
          )

          masks = masks.to(
              device=device,
              dtype=torch.float32,
              non_blocking=True
          )

          image_batches.append(images)
          mask_batches.append(masks)

          # Preserve metadata for later result construction.
          for index in range(current_batch_size):

              metadata.append({
                  "filename": _normalise_filename(
                      batch["filename"][index]
                  ),
                  "phase": str(
                      batch["phase"][index]
                  ).upper(),
                  "frame": int(
                      _to_scalar(batch["frame"][index])
                  )
              })

          total_loaded += current_batch_size

          if max_samples is not None and total_loaded >= max_samples:
              break

      if total_loaded == 0:
          raise ValueError("The supplied DataLoader contains no samples.")

      # Combine all batches into contiguous GPU tensors.
      all_images = torch.cat(image_batches, dim=0)
      all_masks = torch.cat(mask_batches, dim=0)

      # Release references to the individual batch tensors.
      del image_batches
      del mask_batches

      torch.cuda.synchronize()

      print("\nGPU preload complete!")
      print("Images:", tuple(all_images.shape))
      print("Masks:", tuple(all_masks.shape))
      print("Device:", all_images.device)

      dataset_memory = (
          all_images.numel() * all_images.element_size()
          + all_masks.numel() * all_masks.element_size()
      ) / (1024 ** 2)

      print(
          f"Dataset GPU memory: {dataset_memory:.2f} MiB"
      )

      # --------------------------------------------------------
      # STAGE 2: BATCHED GPU INFERENCE AND METRIC CALCULATION
      # --------------------------------------------------------

      print("\nStage 2: Running GPU inference and evaluation...")

      predictions = []
      results = []

      total_tp = torch.zeros((), device=device)
      total_fp = torch.zeros((), device=device)
      total_fn = torch.zeros((), device=device)

      inference_start = time.perf_counter()

      total_batches = (
          total_loaded + batch_size - 1
      ) // batch_size

      with torch.inference_mode():

          progress = tqdm(
              range(total_batches),
              desc="GPU Evaluation",
              unit="batch"
          )

          for batch_index in progress:

              start = batch_index * batch_size
              end = min(start + batch_size, total_loaded)

              # These are views into the GPU-resident dataset.
              images = all_images[start:end]
              masks = all_masks[start:end]

              # U-Net inference on GPU.
              logits = model(images)

              probabilities = torch.sigmoid(logits)

              predicted_masks = probabilities >= threshold
              ground_truth_masks = masks >= 0.5

              # Calculate all segmentation metrics on GPU.
              predicted_bool = predicted_masks.bool()
              ground_truth_bool = ground_truth_masks.bool()

              tp = (
                  predicted_bool & ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              fp = (
                  predicted_bool & ~ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              fn = (
                  ~predicted_bool & ground_truth_bool
              ).sum(dim=(1, 2, 3)).float()

              dice_denominator = 2 * tp + fp + fn
              iou_denominator = tp + fp + fn

              dice = torch.where(
                  dice_denominator > 0,
                  2 * tp / dice_denominator.clamp(min=1),
                  torch.ones_like(tp)
              )

              iou = torch.where(
                  iou_denominator > 0,
                  tp / iou_denominator.clamp(min=1),
                  torch.ones_like(tp)
              )

              precision = torch.where(
                  tp + fp > 0,
                  tp / (tp + fp).clamp(min=1),
                  torch.zeros_like(tp)
              )

              recall = torch.where(
                  tp + fn > 0,
                  tp / (tp + fn).clamp(min=1),
                  torch.zeros_like(tp)
              )

              # Aggregate pixel counts on GPU.
              total_tp += tp.sum()
              total_fp += fp.sum()
              total_fn += fn.sum()

              # Transfer metric results to CPU once per batch.
              metric_values = torch.stack(
                  [dice, iou, precision, recall, tp, fp, fn],
                  dim=1
              ).cpu().numpy()

              # Transfer masks only when needed for downstream work.
              predicted_cpu = (
                  predicted_masks.to(torch.uint8).cpu().numpy()
              )

              ground_truth_cpu = (
                  ground_truth_masks.to(torch.uint8).cpu().numpy()
              )

              images_cpu = None

              if store_images:
                  images_cpu = images.cpu().numpy()

              for index in range(end - start):

                  sample_index = start + index
                  sample_metadata = metadata[sample_index]

                  values = metric_values[index]

                  results.append({
                      "filename": sample_metadata["filename"],
                      "phase": sample_metadata["phase"],
                      "frame": sample_metadata["frame"],
                      "dice": float(values[0]),
                      "iou": float(values[1]),
                      "precision": float(values[2]),
                      "recall": float(values[3]),
                      "tp": int(values[4]),
                      "fp": int(values[5]),
                      "fn": int(values[6])
                  })

                  prediction_item = {
                      "filename": sample_metadata["filename"],
                      "phase": sample_metadata["phase"],
                      "frame": sample_metadata["frame"],
                      "predicted_mask": predicted_cpu[index].squeeze(),
                      "ground_truth_mask": ground_truth_cpu[index].squeeze()
                  }

                  if store_images:
                      prediction_item["image"] = (
                          images_cpu[index].squeeze().astype(np.float32)
                      )

                  predictions.append(prediction_item)

              progress.set_postfix({
                  "images": len(results),
                  "mean_dice": round(
                      float(dice.mean().item()), 4
                  )
              })

      torch.cuda.synchronize()

      total_inference_time = time.perf_counter() - inference_start

      # --------------------------------------------------------
      # STAGE 3: AGGREGATE METRICS
      # --------------------------------------------------------

      print("\nStage 3: Aggregating evaluation metrics...")

      results_df = pd.DataFrame(results)

      micro_tp = total_tp.item()
      micro_fp = total_fp.item()
      micro_fn = total_fn.item()

      metrics = {
          "samples_evaluated": len(results_df),
          "mean_dice": float(results_df["dice"].mean()),
          "mean_iou": float(results_df["iou"].mean()),
          "mean_precision": float(results_df["precision"].mean()),
          "mean_recall": float(results_df["recall"].mean()),

          "micro_precision": (
              micro_tp / (micro_tp + micro_fp)
              if micro_tp + micro_fp > 0 else 0.0
          ),

          "micro_recall": (
              micro_tp / (micro_tp + micro_fn)
              if micro_tp + micro_fn > 0 else 0.0
          ),

          "threshold": threshold,
          "batch_size": batch_size,
          "total_evaluation_time_seconds": total_inference_time,
          "average_time_per_image_seconds": (
              total_inference_time / len(results_df)
          )
      }

      # --------------------------------------------------------
      # STAGE 4: RETURN RESULTS
      # --------------------------------------------------------

      print("\nGPU Evaluation Complete!")
      print("------------------------")

      for key, value in metrics.items():
          print(f"{key}: {value}")

      # Release the full dataset tensors from GPU memory.
      del all_images
      del all_masks

      return predictions, results_df, metrics



# ============================================================
# SECTION 4: U-NET VOLUME ESTIMATION
# ============================================================
#
# Estimates EDV, ESV, and EF from:
#   1. U-Net predicted masks
#   2. Expert GroundTruth masks
#
# Both use the same VolumeEstimation.py functions.
#
# Results are geometric proxies in px^3, not mL.
# ============================================================


def group_predictions_by_video(predictions):
    """Group predicted and expert masks by filename and phase."""

    grouped = {}

    for prediction in predictions:

        filename = _normalise_filename(prediction["filename"])
        phase = str(prediction["phase"]).upper()

        if phase not in ("ED", "ES"):
            continue

        if filename not in grouped:
            grouped[filename] = {}

        grouped[filename][phase] = prediction

    return grouped


def estimate_video_volumes(predictions, num_slices=20):
    """
    Estimate predicted and expert-mask EDV, ESV, and EF.

    Requires both ED and ES samples for a video.
    """

    grouped = group_predictions_by_video(predictions)

    results = []

    for filename, phases in grouped.items():

        if "ED" not in phases or "ES" not in phases:
            continue

        ed_prediction = phases["ED"]
        es_prediction = phases["ES"]

        # U-Net predicted masks.
        predicted_edv = VolumeEstimation.calculate_mask_volume(
            ed_prediction["predicted_mask"],
            num_slices=num_slices
        )

        predicted_esv = VolumeEstimation.calculate_mask_volume(
            es_prediction["predicted_mask"],
            num_slices=num_slices
        )

        predicted_ef = VolumeEstimation.calculate_ef(
            predicted_edv,
            predicted_esv
        )

        # Expert GroundTruth masks.
        reference_edv = VolumeEstimation.calculate_mask_volume(
            ed_prediction["ground_truth_mask"],
            num_slices=num_slices
        )

        reference_esv = VolumeEstimation.calculate_mask_volume(
            es_prediction["ground_truth_mask"],
            num_slices=num_slices
        )

        reference_ef = VolumeEstimation.calculate_ef(
            reference_edv,
            reference_esv
        )

        results.append({
            "filename": filename,

            "predicted_edv_px3": predicted_edv,
            "predicted_esv_px3": predicted_esv,
            "predicted_ef": predicted_ef,

            "reference_edv_px3": reference_edv,
            "reference_esv_px3": reference_esv,
            "reference_ef": reference_ef,

            "ed_frame": ed_prediction["frame"],
            "es_frame": es_prediction["frame"]
        })

    return pd.DataFrame(results)


def evaluate_volume_estimation(volume_results):
    """
    Compare U-Net predicted-mask volumes against expert-mask volumes.

    Does not compare px^3 proxies directly with clinical mL values.
    """

    if volume_results.empty:
        empty = _calculate_regression_metrics([], [])

        return {
            "edv": empty,
            "esv": empty
        }

    edv_metrics = _calculate_regression_metrics(
        volume_results["reference_edv_px3"],
        volume_results["predicted_edv_px3"]
    )

    esv_metrics = _calculate_regression_metrics(
        volume_results["reference_esv_px3"],
        volume_results["predicted_esv_px3"]
    )

    return {
        "edv": edv_metrics,
        "esv": esv_metrics
    }


# ============================================================
# SECTION 5: CLINICAL EF EVALUATION
# ============================================================


def load_clinical_labels(dataset_path, split=None):
    """
    Load clinical EF, EDV, and ESV from FileList.csv.

    Clinical EDV and ESV are retained in mL.
    Do not compare them directly with mask volume proxies in px^3.
    """

    filelist_path = os.path.join(
        dataset_path,
        "FileList.csv"
    )

    labels = pd.read_csv(filelist_path)

    required_columns = [
        "FileName",
        "EF",
        "EDV",
        "ESV",
        "Split"
    ]

    missing = [
        column for column in required_columns
        if column not in labels.columns
    ]

    if missing:
        raise ValueError(
            f"FileList.csv is missing columns: {missing}"
        )

    labels = labels[required_columns].copy()

    labels["filename"] = labels["FileName"].apply(
        _normalise_filename
    )

    labels["clinical_ef"] = pd.to_numeric(
        labels["EF"],
        errors="coerce"
    )

    labels["clinical_edv_ml"] = pd.to_numeric(
        labels["EDV"],
        errors="coerce"
    )

    labels["clinical_esv_ml"] = pd.to_numeric(
        labels["ESV"],
        errors="coerce"
    )

    if split is not None:
        labels = labels[
            labels["Split"].astype(str).str.upper() == split.upper()
        ]

    return labels[
        [
            "filename",
            "clinical_ef",
            "clinical_edv_ml",
            "clinical_esv_ml",
            "Split"
        ]
    ].drop_duplicates(subset="filename")


def evaluate_ef_estimation(volume_results, clinical_labels):
    """
    Compare predicted-mask EF and expert-mask EF against clinical EF.

    The expert-mask comparison helps identify limitations in the
    geometric volume-estimation method independently of U-Net errors.
    """

    if volume_results.empty:
        return pd.DataFrame(), {}

    comparison_df = volume_results.merge(
        clinical_labels,
        on="filename",
        how="inner"
    )

    comparison_df = comparison_df.dropna(
        subset=[
            "clinical_ef",
            "predicted_ef",
            "reference_ef"
        ]
    )

    if comparison_df.empty:
        return comparison_df, {}

    predicted_metrics = _calculate_regression_metrics(
        comparison_df["clinical_ef"],
        comparison_df["predicted_ef"]
    )

    reference_metrics = _calculate_regression_metrics(
        comparison_df["clinical_ef"],
        comparison_df["reference_ef"]
    )

    comparison_df["predicted_ef_error"] = (
        comparison_df["predicted_ef"]
        - comparison_df["clinical_ef"]
    )

    comparison_df["reference_ef_error"] = (
        comparison_df["reference_ef"]
        - comparison_df["clinical_ef"]
    )

    comparison_df["predicted_ef_absolute_error"] = (
        comparison_df["predicted_ef_error"].abs()
    )

    comparison_df["reference_ef_absolute_error"] = (
        comparison_df["reference_ef_error"].abs()
    )

    metrics = {
        "unet_predicted_mask_ef": predicted_metrics,
        "expert_ground_truth_mask_ef": reference_metrics
    }

    return comparison_df, metrics


# ============================================================
# SECTION 6: SAVING RESULTS
# ============================================================


def save_segmentation_results(
    results,
    metrics,
    output_dir="results"
):
    """Save per-image U-Net segmentation results and metrics."""

    os.makedirs(output_dir, exist_ok=True)

    results.to_csv(
        os.path.join(output_dir, "segmentation_results.csv"),
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        os.path.join(output_dir, "segmentation_metrics.csv"),
        index=False
    )

    print(f"Segmentation results saved to {output_dir}")


def save_expert_evaluation_results(
    results,
    metrics,
    output_dir="results"
):
    """Save expert tracing-derived EF evaluation."""

    os.makedirs(output_dir, exist_ok=True)

    results.to_csv(
        os.path.join(output_dir, "expert_annotation_ef_results.csv"),
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        os.path.join(output_dir, "expert_annotation_ef_metrics.csv"),
        index=False
    )

    print(f"Expert evaluation results saved to {output_dir}")


def save_unet_volume_results(
    volume_results,
    volume_metrics,
    ef_results,
    ef_metrics,
    output_dir="results"
):
    """Save U-Net volume and EF evaluation outputs."""

    os.makedirs(output_dir, exist_ok=True)

    volume_results.to_csv(
        os.path.join(output_dir, "unet_volume_results.csv"),
        index=False
    )

    ef_results.to_csv(
        os.path.join(output_dir, "unet_ef_results.csv"),
        index=False
    )

    volume_metrics_df = pd.DataFrame([
        {"measurement": "EDV_px3", **volume_metrics["edv"]},
        {"measurement": "ESV_px3", **volume_metrics["esv"]}
    ])

    volume_metrics_df.to_csv(
        os.path.join(output_dir, "unet_volume_metrics.csv"),
        index=False
    )

    ef_metrics_rows = [
        {"evaluation": name, **values}
        for name, values in ef_metrics.items()
    ]

    pd.DataFrame(ef_metrics_rows).to_csv(
        os.path.join(output_dir, "unet_ef_metrics.csv"),
        index=False
    )

    print(f"U-Net volume and EF results saved to {output_dir}")


# ============================================================
# SECTION 7: U-NET EF VISUALIZATION
# ============================================================


def plot_unet_ef_comparison(ef_results):
    """Plot U-Net and expert-mask EF against clinical EF."""

    if ef_results.empty:
        print("No EF results available to plot.")
        return

    plt.figure(figsize=(8, 6))

    plt.scatter(
        ef_results["clinical_ef"],
        ef_results["predicted_ef"],
        alpha=0.6,
        label="U-Net predicted masks"
    )

    plt.scatter(
        ef_results["clinical_ef"],
        ef_results["reference_ef"],
        alpha=0.6,
        label="Expert GroundTruth masks"
    )

    min_value = min(
        ef_results["clinical_ef"].min(),
        ef_results["predicted_ef"].min(),
        ef_results["reference_ef"].min()
    )

    max_value = max(
        ef_results["clinical_ef"].max(),
        ef_results["predicted_ef"].max(),
        ef_results["reference_ef"].max()
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Ideal agreement"
    )

    plt.xlabel("Clinical EF (%)")
    plt.ylabel("Estimated EF (%)")
    plt.title("Estimated EF vs Clinical EF")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
