
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def calculate_ef(ed_volume, es_volume):
    """
    Calculate ejection fraction from ED and ES volume estimates.

    EF = ((EDV - ESV) / EDV) * 100
    """
    if ed_volume <= 0:
        return np.nan

    return ((ed_volume - es_volume) / ed_volume) * 100 #according to the evaluation fomula we have


def evaluate_sample(sample):
    """
    Evaluate a single sample by comparing estimated EF
    against the clinically reported EF.
    """

    ed_frame = sample["ed_frame"]
    es_frame = sample["es_frame"]

    ed_proxy = sample["volume_proxies_px3"][ed_frame]
    es_proxy = sample["volume_proxies_px3"][es_frame]

    predicted_ef = calculate_ef(ed_proxy, es_proxy)
    actual_ef = float(sample["ef"].item())

    return {
        "filename": sample["filename"],
        "ed_frame": ed_frame,
        "es_frame": es_frame,
        "ed_proxy": ed_proxy,
        "es_proxy": es_proxy,
        "predicted_ef": predicted_ef,
        "actual_ef": actual_ef,
        "absolute_error": abs(predicted_ef - actual_ef)
    }


def evaluate_dataset(dataset, num_samples=None):
    """
    Evaluate a dataset and return a DataFrame containing
    predicted EF, clinical EF, and individual errors.

    num_samples:
        Number of samples to evaluate.
        None evaluates the entire dataset.
    """

    if num_samples is None:
        num_samples = len(dataset)
    else:
        num_samples = min(num_samples, len(dataset))

    results = []

    for i in range(num_samples):
        sample = dataset[i]
        results.append(evaluate_sample(sample))

    return pd.DataFrame(results)


def calculate_metrics(results):
    """
    Calculate aggregate evaluation metrics.
    """

    actual = results["actual_ef"].to_numpy(dtype=float)
    predicted = results["predicted_ef"].to_numpy(dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        raise ValueError("No valid EF predictions available.")

    mae = np.mean(np.abs(predicted - actual))
    rmse = np.sqrt(np.mean((predicted - actual) ** 2))
    bias = np.mean(predicted - actual)

    correlation = (
        np.corrcoef(actual, predicted)[0, 1]
        if len(actual) > 1 and np.std(actual) > 0 and np.std(predicted) > 0
        else np.nan
    )

    return {
        "samples_evaluated": len(actual),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "correlation": correlation
    }


def plot_ef_comparison(results):
    """
    Plot predicted EF against clinically reported EF.
    """

    actual = results["actual_ef"].to_numpy(dtype=float)
    predicted = results["predicted_ef"].to_numpy(dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    plt.figure(figsize=(7, 6))

    plt.scatter(actual, predicted, alpha=0.6)

    min_ef = min(actual.min(), predicted.min())
    max_ef = max(actual.max(), predicted.max())

    plt.plot(
        [min_ef, max_ef],
        [min_ef, max_ef],
        "r--",
        label="Ideal Prediction"
    )

    plt.xlabel("Clinical EF (%)")
    plt.ylabel("Estimated EF (%)")
    plt.title("Estimated EF vs Clinical EF")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
