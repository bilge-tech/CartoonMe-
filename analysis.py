"""Classical DIP metrics and similarity scoring, independent of the Streamlit UI."""

import cv2
import numpy as np

from utils.image_utils import validate_rgb


def intensity_histogram(image):
    """Return the percentage of pixels at each grayscale intensity (0 to 255)."""
    validate_rgb(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    counts = np.bincount(gray.ravel(), minlength=256)
    return 100 * counts / gray.size


def describe_histograms(original, processed):
    """Quantify the change in mean intensity and grayscale distribution."""
    intensities = np.arange(256)
    original_mean = np.dot(intensities, original) / 100
    processed_mean = np.dot(intensities, processed) / 100
    # Half the L1 distance avoids counting the same redistributed share twice.
    difference = np.abs(original - processed).sum() / 2
    return (
        f"Mean grayscale intensity: {original_mean:.1f} → {processed_mean:.1f} "
        f"({processed_mean - original_mean:+.1f} on a 0–255 scale). "
        f"Histogram distance: {difference:.1f}% "
        "(0% for identical distributions and 100% for disjoint distributions)."
    )


def unique_color_count(image):
    """Count distinct RGB colors using packed 24-bit integer keys."""
    validate_rgb(image)
    packed = (
        (image[..., 0].astype(np.uint32) << 16)
        | (image[..., 1].astype(np.uint32) << 8)
        | image[..., 2].astype(np.uint32)
    )
    return int(np.unique(packed).size)


def edge_density(image, low=60, high=150):
    """Return the percentage of pixels classified as Canny edges."""
    validate_rgb(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return float(100.0 * np.count_nonzero(edges) / edges.size)


def rgb_channel_means(image):
    """Return mean (R, G, B) intensities on the 0-255 scale."""
    validate_rgb(image)
    means = image.mean(axis=(0, 1))
    return float(means[0]), float(means[1]), float(means[2])


def compute_ssim(image_a, image_b):
    """Compute grayscale Structural Similarity (SSIM) using pure OpenCV/NumPy."""
    validate_rgb(image_a)
    validate_rgb(image_b)
    if image_a.shape != image_b.shape:
        raise ValueError("Images must have identical shapes to compute SSIM.")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY).astype(np.float64)

    min_dim = min(gray_a.shape[:2])
    ksize = min(11, min_dim if min_dim % 2 == 1 else max(1, min_dim - 1))
    if ksize < 3:
        mu_a, mu_b = gray_a.mean(), gray_b.mean()
        sigma_a_sq = gray_a.var()
        sigma_b_sq = gray_b.var()
        sigma_ab = ((gray_a - mu_a) * (gray_b - mu_b)).mean()
    else:
        mu_a = cv2.GaussianBlur(gray_a, (ksize, ksize), 1.5)
        mu_b = cv2.GaussianBlur(gray_b, (ksize, ksize), 1.5)
        sigma_a_sq = np.maximum(cv2.GaussianBlur(gray_a * gray_a, (ksize, ksize), 1.5) - mu_a * mu_a, 0.0)
        sigma_b_sq = np.maximum(cv2.GaussianBlur(gray_b * gray_b, (ksize, ksize), 1.5) - mu_b * mu_b, 0.0)
        sigma_ab = cv2.GaussianBlur(gray_a * gray_b, (ksize, ksize), 1.5) - mu_a * mu_b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a_sq + sigma_b_sq + c2)
    return float(np.mean(numerator / denominator))


def similarity_score(target, candidate):
    """Combine SSIM (70%) and histogram similarity (30%) into a 0-100 match score."""
    ssim_val = max(0.0, compute_ssim(target, candidate))
    hist_dist = float(np.abs(intensity_histogram(target) - intensity_histogram(candidate)).sum() / 2.0)
    hist_sim = max(0.0, 1.0 - hist_dist / 100.0)
    score = round((0.70 * ssim_val + 0.30 * hist_sim) * 100.0, 1)
    return {
        "score": score,
        "ssim": round(ssim_val, 3),
        "histogram_similarity": round(hist_sim * 100.0, 1),
    }
