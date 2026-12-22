"""Image similarity detection: ORB + RANSAC alignment, SSIM and colour histograms."""

from .pipeline import compare_images, SimilarityResult, DUPLICATE_THRESHOLD
from .baselines import mse_score, phash_score

__all__ = ["compare_images", "SimilarityResult", "DUPLICATE_THRESHOLD", "mse_score", "phash_score"]
