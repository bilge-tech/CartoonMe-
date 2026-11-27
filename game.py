"""Parameter Sniper game logic and curated presets, independent of Streamlit."""

from dataclasses import dataclass

import cv2
import numpy as np

from analysis import similarity_score
from utils.image_utils import validate_rgb

# Curated multi-filter recipes for fast exploration during the live competition.
PRESETS = {
    "Comic Noir": [
        ("cartoon", {"smoothing": 90, "edge_threshold": 90, "color_levels": 6}),
        ("sepia", {"intensity": 0.45, "brightness": 1.05}),
    ],
    "Cyber Arcade": [
        ("pixel_art", {"pixel_size": 10, "color_levels": 8}),
        ("neon_glow", {"glow_radius": 13, "edge_gain": 2.4, "background_dim": 0.25}),
    ],
    "Toy Warhol": [
        ("miniature", {"focus_position": 0.5, "blur_strength": 19, "saturation": 1.5}),
        ("pop_art", {"levels": 4, "layout": "Warhol 2x2 Grid", "edge_strength": 0.5}),
    ],
    "Oil Glitch": [
        ("oil_painting", {"radius": 4, "saturation": 1.3}),
        ("glitch", {"rgb_shift": 12, "slice_intensity": 0.4, "scanlines": 0.2}),
    ],
}


@dataclass(frozen=True)
class SniperChallenge:
    filter_id: str
    filter_name: str
    secret_params: dict
    target_image: np.ndarray
    difficulty: str


@dataclass(frozen=True)
class SniperResult:
    score: float
    ssim: float
    histogram_similarity: float
    matched_filter: bool
    rating: str


def prepare_game_image(image, max_side=600):
    """Downscale large photos for responsive interactive gameplay while keeping aspect ratio."""
    validate_rgb(image)
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image.copy()
    scale = max_side / longest
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _sample_parameter(spec, rng):
    kind = spec["type"]
    if kind == "int":
        values = list(range(int(spec["min"]), int(spec["max"]) + 1, int(spec["step"])))
        # Avoid zero-effect endpoints when other steps exist.
        non_zero = [v for v in values if v != 0]
        pool = non_zero if non_zero else values
        return int(pool[int(rng.integers(0, len(pool)))])
    if kind == "float":
        steps = int(round((spec["max"] - spec["min"]) / spec["step"]))
        values = [round(float(spec["min"] + i * spec["step"]), 4) for i in range(steps + 1)]
        non_zero = [v for v in values if v > 0.0]
        pool = non_zero if non_zero else values
        return float(pool[int(rng.integers(0, len(pool)))])
    if kind == "bool":
        return bool(rng.integers(0, 2))
    options = list(spec["options"])
    return str(options[int(rng.integers(0, len(options)))])


def generate_challenge(image, registry, *, difficulty="Easy", rng=None):
    """Create a Parameter Sniper target image using a random ready filter and parameters."""
    validate_rgb(image)
    ready = {fid: item for fid, item in registry.items() if item.metadata["status"] == "ready"}
    if not ready:
        raise ValueError("No ready filters available to generate a challenge.")

    generator = rng if rng is not None else np.random.default_rng()
    filter_ids = sorted(ready)
    chosen_id = filter_ids[int(generator.integers(0, len(filter_ids)))]
    chosen = ready[chosen_id]

    params = {
        name: _sample_parameter(spec, generator)
        for name, spec in chosen.metadata["parameters"].items()
    }
    target = chosen.apply(image.copy(), **params)
    validate_rgb(target)
    return SniperChallenge(
        filter_id=chosen_id,
        filter_name=chosen.metadata["name"],
        secret_params=params,
        target_image=target,
        difficulty=difficulty,
    )


def evaluate_attempt(challenge, candidate_image, chosen_filter_id):
    """Score a player's attempt against the hidden target using SSIM and histogram similarity."""
    metrics = similarity_score(challenge.target_image, candidate_image)
    score = metrics["score"]
    if score >= 90.0:
        rating = "Sniper!"
    elif score >= 75.0:
        rating = "Sharp Eye"
    elif score >= 55.0:
        rating = "Close"
    else:
        rating = "Keep Tuning"
    return SniperResult(
        score=score,
        ssim=metrics["ssim"],
        histogram_similarity=metrics["histogram_similarity"],
        matched_filter=(chosen_filter_id == challenge.filter_id),
        rating=rating,
    )
