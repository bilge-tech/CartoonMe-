"""Reinhard colour transfer: give a photo the colour "mood" of a reference image.

Why LAB? In the LAB colour space L holds brightness and A/B hold colour (green-red and
blue-yellow), and the three channels are nearly independent. That lets us adjust each one
on its own with a single formula:

    new = (pixel - photo_mean) / photo_std * reference_std + reference_mean

Subtracting the mean and dividing by the standard deviation "neutralises" the photo's
colours; multiplying and adding the reference's statistics paints the reference's colours in.
"""

import cv2
import numpy as np

EPSILON = 1e-6
MAX_RATIO = 3.0  # Largest allowed std amplification per channel.


def lab_statistics(image):
    """Return the per-channel mean and standard deviation of an RGB image in LAB space."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    pixels = lab.reshape(-1, 3)
    return pixels.mean(axis=0), pixels.std(axis=0)


def transfer_colors(image, reference_mean, reference_std, strength=1.0):
    """Apply the reference LAB statistics to ``image`` and blend by ``strength`` (0 to 1)."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Strength must be between 0 and 1.")

    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    mean, std = lab.reshape(-1, 3).mean(axis=0), lab.reshape(-1, 3).std(axis=0)

    # The Reinhard formula, applied to L, A and B at once thanks to NumPy broadcasting.
    # A black-and-white photo has almost no colour spread (std close to 0), so the ratio
    # reference_std / std would blow tiny noise up into rainbow speckles. Capping the ratio
    # keeps the photo's structure while the mean shift still adds the painting's tint.
    ratio = np.minimum(reference_std / (std + EPSILON), MAX_RATIO)
    transferred = (lab - mean) * ratio + reference_mean

    # Strength 0 keeps the photo, 1 uses the full reference colours.
    blended = (1.0 - strength) * lab + strength * transferred
    blended[..., 0] = np.clip(blended[..., 0], 0, 100)  # L must stay in 0..100.
    rgb = cv2.cvtColor(blended.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
