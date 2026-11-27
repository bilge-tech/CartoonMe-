"""K-means colour clustering shared by Paint by Numbers and the "How Many Colours?" game.

Idea in one sentence: group every pixel with the K "average colours" it is closest to.

1. Take a random sample of pixels (fast even for big photos).
2. OpenCV's k-means finds K centre colours that minimise the distance of the sample to them.
3. Every pixel of the full image is then labelled with its nearest centre colour.
"""

import cv2
import numpy as np

SAMPLE_SIZE = 20_000
SEED = 0


def kmeans_colors(image, k):
    """Return ``(labels, centers)``.

    ``labels`` is an int32 array of shape (height, width) holding values 0..K-1 and
    ``centers`` is a uint8 array of shape (K, 3). Centres are sorted from dark to light,
    so colour number 1 is always the darkest. Results are deterministic for a given input.
    """
    pixels = image.reshape(-1, 3).astype(np.float32)

    # Step 1: a reproducible random sample keeps k-means fast on large photos.
    rng = np.random.default_rng(SEED)
    if len(pixels) > SAMPLE_SIZE:
        sample = pixels[rng.choice(len(pixels), SAMPLE_SIZE, replace=False)]
    else:
        sample = pixels
    # K cannot exceed the number of distinct colours (e.g. a flat or 1-pixel image).
    k = max(1, min(int(k), len(np.unique(sample, axis=0))))

    # Step 2: k-means++ picks well-spread starting centres; 3 attempts keep the best result.
    if k == 1:
        # One colour needs no clustering (and OpenCV misreads a single-row sample).
        centers = sample.mean(axis=0, keepdims=True)
    else:
        cv2.setRNGSeed(SEED)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Sort centres by brightness so the numbering is stable and easy to read.
    order = np.argsort(centers @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
    centers = centers[order]

    # Step 3: label every pixel with its nearest centre (squared Euclidean distance in RGB).
    best = np.full(len(pixels), np.inf, dtype=np.float32)
    labels = np.zeros(len(pixels), dtype=np.int32)
    for index, center in enumerate(centers):
        distance = ((pixels - center) ** 2).sum(axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        labels[closer] = index

    height, width = image.shape[:2]
    return labels.reshape(height, width), np.clip(np.rint(centers), 0, 255).astype(np.uint8)


def posterize(image, k):
    """Repaint the image with only its K k-means colours."""
    labels, centers = kmeans_colors(image, k)
    return centers[labels]
