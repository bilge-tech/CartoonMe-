import numpy as np
import pytest

from analysis import describe_histograms, intensity_histogram
from utils.editing import EditingSession


def test_histograms_compare_percentages_across_image_sizes():
    original = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    processed = np.full((3, 4, 3), 255, dtype=np.uint8)
    before = intensity_histogram(original)
    after = intensity_histogram(processed)

    assert before.shape == (256,)
    assert before[0] == before[255] == 50
    assert after[255] == 100
    assert before.sum() == after.sum() == 100
    assert "127.5 → 255.0 (+127.5" in describe_histograms(before, after)
    assert "50.0%" in describe_histograms(before, after)
    assert "distance: 0.0%" in describe_histograms(before, before)


def test_empty_image_is_rejected():
    empty = np.empty((0, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="nonempty"):
        intensity_histogram(empty)
    with pytest.raises(ValueError, match="nonempty"):
        EditingSession(empty)
