"""Tests for the Pop Art and Neon Glow filters, expanded analysis metrics, and Quick Presets."""

from pathlib import Path

import numpy as np
import pytest

from analysis import edge_density, rgb_channel_means, unique_color_count
from presets import PRESETS
from utils.filter_loader import discover_filters

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"
NEW_FILTER_IDS = ("pop_art", "neon_glow")


@pytest.mark.parametrize("filter_id", NEW_FILTER_IDS)
def test_new_filter_contract_and_parameter_sensitivity(filter_id):
    registry, errors = discover_filters()
    assert not errors
    selected = registry[filter_id]
    assert selected.metadata["status"] == "ready"

    rng = np.random.default_rng(7)
    photo = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    saved = photo.copy()
    result = selected.apply(photo)

    assert result.shape == photo.shape
    assert result.dtype == np.uint8
    assert not np.shares_memory(result, photo)
    assert not np.array_equal(result, photo)
    np.testing.assert_array_equal(photo, saved)

    for name, spec in selected.metadata["parameters"].items():
        if spec["type"] in {"int", "float"}:
            low = selected.apply(photo, **{name: spec["min"]})
            high = selected.apply(photo, **{name: spec["max"]})
            assert not np.array_equal(low, high), f"{filter_id}.{name} had no effect"
        elif spec["type"] == "choice":
            first = selected.apply(photo, **{name: spec["options"][0]})
            second = selected.apply(photo, **{name: spec["options"][-1]})
            assert not np.array_equal(first, second), f"{filter_id}.{name} options identical"

    # Tiny and degenerate dimensions must never crash.
    for shape in [(1, 1, 3), (1, 5, 3), (5, 1, 3)]:
        tiny = np.full(shape, 120, dtype=np.uint8)
        out = selected.apply(tiny)
        assert out.shape == shape
        assert out.dtype == np.uint8


def test_expanded_analysis_metrics():
    solid = np.full((20, 30, 3), (10, 100, 200), dtype=np.uint8)
    assert unique_color_count(solid) == 1
    assert edge_density(solid) == 0.0
    assert rgb_channel_means(solid) == pytest.approx((10.0, 100.0, 200.0))

    stripes = np.zeros((32, 32, 3), dtype=np.uint8)
    stripes[:, 16:] = 255
    assert unique_color_count(stripes) == 2
    assert edge_density(stripes) > 0.0


def test_presets_run_end_to_end():
    registry, _ = discover_filters()
    small = np.random.default_rng(5).integers(0, 256, (48, 64, 3), dtype=np.uint8)

    # Every curated preset must run cleanly end-to-end.
    for preset_name, steps in PRESETS.items():
        current = small.copy()
        for filter_id, params in steps:
            current = registry[filter_id].apply(current, **params)
            assert current.shape == small.shape, preset_name
            assert current.dtype == np.uint8, preset_name


def test_streamlit_presets_flow():
    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image

    photo = np.random.default_rng(21).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    app = AppTest.from_file(APP_FILE, default_timeout=20).run()
    app.file_uploader[0].set_value(("scene.png", export_image(photo, "PNG"), "image/png")).run()
    assert not app.exception

    # Apply a Quick Preset in Studio tab.
    next(btn for btn in app.button if btn.label == "Comic Noir").click().run()
    assert not app.exception
    assert len(app.session_state.editing.applied_filters) == 2
