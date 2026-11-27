"""Tests for the 5 new classical DIP filters, expanded analysis metrics, and Parameter Sniper."""

from pathlib import Path

import numpy as np
import pytest

from analysis import (
    compute_ssim,
    edge_density,
    rgb_channel_means,
    similarity_score,
    unique_color_count,
)
from game import PRESETS, evaluate_attempt, generate_challenge, prepare_game_image
from utils.filter_loader import discover_filters

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"
NEW_FILTER_IDS = ("pop_art", "oil_painting", "neon_glow", "miniature", "glitch")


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


def test_glitch_is_deterministic_for_parameter_sniper():
    glitch = discover_filters()[0]["glitch"]
    photo = np.random.default_rng(99).integers(0, 256, (50, 70, 3), dtype=np.uint8)
    first = glitch.apply(photo, rgb_shift=12, slice_intensity=0.6, scanlines=0.25)
    second = glitch.apply(photo, rgb_shift=12, slice_intensity=0.6, scanlines=0.25)
    np.testing.assert_array_equal(first, second)


def test_expanded_analysis_metrics():
    solid = np.full((20, 30, 3), (10, 100, 200), dtype=np.uint8)
    assert unique_color_count(solid) == 1
    assert edge_density(solid) == 0.0
    assert rgb_channel_means(solid) == pytest.approx((10.0, 100.0, 200.0))

    stripes = np.zeros((32, 32, 3), dtype=np.uint8)
    stripes[:, 16:] = 255
    assert unique_color_count(stripes) == 2
    assert edge_density(stripes) > 0.0

    assert compute_ssim(stripes, stripes) == pytest.approx(1.0, abs=1e-6)
    assert compute_ssim(stripes, 255 - stripes) < 0.2
    # Tiny 1x1 SSIM should not crash.
    assert compute_ssim(np.zeros((1, 1, 3), dtype=np.uint8), np.zeros((1, 1, 3), dtype=np.uint8)) == pytest.approx(1.0)

    perfect = similarity_score(stripes, stripes)
    assert perfect["score"] == 100.0
    assert perfect["ssim"] == 1.0
    assert perfect["histogram_similarity"] == 100.0


def test_parameter_sniper_game_flow_and_presets():
    registry, _ = discover_filters()
    large = np.random.default_rng(3).integers(0, 256, (900, 1200, 3), dtype=np.uint8)
    scaled = prepare_game_image(large, max_side=600)
    assert max(scaled.shape[:2]) == 600
    assert scaled.shape == (450, 600, 3)

    small = np.random.default_rng(5).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    challenge = generate_challenge(small, registry, difficulty="Easy", rng=np.random.default_rng(1))
    assert challenge.target_image.shape == small.shape
    exact = evaluate_attempt(challenge, challenge.target_image, challenge.filter_id)
    assert exact.score == 100.0
    assert exact.matched_filter is True
    assert exact.rating == "Sniper!"

    wrong = evaluate_attempt(challenge, small, "nonexistent")
    assert wrong.matched_filter is False

    # Every curated preset must run cleanly end-to-end.
    for preset_name, steps in PRESETS.items():
        current = small.copy()
        for filter_id, params in steps:
            current = registry[filter_id].apply(current, **params)
            assert current.shape == small.shape, preset_name
            assert current.dtype == np.uint8, preset_name


def test_streamlit_parameter_sniper_and_presets_flow():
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

    # Start and submit a round of Parameter Sniper.
    next(btn for btn in app.button if btn.label == "Start New Round").click().run()
    assert not app.exception
    assert app.session_state.sniper_challenge is not None

    next(btn for btn in app.button if btn.label == "Submit Attempt").click().run()
    assert not app.exception
    assert app.session_state.sniper_result is not None
    assert 0.0 <= app.session_state.sniper_result.score <= 100.0
