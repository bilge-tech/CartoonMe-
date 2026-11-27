"""Tests for Painting Palette, Time Machine, Paint by Numbers, k-means, and the mini-games."""

from pathlib import Path

import numpy as np
import pytest

from filters import paint_by_numbers, time_machine
from filters._color_transfer import lab_statistics, transfer_colors
from filters._kmeans import kmeans_colors, posterize
from mini_games import (
    COLOR_POINTS,
    COLOR_STAGES,
    Scoreboard,
    answer_round,
    new_color_round,
    new_painting_round,
    new_year_round,
)
from utils.filter_loader import discover_filters
from utils.image_utils import fit_within
from utils.samples import PAINTINGS, PHOTOS, available, load_sample

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"
NEW_IDS = ("painting_palette", "time_machine", "paint_by_numbers")


def photo(seed=3, shape=(64, 80, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_all_bundled_samples_load():
    assert available("paintings") == PAINTINGS
    assert available("photos") == PHOTOS
    image = load_sample("photos", "cat", max_side=200)
    assert image.dtype == np.uint8 and max(image.shape[:2]) == 200
    image[:] = 0  # Callers get their own copy, so the cache stays intact.
    assert load_sample("photos", "cat", max_side=200).any()


@pytest.mark.parametrize("filter_id", NEW_IDS)
def test_new_filters_follow_the_contract(filter_id):
    registry, errors = discover_filters()
    assert not errors
    selected = registry[filter_id]
    assert selected.metadata["status"] == "ready"
    image = photo()
    saved = image.copy()
    result = selected.apply(image)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert not np.shares_memory(result, image)
    np.testing.assert_array_equal(image, saved)
    # Deterministic, which Parameter Sniper relies on.
    np.testing.assert_array_equal(result, selected.apply(image))
    for shape in [(1, 1, 3), (1, 5, 3), (5, 1, 3)]:
        assert selected.apply(np.full(shape, 120, dtype=np.uint8)).shape == shape


def test_color_transfer_matches_reference_statistics():
    rng = np.random.default_rng(0)
    source = rng.integers(40, 120, (40, 50, 3), dtype=np.uint8)
    reference = rng.integers(120, 255, (30, 30, 3), dtype=np.uint8)
    ref_mean, ref_std = lab_statistics(reference)
    result = transfer_colors(source, ref_mean, ref_std)
    mean, _ = lab_statistics(result)
    np.testing.assert_allclose(mean, ref_mean, atol=3.0)
    np.testing.assert_allclose(transfer_colors(source, ref_mean, ref_std, strength=0.0), source, atol=1)
    with pytest.raises(ValueError):
        transfer_colors(source, ref_mean, ref_std, strength=1.5)


def test_kmeans_uses_k_colors_sorted_dark_to_light():
    image = photo(shape=(40, 40, 3))
    labels, centers = kmeans_colors(image, 5)
    assert labels.shape == (40, 40) and set(np.unique(labels)) <= set(range(5))
    brightness = centers @ np.array([0.299, 0.587, 0.114])
    assert np.all(np.diff(brightness) >= 0)
    assert len(np.unique(posterize(image, 3).reshape(-1, 3), axis=0)) <= 3
    # K larger than the number of distinct colours must not crash.
    flat = np.full((4, 4, 3), 9, dtype=np.uint8)
    assert kmeans_colors(flat, 8)[1].shape == (1, 3)


def test_time_machine_eras_differ_and_strength_zero_is_identity():
    image = photo()
    results = [time_machine.apply(image, era=era) for era in time_machine.ERAS]
    for index, first in enumerate(results):
        for second in results[index + 1:]:
            assert not np.array_equal(first, second)
    np.testing.assert_array_equal(time_machine.apply(image, strength=0.0), image)
    handheld = time_machine.apply(image, era="1989 Handheld Console")
    palette = {tuple(color) for color in time_machine.HANDHELD_PALETTE}
    assert {tuple(color) for color in handheld.reshape(-1, 3)} <= palette


def test_paint_by_numbers_page_has_ink_numbers_and_legend():
    image = load_sample("photos", "cat", max_side=300)
    page = paint_by_numbers.apply(image, colors=6)
    assert page.shape == image.shape
    ink = np.all(page == paint_by_numbers.INK, axis=2).mean()
    white = np.all(page == 255, axis=2).mean()
    assert 0.01 < ink < 0.5 and white > 0.3
    preview = paint_by_numbers.apply(image, colors=6, mode="Painted Preview", show_legend=False)
    assert not np.array_equal(page, preview)


def test_fit_within_never_enlarges():
    image = photo(shape=(30, 60, 3))
    assert fit_within(image, 100).shape == image.shape
    assert fit_within(image, 20).shape == (10, 20, 3)


def test_scoreboard_and_rounds():
    rng = np.random.default_rng(1)
    image = load_sample("photos", "einstein", max_side=120)

    board = Scoreboard()
    painting_round = new_painting_round(image, rng)
    assert painting_round.painting in painting_round.choices and len(painting_round.choices) == 4
    assert answer_round(painting_round, painting_round.painting, board)
    with pytest.raises(ValueError):
        answer_round(painting_round, painting_round.painting, board)

    year_round = new_year_round(image, rng, previous="2020s Anime")
    assert year_round.era != "2020s Anime"
    wrong = next(era for era in time_machine.ERAS if era != year_round.era)
    assert not answer_round(year_round, wrong, board)
    assert (board.score, board.rounds, board.correct, board.streak) == (100, 2, 1, 0)

    color_round = new_color_round(rng)
    assert color_round.subject in color_round.choices
    assert color_round.colors == COLOR_STAGES[0]
    first = color_round.image()
    assert len(np.unique(first.reshape(-1, 3), axis=0)) <= 2
    for _ in range(len(COLOR_STAGES) + 2):
        color_round.reveal_more()
    assert color_round.points == COLOR_POINTS[-1]


def test_mini_game_tabs_play_in_the_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not app.exception
    for key in ("mg_painting_new", "mg_year_new", "mg_color_new"):
        app.button(key=key).click().run()
        assert not app.exception

    painting_round = app.session_state.mg_painting_round
    app.button(key=f"mg_painting_choice_{painting_round.painting}").click().run()
    assert not app.exception
    assert app.session_state.mg_painting_board.score == 100

    app.button(key="mg_color_more").click().run()
    color_round = app.session_state.mg_color_round
    assert color_round.stage == 1
    app.button(key=f"mg_color_choice_{color_round.subject}").click().run()
    assert app.session_state.mg_color_board.score == COLOR_POINTS[1]

    year_round = app.session_state.mg_year_round
    app.button(key=f"mg_year_choice_{year_round.era}").click().run()
    assert not app.exception
    assert app.session_state.mg_year_board.correct == 1


def test_large_upload_is_downscaled_with_a_notice():
    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image

    large = np.zeros((100, 2000, 3), dtype=np.uint8)
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    app.file_uploader[0].set_value(("wide.png", export_image(large, "PNG"), "image/png")).run()
    assert not app.exception and not app.error
    assert app.session_state.editing.original.shape == (80, 1600, 3)
    assert any("Resized from 2000 × 100 to 1600 × 80" in item.value for item in app.info)
