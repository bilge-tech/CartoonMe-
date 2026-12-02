"""Tests for Cartoon Me Pro, Painting Palette, Time Machine, k-means, and Find the Painting."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from filters import cartoon, time_machine
from filters._color_transfer import lab_statistics, transfer_colors
from filters._kmeans import kmeans_colors, posterize
from mini_games import Scoreboard, answer_round, draw_from_deck, new_painting_round
from utils.filter_loader import discover_filters
from utils.image_utils import fit_within
from utils.samples import PAINTINGS, PHOTOS, available, load_sample

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"
SHOW_IDS = ("spider_verse", "ghibli")
NEW_IDS = ("painting_palette", "time_machine", "cartoon", "cartoon_night", *SHOW_IDS)


def photo(seed=3, shape=(64, 80, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_all_bundled_samples_load():
    assert available("paintings") == PAINTINGS
    assert available("photos") == PHOTOS
    image = load_sample("photos", "cat", max_side=200)
    assert image.dtype == np.uint8 and max(image.shape[:2]) == 200
    image[:] = 0  # Callers get their own copy, so the cache stays intact.
    assert load_sample("photos", "cat", max_side=200).any()


def test_bundled_paintings_have_distinct_colour_moods():
    # The game shows only the LAB mean and spread of a painting, so two paintings with nearly the
    # same statistics would give the same picture and an unfair round. The closest pair today
    # (Girl with a Pearl Earring / The Night Watch) is 15.7 apart.
    stats = {
        key: np.concatenate([np.ravel(part) for part in lab_statistics(load_sample("paintings", key, max_side=400))])
        for key in available("paintings")
    }
    keys = list(stats)
    for i, first in enumerate(keys):
        for second in keys[i + 1:]:
            distance = np.linalg.norm(stats[first] - stats[second])
            assert distance >= 15, f"{first} and {second} look too alike ({distance:.1f})"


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
    assert list(time_machine.ERAS) == [
        "1890s Cyanotype", "1920s Sepia Photo", "1989 Handheld Console", "2020s Anime",
    ]
    image = photo()
    results = [time_machine.apply(image, era=era) for era in time_machine.ERAS]
    for index, first in enumerate(results):
        for second in results[index + 1:]:
            assert not np.array_equal(first, second)
    np.testing.assert_array_equal(time_machine.apply(image, strength=0.0), image)
    handheld = time_machine.apply(image, era="1989 Handheld Console")
    palette = {tuple(color) for color in time_machine.HANDHELD_PALETTE}
    assert {tuple(color) for color in handheld.reshape(-1, 3)} <= palette


def test_fit_within_never_enlarges():
    image = photo(shape=(30, 60, 3))
    assert fit_within(image, 100).shape == image.shape
    assert fit_within(image, 20).shape == (10, 20, 3)


def test_deck_shows_every_painting_before_repeating():
    pool = list(PAINTINGS)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        deck, drawn = [], []
        for _ in range(3 * len(pool)):
            key, deck = draw_from_deck(deck, pool, rng, last=drawn[-1] if drawn else None)
            drawn.append(key)
        # Each block of len(pool) draws is one full deck: every painting exactly once.
        for start in range(0, len(drawn), len(pool)):
            assert sorted(drawn[start:start + len(pool)]) == sorted(pool)
        # Never the same painting twice in a row, not even where one deck ends and the next starts.
        assert all(first != second for first, second in zip(drawn, drawn[1:]))


def test_deck_skips_paintings_that_disappeared():
    rng = np.random.default_rng(0)
    key, deck = draw_from_deck(["gone", "the_kiss"], ["the_kiss", "the_scream"], rng)
    assert (key, deck) == ("the_kiss", [])


def test_round_uses_the_requested_answer():
    rng = np.random.default_rng(2)
    image = load_sample("photos", "cat", max_side=120)
    painting_round = new_painting_round(image, rng, correct="night_watch")
    assert painting_round.painting == "night_watch" and "night_watch" in painting_round.choices
    with pytest.raises(KeyError):
        new_painting_round(image, rng, correct="not_a_painting")


def test_scoreboard_and_rounds():
    rng = np.random.default_rng(1)
    image = load_sample("photos", "einstein", max_side=120)

    board = Scoreboard()
    painting_round = new_painting_round(image, rng)
    assert painting_round.painting in painting_round.choices and len(painting_round.choices) == 4
    assert answer_round(painting_round, painting_round.painting, board)
    with pytest.raises(ValueError):
        answer_round(painting_round, painting_round.painting, board)

    second = new_painting_round(image, rng)
    wrong = next(key for key in second.choices if key != second.painting)
    assert not answer_round(second, wrong, board)
    assert (board.score, board.rounds, board.correct, board.streak) == (100, 2, 1, 0)


def test_mini_game_tabs_play_in_the_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not app.exception
    app.button(key="open_game").click().run()  # The game card on the start screen.
    assert app.session_state.view == "🎮 Find the Painting"
    app.button(key="mg_painting_new").click().run()
    assert not app.exception

    painting_round = app.session_state.mg_painting_round
    app.button(key=f"mg_painting_choice_{painting_round.painting}").click().run()
    assert not app.exception
    assert app.session_state.mg_painting_board.score == 100
    # The correct choice is marked and the next round starts from the button under the choices.
    assert app.button(key=f"mg_painting_choice_{painting_round.painting}").label.startswith("✅")
    app.button(key="mg_painting_next").click().run()
    assert not app.exception
    assert app.session_state.mg_painting_count == 2
    assert not app.session_state.mg_painting_round.solved
    assert app.session_state.mg_painting_board.rounds == 1
    # Several more rounds: neither the painting nor the sample photo repeats back to back.
    previous_photo = app.session_state.mg_last_photo
    for _ in range(4):
        current = app.session_state.mg_painting_round
        app.button(key=f"mg_painting_choice_{current.painting}").click().run()
        app.button(key="mg_painting_next").click().run()
        new_round = app.session_state.mg_painting_round
        assert new_round.painting != current.painting
        assert app.session_state.mg_last_photo != previous_photo
        previous_photo = app.session_state.mg_last_photo


def test_large_upload_is_downscaled_with_a_notice():
    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image

    large = np.zeros((100, 2000, 3), dtype=np.uint8)
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    app.file_uploader[0].set_value(("wide.png", export_image(large, "PNG"), "image/png")).run()
    assert not app.exception and not app.error
    assert app.session_state.editing.original.shape == (80, 1600, 3)
    assert any("Resized from 2000 × 100 to 1600 × 80" in item.value for item in app.info)


def test_cartoon_me_pro_flat_colours_and_ink_lines():
    image = load_sample("photos", "cat", max_side=300)
    result = cartoon.apply(image, colors=6, line_strength=0.0)
    # Without lines, only the k-means colours remain.
    assert len(np.unique(result.reshape(-1, 3), axis=0)) <= 6
    inked = cartoon.apply(image, colors=6)
    darker = (inked.astype(int).sum(axis=2) < result.astype(int).sum(axis=2) - 30).mean()
    assert 0.005 < darker < 0.4  # Lines cover some, but not most, of the picture.

    # XDoG draws a line along a step edge and leaves flat areas white.
    step = np.zeros((40, 40), dtype=np.uint8)
    step[:, 20:] = 200
    lines = cartoon.xdog_lines(step, 1.4)
    assert lines[:, :10].min() > 0.99 and lines[:, 30:].min() > 0.99
    assert lines[:, 15:25].min() < 0.2


@pytest.mark.parametrize("filter_id", SHOW_IDS)
def test_show_styles_react_to_every_setting(filter_id):
    selected = discover_filters()[0][filter_id]
    image = load_sample("photos", "astronaut_chawla", max_side=240)
    for name, spec in selected.metadata["parameters"].items():
        low = selected.apply(image, **{name: spec["min"]})
        high = selected.apply(image, **{name: spec["max"]})
        assert not np.array_equal(low, high), f"{filter_id}.{name} had no effect"


def test_cartoon_night_finds_real_skies_only():
    from filters import cartoon_night
    from filters._cartoon_tools import flat_regions

    def sky_share(key):
        image = load_sample("photos", key, max_side=300)
        labels, centers = flat_regions(image, 10)
        return cartoon_night.sky_mask(image, labels, centers).mean()

    assert sky_share("eiffel_tower") > 0.5  # A clear blue sky.
    assert sky_share("cat") > 0.4  # A cloudy sky behind branches.
    assert sky_share("astronaut_chawla") == 0  # The orange suit and the flag are not sky.
    assert sky_share("moon_landing") == 0  # Textured lunar ground is not sky.

    tower = load_sample("photos", "eiffel_tower", max_side=300)
    plain = cartoon_night.apply(tower, stars=0, moon=False)
    assert not np.array_equal(plain, cartoon_night.apply(tower, stars=200, moon=False))
    assert not np.array_equal(plain, cartoon_night.apply(tower, stars=0, moon=True))
    # The night version is much darker than the daytime photo.
    assert plain.mean() < 0.6 * tower.mean()
    assert not np.array_equal(cartoon_night.apply(tower, darkness=0.25), cartoon_night.apply(tower, darkness=0.75))


def test_categories_gallery_and_sample_button():
    from streamlit.testing.v1 import AppTest

    from utils.samples import RECOMMENDED_PHOTO

    registry = discover_filters()[0]
    assert {item.metadata["category"] for item in registry.values()} == {
        "Course Essentials", "Cartoon Worlds", "Creative Effects",
    }
    assert {key for key, item in registry.items() if item.metadata["category"] == "Course Essentials"} == {
        "cartoon", "sketch", "pixel_art",
    }
    assert set(RECOMMENDED_PHOTO) == set(registry)

    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert "editing" not in app.session_state or app.session_state.editing is None
    app.button(key="gallery_cat").click().run()
    assert app.session_state.editing is not None and not app.exception

    app.radio(key="filter_category").set_value("🎬 Cartoon Worlds").run()
    app.selectbox[0].set_value("cartoon_night").run()
    app.button(key="try_sample").click().run()
    assert app.session_state.source_name == "eiffel_tower"
    next(button for button in app.button if button.label == "Apply Filter").click().run()
    assert not app.exception
    assert app.session_state.editing.applied_filters[0].name == "Cartoon Night"


def test_apply_animates_result_and_explains_the_effect():
    from streamlit.testing.v1 import AppTest

    from presenter_notes import NOTES

    assert set(NOTES) == set(discover_filters()[0])
    app = AppTest.from_file(APP_FILE, default_timeout=60).run()
    app.button(key="gallery_astronaut_chawla").click().run()
    next(button for button in app.button if button.label == "Apply Filter").click().run()
    assert not app.exception
    assert app.session_state.applied_count == 1
    assert any("applied in" in toast.value for toast in app.toast)
    assert any(item.value == "#### 🗣️ How it works" for item in app.markdown)
    app.radio(key="view").set_value("🎮 Find the Painting").run()
    app.radio(key="view").set_value("🎨 Studio").run()
    assert not app.exception and app.session_state.view == "🎨 Studio"
