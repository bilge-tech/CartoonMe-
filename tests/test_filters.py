import importlib
from pathlib import Path

import numpy as np
import pytest

from filters import sepia
from utils.editing import EditingSession
from utils.filter_loader import Filter, discover_filters

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"


def test_sepia_coefficients_and_contract():
    original = np.array([[[100, 150, 200], [255, 255, 255]]], dtype=np.uint8)
    saved = original.copy()
    result = sepia.apply(original)

    np.testing.assert_array_equal(result, [[[192, 171, 134], [255, 255, 239]]])
    np.testing.assert_array_equal(original, saved)
    assert result.dtype == np.uint8
    assert result.shape == original.shape
    assert not np.shares_memory(result, original)


def test_sepia_parameter_endpoints():
    photo = np.array([[[0, 200, 100], [240, 200, 0]]], dtype=np.uint8)
    np.testing.assert_array_equal(sepia.apply(photo, intensity=0), photo)
    np.testing.assert_array_equal(
        sepia.apply(photo, intensity=0, brightness=0.5), [[[0, 100, 50], [120, 100, 0]]]
    )
    np.testing.assert_array_equal(
        sepia.apply(photo, intensity=0, brightness=1.5), [[[0, 255, 150], [255, 255, 0]]]
    )
    with pytest.raises(ValueError):
        sepia.apply(photo, intensity=1.1)


def test_filter_discovery():
    registry, errors = discover_filters()
    assert not errors
    assert registry["sepia"].metadata["status"] == "ready"
    for filter_id in ("cartoon", "sketch", "pixel_art"):
        assert registry[filter_id].metadata["status"] == "ready"
    assert "example_negative" not in registry


@pytest.mark.parametrize("filter_id", ["cartoon", "sketch", "pixel_art"])
def test_required_filter_output_and_parameter_effects(filter_id):
    selected = discover_filters()[0][filter_id]
    photo = np.random.default_rng(42).integers(0, 256, (57, 83, 3), dtype=np.uint8)
    saved = photo.copy()
    result = selected.apply(photo)
    assert result.shape == photo.shape
    assert result.dtype == np.uint8
    assert not np.shares_memory(result, photo)
    assert not np.array_equal(result, photo)

    for name, spec in selected.metadata["parameters"].items():
        low = selected.apply(photo, **{name: spec["min"]})
        high = selected.apply(photo, **{name: spec["max"]})
        assert not np.array_equal(low, high), name

    np.testing.assert_array_equal(photo, saved)
    for shape in [(1, 1, 3), (1, 5, 3), (5, 1, 3)]:
        assert selected.apply(np.zeros(shape, dtype=np.uint8)).shape == shape
    if filter_id == "sketch":
        np.testing.assert_array_equal(result[..., 0], result[..., 1])
        np.testing.assert_array_equal(result[..., 1], result[..., 2])


@pytest.mark.parametrize("filename", ["photo.jpg", "photo.jpeg", "photo.png"])
def test_required_filters_in_the_app(filename):
    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image, load_image

    app = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert next(button for button in app.button if button.label == "Apply Filter").disabled
    app.file_uploader[0].set_value((filename, b"invalid", "application/octet-stream")).run()
    assert app.error and not app.exception
    assert next(button for button in app.button if button.label == "Apply Filter").disabled

    photo = np.random.default_rng(12).integers(0, 256, (49, 61, 3), dtype=np.uint8)
    is_png = filename.endswith(".png")
    encoded = export_image(photo, "PNG" if is_png else "JPEG")
    app.file_uploader[0].set_value((filename, encoded, "image/png" if is_png else "image/jpeg")).run()
    assert not app.error and not app.exception

    registry = discover_filters()[0]
    expected = load_image(encoded)
    app.checkbox(key="stack_filters").check().run()
    for filter_id in ("cartoon", "sketch", "pixel_art"):
        app.selectbox[0].set_value(filter_id).run()
        assert [item.value for item in app.sidebar.caption] == [
            "Enable to apply multiple filters on top of each other.",
        ]
        if filter_id == "cartoon":
            app.slider[0].set_value(50).run()
            assert not app.exception
            assert not app.session_state.editing.history
        params = {"smoothing": 50} if filter_id == "cartoon" else {}
        expected = registry[filter_id].apply(expected, **params)
        next(button for button in app.button if button.label == "Apply Filter").click().run()
        assert not app.error and not app.exception
        np.testing.assert_array_equal(app.session_state.editing.current, expected)

    assert [edit.name for edit in app.session_state.editing.applied_filters] == [
        "Cartoon Effect", "Pencil Sketch Effect", "Pixel Art Effect",
    ]
    assert all(edit.processing_seconds > 0 for edit in app.session_state.editing.history)
    assert any("Histogram distance" in item.value for item in app.markdown)
    assert any("61 × 49" in item.value for item in app.markdown)


def test_discovery_adds_new_filter_and_survives_broken_modules(tmp_path, monkeypatch):
    import filters
    from streamlit.testing.v1 import AppTest

    (tmp_path / "test_filter.py").write_text(
        'METADATA = {"id": "test_filter", "name": "Test Filter", '
        '"description": "Synthetic fixture.", "techniques": [], "status": "ready", '
        '"parameters": {"passes": {"label": "Passes", "type": "int", "min": 1, '
        '"max": 5, "default": 2, "step": 1}, '
        '"enabled": {"label": "Enabled", "type": "bool", "default": True}, '
        '"mode": {"label": "Mode", "type": "choice", "default": "A", "options": ["A", "B"]}}}\n'
        'def apply(image, *, passes, enabled, mode):\n    return image.copy()\n',
        encoding="utf-8",
    )
    (tmp_path / "test_broken.py").write_text('raise RuntimeError("broken fixture")\n', encoding="utf-8")
    (tmp_path / "test_incomplete.py").write_text('METADATA = {"id": "incomplete"}\n', encoding="utf-8")
    monkeypatch.setattr(filters, "__path__", [*filters.__path__, str(tmp_path)])
    importlib.invalidate_caches()
    registry, errors = discover_filters()

    assert {"test_filter", "sepia"} <= registry.keys()
    assert len(errors) == 2
    assert any("test_broken.py" in error and "broken fixture" in error for error in errors)
    assert any("test_incomplete.py" in error for error in errors)

    app = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert {"Sepia Filter", "Test Filter"} <= set(app.selectbox[0].options)
    app.selectbox[0].set_value("test_filter").run()
    assert not app.exception
    assert app.slider[0].value == 2
    assert app.checkbox[0].value is True
    assert app.selectbox[1].value == "A"
    assert len(app.warning) == 2


def test_sequential_history_undo_and_reset():
    original = np.full((3, 7, 3), 100, dtype=np.uint8)
    editing = EditingSession(original)
    selected = Filter(sepia.METADATA, sepia.apply)
    first = {"intensity": 1.0, "brightness": 1.0}
    second = {"intensity": 0.5, "brightness": 0.5}
    editing.apply(selected, first)
    expected_first = sepia.apply(original, **first)
    editing.apply(selected, second, stack=True)
    np.testing.assert_array_equal(editing.current, sepia.apply(expected_first, **second))
    assert [entry.parameters for entry in editing.history] == [first, second]
    first["intensity"] = 0
    assert editing.history[0].parameters["intensity"] == 1.0
    editing.undo()
    np.testing.assert_array_equal(editing.current, expected_first)
    editing.reset()
    assert not editing.history
    assert editing.current is original
    np.testing.assert_array_equal(original, np.full((3, 7, 3), 100, dtype=np.uint8))


def test_failed_filter_preserves_pixels_and_history():
    def invalid_filter(image):
        image[:] = 0
        return image[..., 0]

    original = np.full((2, 3, 3), 100, dtype=np.uint8)
    editing = EditingSession(original)
    with pytest.raises(ValueError):
        editing.apply(Filter({"name": "Invalid"}, invalid_filter), {})
    assert np.all(original == 100)
    assert not editing.history


def test_streamlit_restores_pre_stack_session_on_rerun():
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image

    class LegacyEditingSession:
        def __init__(self, original, history):
            self.original = original
            self.history = history

        def apply(self, selected_filter, parameters):
            pytest.fail("The app called the legacy apply method.")

    photo = np.full((3, 5, 3), 100, dtype=np.uint8)
    app = AppTest.from_file(APP_FILE, default_timeout=20).run()
    app.file_uploader[0].set_value(("legacy.png", export_image(photo, "PNG"), "image/png")).run()
    first = sepia.apply(photo)
    second = sepia.apply(first)
    app.session_state.editing = LegacyEditingSession(photo, [
        SimpleNamespace(name="Sepia Filter", parameters={}, image=first),
        SimpleNamespace(name="Sepia Filter", parameters={}, image=second, processing_seconds=0.001),
    ])

    app.selectbox[0].set_value("sepia").run()
    assert not app.error and not app.exception
    assert [item.value for item in app.sidebar.caption] == [
        "Enable to apply multiple filters on top of each other.",
    ]
    editing = app.session_state.editing
    assert isinstance(editing, EditingSession)
    np.testing.assert_array_equal(editing.current, second)
    assert len(editing.applied_filters) == 2
    assert [edit.processing_seconds for edit in editing.applied_filters] == [0.0, 0.001]

    next(button for button in app.button if button.label == "Apply Filter").click().run()
    assert not app.error and not app.exception
    np.testing.assert_array_equal(app.session_state.editing.current, first)
    assert len(app.session_state.editing.applied_filters) == 1
    next(button for button in app.button if button.label == "Undo").click().run()
    assert not app.error and not app.exception
    np.testing.assert_array_equal(app.session_state.editing.current, second)
    assert len(app.session_state.editing.applied_filters) == 2


def test_streamlit_controls_and_upload_replacement(monkeypatch):
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.testing.v1 import AppTest

    from utils.image_utils import export_image, load_image

    photo = np.full((2, 4, 3), 100, dtype=np.uint8)

    downloads = {}
    download_button = DeltaGenerator.download_button

    def capture_download(column, label, data, **kwargs):
        downloads[label] = data
        return download_button(column, label, data, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", capture_download)
    app = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert [checkbox.label for checkbox in app.checkbox] == ["Stack Filters"]
    assert app.checkbox(key="stack_filters").value is False
    assert any(item.value == "Enable to apply multiple filters on top of each other." for item in app.caption)
    app.selectbox[0].set_value("sepia").run()

    def upload(image, name):
        app.file_uploader[0].set_value((name, export_image(image, "PNG"), "image/png")).run()
        assert not app.exception

    upload(photo, "first.png")
    assert not app.exception
    assert app.slider[0].value == app.slider[1].value == 1.0

    def click(label):
        button = next(button for button in app.button if button.label == label)
        button.click().run()
        assert not app.exception

    app.slider[0].set_value(0.5).run()
    assert not app.session_state.editing.history
    click("Apply Filter")
    first = sepia.apply(photo, intensity=0.5)
    np.testing.assert_array_equal(app.session_state.editing.current, first)
    click("Reset Parameters")
    assert app.slider[0].value == 1.0
    assert len(app.session_state.editing.history) == 1
    click("Apply Filter")
    second = sepia.apply(photo)
    np.testing.assert_array_equal(app.session_state.editing.current, second)
    assert len(app.session_state.editing.applied_filters) == 1
    np.testing.assert_array_equal(load_image(downloads["Download PNG"]()), second)
    np.testing.assert_allclose(load_image(downloads["Download JPG"]()), second, atol=3)

    app.checkbox(key="stack_filters").check().run()
    np.testing.assert_array_equal(app.session_state.editing.current, second)
    assert len(app.session_state.editing.applied_filters) == 1
    click("Apply Filter")
    stacked = sepia.apply(second)
    np.testing.assert_array_equal(app.session_state.editing.current, stacked)
    assert len(app.session_state.editing.applied_filters) == 2
    assert sum(item.value == "2. Sepia Filter" for item in app.markdown) == 2

    app.checkbox(key="stack_filters").uncheck().run()
    np.testing.assert_array_equal(app.session_state.editing.current, stacked)
    assert len(app.session_state.editing.applied_filters) == 2
    click("Apply Filter")
    np.testing.assert_array_equal(app.session_state.editing.current, second)
    assert len(app.session_state.editing.applied_filters) == 1
    assert all(item.value != "2. Sepia Filter" for item in app.markdown)
    total_ms = app.session_state.editing.applied_filters[0].processing_seconds * 1000
    assert any(f"**Total filter processing time**  {total_ms:.2f} ms" in item.value for item in app.markdown)
    np.testing.assert_array_equal(load_image(downloads["Download PNG"]()), second)

    click("Undo")
    np.testing.assert_array_equal(app.session_state.editing.current, stacked)
    assert len(app.session_state.editing.applied_filters) == 2
    click("Undo")
    np.testing.assert_array_equal(app.session_state.editing.current, second)
    click("Undo")
    np.testing.assert_array_equal(app.session_state.editing.current, first)
    click("Reset Image")
    assert not app.session_state.editing.history
    np.testing.assert_array_equal(app.session_state.editing.current, photo)
    click("Apply Filter")
    upload(np.zeros((3, 1, 3), dtype=np.uint8), "second.png")
    assert not app.session_state.editing.history
    assert app.session_state.editing.current.shape == (3, 1, 3)
