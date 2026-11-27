"""Streamlit workspace for uploading, editing, and exporting photographs."""

from pathlib import Path

import streamlit as st

from analysis import describe_histograms, intensity_histogram
from utils.editing import EditingSession
from utils.filter_loader import discover_filters
from utils.image_utils import export_image, load_image

ROOT = Path(__file__).resolve().parent


def sync_upload(uploaded, state):
    identity = uploaded.file_id if uploaded is not None else None
    if state.get("upload_identity") == identity:
        saved = state.get("editing")
        if saved is not None:
            state.editing = EditingSession.restore(saved)
        return
    state.upload_identity = identity
    state.editing = None
    state.upload_error = None
    if uploaded is not None:
        try:
            state.editing = EditingSession(load_image(uploaded.getvalue()))
        except ValueError as exc:
            state.upload_error = str(exc)


def reset_parameters(filter_id, specs):
    defaults = {name: spec["default"] for name, spec in specs.items()}
    st.session_state.filter_parameters[filter_id] = defaults
    for name, value in defaults.items():
        st.session_state[f"parameter:{filter_id}:{name}"] = value


def render_parameters(filter_id, specs):
    saved = st.session_state.filter_parameters.setdefault(filter_id, {})
    st.markdown("**Filter Settings**")
    for name, spec in specs.items():
        key = f"parameter:{filter_id}:{name}"
        if key not in st.session_state:
            st.session_state[key] = saved.get(name, spec["default"])
        kind = spec["type"]
        if kind in {"int", "float"}:
            cast = int if kind == "int" else float
            value = st.slider(
                spec["label"], min_value=cast(spec["min"]),
                max_value=cast(spec["max"]), step=cast(spec["step"]), key=key,
            )
        elif kind == "bool":
            value = st.checkbox(spec["label"], key=key)
        else:
            value = st.selectbox(spec["label"], spec["options"], key=key)
        saved[name] = value
    return saved


def render_controls(registry, errors):
    state = st.session_state
    if "filter_parameters" not in state:
        state.filter_parameters = {}
    uploaded = st.file_uploader("Image Upload", type=["jpg", "jpeg", "png"], key="photo")
    sync_upload(uploaded, state)
    if state.get("upload_error"):
        st.error(state.upload_error)

    for error in errors:
        st.warning(error)
    ready = {key: item for key, item in registry.items() if item.metadata["status"] == "ready"}
    pending = [item.metadata["name"] for item in registry.values() if item.metadata["status"] == "coming_soon"]
    editing = state.get("editing")
    if ready:
        filter_id = st.selectbox(
            "Filters", list(ready), format_func=lambda key: ready[key].metadata["name"],
        )
        selected = ready[filter_id]
        specs = selected.metadata["parameters"]
        parameters = render_parameters(filter_id, specs)
        stack = st.checkbox("Stack Filters", key="stack_filters", value=False)
        st.caption("Enable to apply multiple filters on top of each other.")
        if st.button("Apply Filter", type="primary", disabled=editing is None, width="stretch"):
            try:
                editing.apply(selected, parameters, stack=stack)
            except Exception as exc:
                st.error(f"Could not apply {selected.metadata['name']}: {exc}")
        st.button(
            "Reset Parameters", on_click=reset_parameters, args=(filter_id, specs),
            disabled=not specs, width="stretch",
        )
    else:
        st.info("No filters are available.")

    has_history = editing is not None and bool(editing.history)
    undo, reset = st.columns(2)
    if undo.button("Undo", disabled=not has_history, width="stretch"):
        editing.undo()
        st.rerun()
    if reset.button("Reset Image", disabled=not has_history, width="stretch"):
        editing.reset()
        st.rerun()
    if pending:
        with st.expander("Coming Soon"):
            for name in pending:
                st.write(name)

    return editing, Path(uploaded.name).stem if uploaded is not None else "photo"


def render_analysis(editing):
    if editing is None:
        st.caption("Upload an image to compare intensity distributions.")
        return
    original, processed = editing.original, editing.current
    original_histogram = intensity_histogram(original)
    processed_histogram = intensity_histogram(processed)

    st.line_chart(
        {"Intensity": range(256), "Original": original_histogram, "Processed": processed_histogram},
        x="Intensity", y=["Original", "Processed"], x_label="Grayscale intensity",
        y_label="Pixels (%)", height=280,
    )
    st.caption("Both curves share the same axes. Higher intensities represent lighter pixels.")
    st.write(describe_histograms(original_histogram, processed_histogram))

    original_height, original_width = original.shape[:2]
    height, width = processed.shape[:2]
    st.write(f"**Original dimensions**  {original_width} × {original_height} px")
    st.write(f"**Processed dimensions**  {width} × {height} px")
    total_ms = sum(edit.processing_seconds for edit in editing.applied_filters) * 1000
    st.write(f"**Total filter processing time**  {total_ms:.2f} ms")
    st.caption("Timing includes filter execution for the currently applied steps.")
    render_history(editing, include_timing=True)


def render_history(editing, *, include_timing=False):
    applied = editing.applied_filters if editing is not None else []
    if not applied:
        st.caption("Applied filters and their settings will appear here.")
        return
    for index, edit in enumerate(applied, start=1):
        st.write(f"{index}. {edit.name}")
        details = [
            f"{name.replace('_', ' ').title()} = {value}" for name, value in edit.parameters.items()
        ]
        if include_timing:
            details.append(f"{edit.processing_seconds * 1000:.2f} ms")
        if details:
            st.caption(" · ".join(details))


def render_workspace(editing, filename):
    original, processed = st.columns(2)
    original_image = editing.original if editing is not None else None
    processed_image = editing.current if editing is not None else None
    for column, title, image, hint in (
        (original, "Original Image", original_image, "Upload a JPG or PNG to start editing."),
        (processed, "Processed Image", processed_image, "Your edits will appear here."),
    ):
        with column.container(border=True):
            st.subheader(title)
            if image is None:
                st.info(hint)
            else:
                st.image(image, width="stretch")

    if editing is not None:
        png, jpg = st.columns(2)
        for column, label, extension, fmt, mime in (
            (png, "Download PNG", "png", "PNG", "image/png"),
            (jpg, "Download JPG", "jpg", "JPEG", "image/jpeg"),
        ):
            column.download_button(
                label, lambda image=editing.current, fmt=fmt: export_image(image, fmt),
                file_name=f"{filename}-processed.{extension}", mime=mime,
                on_click="ignore", width="stretch",
            )

    st.subheader("Applied Filters")
    render_history(editing)

    with st.expander("Technical Analysis"):
        render_analysis(editing)


def main():
    st.set_page_config(page_title="Cartoon Me!", layout="wide", initial_sidebar_state="expanded")
    st.html(f"<style>{(ROOT / 'assets' / 'styles.css').read_text(encoding='utf-8')}</style>")
    st.html("""
        <header class="studio-header">
            <p class="studio-label">Creative Photo Studio</p>
            <h1>Cartoon Me!</h1>
            <p>Transform your photos with classic image processing filters.</p>
        </header>
    """)
    registry, errors = discover_filters()
    with st.sidebar:
        editing, filename = render_controls(registry, errors)
    render_workspace(editing, filename)


if __name__ == "__main__":
    main()
