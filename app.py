"""Streamlit workspace for uploading, editing, analyzing, and playing with DIP filters."""

from pathlib import Path

import streamlit as st

from analysis import (
    describe_histograms,
    edge_density,
    intensity_histogram,
    rgb_channel_means,
    unique_color_count,
)
from presenter_notes import NOTES
from utils.editing import EditingSession
from utils.filter_loader import discover_filters
from utils.image_utils import export_image, fit_within, load_image
from utils.samples import PHOTOS, RECOMMENDED_PHOTO, available, load_sample
from mini_games_ui import render_painting_game

ROOT = Path(__file__).resolve().parent
# Uploads larger than this are shrunk so filters stay fast during the timed live battle.
MAX_UPLOAD_SIDE = 1600
# Filter categories in the order they are offered; filters without a category are "Creative".
CATEGORIES = {
    "Course Essentials": "⭐ Course Essentials",
    "Cartoon Worlds": "🎬 Cartoon Worlds",
    "Creative Effects": "🎨 Creative Effects",
}
ALL_EFFECTS = "🗂️ All Effects"
STUDIO = "🎨 Studio"
GAME = "🎮 Find the Painting"


def sync_upload(uploaded, state):
    identity = uploaded.file_id if uploaded is not None else None
    if state.get("upload_identity") == identity:
        saved = state.get("editing")
        if saved is not None:
            state.editing = EditingSession.restore(saved)
        return
    state.upload_identity = identity
    state.source_name = Path(uploaded.name).stem if uploaded is not None else "photo"
    state.editing = None
    state.upload_error = None
    state.upload_notice = None
    if uploaded is not None:
        try:
            image = load_image(uploaded.getvalue())
        except ValueError as exc:
            state.upload_error = str(exc)
            return
        height, width = image.shape[:2]
        if max(height, width) > MAX_UPLOAD_SIDE:
            image = fit_within(image, MAX_UPLOAD_SIDE)
            state.upload_notice = (
                f"Resized from {width} × {height} to {image.shape[1]} × {image.shape[0]} px "
                "for faster processing."
            )
        state.editing = EditingSession(image)


def use_sample(key):
    """Load a bundled photo into the editor (button callback, runs before the next rerun)."""
    state = st.session_state
    state.editing = EditingSession(load_sample("photos", key, max_side=MAX_UPLOAD_SIDE))
    state.source_name = key
    state.upload_error = None
    state.upload_notice = None


def category_of(item):
    return item.metadata.get("category", "Creative Effects")


def reset_parameters(filter_id, specs):
    defaults = {name: spec["default"] for name, spec in specs.items()}
    st.session_state.filter_parameters[filter_id] = defaults
    for name, value in defaults.items():
        st.session_state[f"parameter:{filter_id}:{name}"] = value


def render_parameters(filter_id, specs, *, key_prefix="parameter", store=None):
    saved = store if store is not None else st.session_state.filter_parameters.setdefault(filter_id, {})
    for name, spec in specs.items():
        key = f"{key_prefix}:{filter_id}:{name}"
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

    st.markdown("### ① Photo")
    uploaded = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"], key="photo")
    sync_upload(uploaded, state)
    if state.get("upload_error"):
        st.error(state.upload_error)
    if state.get("upload_notice"):
        st.info(state.upload_notice)
    for error in errors:
        st.warning(error)

    ready = {key: item for key, item in registry.items() if item.metadata["status"] == "ready"}
    pending = [item.metadata["name"] for item in registry.values() if item.metadata["status"] == "coming_soon"]
    editing = state.get("editing")
    if not ready:
        st.info("No filters are available.")
        return editing, state.get("source_name", "photo")

    st.markdown("### ② Effect")
    present = [name for name in CATEGORIES if any(category_of(item) == name for item in ready.values())]
    labels = [CATEGORIES[name] for name in present] + [ALL_EFFECTS]
    choice = st.radio("Category", labels, key="filter_category")
    shown = {
        key: item for key, item in ready.items()
        if choice == ALL_EFFECTS or CATEGORIES.get(category_of(item)) == choice
    }
    filter_id = st.selectbox("Effect", list(shown), format_func=lambda key: shown[key].metadata["name"])
    selected = shown[filter_id]
    st.markdown(f"*{selected.metadata['description']}*")
    note = NOTES.get(filter_id)
    if note or selected.metadata["techniques"]:
        with st.expander("How it works"):
            if note:
                st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(note["steps"], start=1)))
            if selected.metadata["techniques"]:
                st.markdown("**DIP techniques:** " + ", ".join(selected.metadata["techniques"]))
    sample = RECOMMENDED_PHOTO.get(filter_id)
    if sample in available("photos"):
        st.button(f"🖼️ Try it on a sample photo: {PHOTOS[sample]}", key="try_sample",
                  on_click=use_sample, args=(sample,), width="stretch")

    specs = selected.metadata["parameters"]
    st.markdown("### ③ Settings")
    parameters = render_parameters(filter_id, specs)
    st.button(
        "Reset Parameters", on_click=reset_parameters, args=(filter_id, specs),
        disabled=not specs, width="stretch",
    )

    st.markdown("### ④ Apply")
    if st.button("Apply Filter", type="primary", disabled=editing is None, width="stretch"):
        try:
            editing.apply(selected, parameters, stack=stack_enabled())
        except Exception as exc:
            st.error(f"Could not apply {selected.metadata['name']}: {exc}")
        else:
            state.applied_count = state.get("applied_count", 0) + 1
            state.animate_result = True
            seconds = editing.history[-1].processing_seconds
            st.toast(f"✨ {selected.metadata['name']} applied in {seconds * 1000:.0f} ms")
    st.checkbox("Stack Filters", key="stack_filters", value=False)
    st.caption("Enable to apply multiple filters on top of each other.")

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

    return editing, state.get("source_name", "photo")


def stack_enabled():
    return bool(st.session_state.get("stack_filters", False))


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

    orig_colors = unique_color_count(original)
    proc_colors = unique_color_count(processed)
    orig_edges = edge_density(original)
    proc_edges = edge_density(processed)
    orig_rgb = rgb_channel_means(original)
    proc_rgb = rgb_channel_means(processed)

    col_colors, col_edges, col_rgb = st.columns(3)
    col_colors.metric(
        "Unique Colors", f"{proc_colors:,}",
        delta=f"{proc_colors - orig_colors:+,} vs original",
    )
    col_edges.metric(
        "Edge Density", f"{proc_edges:.2f}%",
        delta=f"{proc_edges - orig_edges:+.2f}%",
    )
    col_rgb.metric(
        "Mean RGB (Processed)",
        f"{proc_rgb[0]:.0f} / {proc_rgb[1]:.0f} / {proc_rgb[2]:.0f}",
        delta=f"Orig: {orig_rgb[0]:.0f}/{orig_rgb[1]:.0f}/{orig_rgb[2]:.0f}",
        delta_color="off",
    )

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


def render_library(title):
    """Every bundled photo as a clickable card: the start screen and the photo library."""
    st.markdown(title)
    photos = list(available("photos"))
    per_row = 6
    for start in range(0, len(photos), per_row):
        row = photos[start:start + per_row]
        for column, key in zip(st.columns(per_row), row):
            photo = load_sample("photos", key, max_side=320)
            side = min(photo.shape[:2])
            top, left = (photo.shape[0] - side) // 3, (photo.shape[1] - side) // 2
            column.image(photo[top:top + side, left:left + side], caption=PHOTOS[key], width="stretch")
            column.button("Use this photo", key=f"gallery_{key}", on_click=use_sample, args=(key,), width="stretch")


def render_explanation(editing, registry):
    """Presenter notes for the effects that produced the current result."""
    names = {item.metadata["name"]: key for key, item in registry.items()}
    applied = [names[edit.name] for edit in editing.applied_filters if edit.name in names]
    notes = [(key, NOTES[key]) for key in dict.fromkeys(applied) if key in NOTES]
    if not notes:
        return
    with st.container(border=True):
        st.markdown("#### 🗣️ How it works")
        for key, note in notes:
            st.markdown(f"**{registry[key].metadata['name']}** — {note['pitch']}")
            st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(note["steps"], start=1)))


def set_presenting(value):
    st.session_state.presenting = value


def render_presentation(editing, registry):
    """Projector view: big before/after and the explanation; everything else is hidden."""
    # Hide the sidebar (and its open/close arrow) while presenting.
    st.html("""<style>
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
    </style>""")
    st.button("✖ Exit presentation", key="exit_presentation", on_click=set_presenting, args=(False,))
    if editing is None:
        st.info("Load a photo and apply an effect first; then the result is shown here, large.")
        return
    original, processed = st.columns(2)
    with original.container(border=True):
        st.subheader("Before")
        st.image(editing.original, width="stretch")
    with processed.container(border=True):
        st.subheader("After")
        st.image(editing.current, width="stretch")
    with st.container(key="presenter"):
        render_explanation(editing, registry)


def go_to(view):
    st.session_state.view = view


def render_game_card():
    with st.container(border=True):
        text, action = st.columns([3, 1], vertical_alignment="center")
        text.markdown(
            "#### 🎮 Find the Painting\n"
            "A photo borrows the colours of a famous painting. Can the audience guess which one?"
        )
        action.button("Play now →", key="open_game", type="primary", on_click=go_to, args=(GAME,), width="stretch")


def render_workspace(editing, filename, registry):
    state = st.session_state
    if editing is None:
        render_library("#### 👋 Upload a photo in the sidebar — or pick one of ours:")
        render_game_card()
    else:
        animate = state.pop("animate_result", False)
        original, processed = st.columns(2)
        with original.container(border=True):
            st.subheader("Original")
            st.image(editing.original, width="stretch")
        # A new key re-mounts the container, which replays the CSS reveal animation.
        result_key = f"result-fresh-{state.get('applied_count', 0)}" if animate else "result"
        with processed.container(border=True, key=result_key):
            st.subheader("Result")
            st.image(editing.current, width="stretch")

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
        render_explanation(editing, registry)
        render_game_card()
        with st.expander("📷 Photo library — switch to another photo"):
            render_library("Pick any bundled photo; the current edits are replaced.")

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
            <p>Upload a photo, pick an effect, press <b>Apply</b>. Every effect is pure classical image processing.</p>
        </header>
    """)
    registry, errors = discover_filters()
    with st.sidebar:
        editing, filename = render_controls(registry, errors)

    if st.session_state.get("presenting"):
        render_presentation(editing, registry)
        return
    navigation, presenting = st.columns([4, 1], vertical_alignment="center")
    with navigation:
        view = st.radio("View", [STUDIO, GAME], horizontal=True, key="view", label_visibility="collapsed")
    presenting.button("🖥️ Presentation mode", key="start_presentation", on_click=set_presenting,
                      args=(True,), width="stretch", help="Hide the controls and show the result large.")
    if view == GAME:
        st.button("← Back to the studio", key="back_to_studio", on_click=go_to, args=(STUDIO,))
        render_painting_game(editing)
    else:
        render_workspace(editing, filename, registry)


if __name__ == "__main__":
    main()
