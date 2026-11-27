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
from game import (
    PRESETS,
    evaluate_attempt,
    generate_challenge,
    prepare_game_image,
)
from utils.editing import EditingSession
from utils.filter_loader import discover_filters
from utils.image_utils import export_image, fit_within, load_image
from mini_games_ui import render_color_count_game, render_painting_game, render_year_game

ROOT = Path(__file__).resolve().parent
# Uploads larger than this are shrunk so filters stay fast during the timed live battle.
MAX_UPLOAD_SIDE = 1600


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
    state.upload_notice = None
    state.sniper_challenge = None
    state.sniper_result = None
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


def reset_parameters(filter_id, specs):
    defaults = {name: spec["default"] for name, spec in specs.items()}
    st.session_state.filter_parameters[filter_id] = defaults
    for name, value in defaults.items():
        st.session_state[f"parameter:{filter_id}:{name}"] = value


def render_parameters(filter_id, specs, *, key_prefix="parameter", store=None):
    saved = store if store is not None else st.session_state.filter_parameters.setdefault(filter_id, {})
    if key_prefix == "parameter":
        st.markdown("**Filter Settings**")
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
    uploaded = st.file_uploader("Image Upload", type=["jpg", "jpeg", "png"], key="photo")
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
    if ready:
        filter_id = st.selectbox(
            "Filters", list(ready), format_func=lambda key: ready[key].metadata["name"],
        )
        selected = ready[filter_id]
        techniques = ", ".join(selected.metadata["techniques"])
        st.markdown(f"*{selected.metadata['description']}*")
        if techniques:
            st.markdown(f"**DIP:** {techniques}")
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


def render_presets(editing, registry):
    ready = {key: item for key, item in registry.items() if item.metadata["status"] == "ready"}
    available = {
        name: steps for name, steps in PRESETS.items()
        if all(filter_id in ready for filter_id, _ in steps)
    }
    if not available:
        return
    with st.expander("Quick Presets (Live Battle)"):
        cols = st.columns(len(available))
        for col, (preset_name, steps) in zip(cols, available.items()):
            chain = " → ".join(ready[fid].metadata["name"].replace(" Effect", "").replace(" Filter", "") for fid, _ in steps)
            if col.button(preset_name, help=chain, disabled=editing is None, width="stretch"):
                try:
                    for idx, (fid, params) in enumerate(steps):
                        editing.apply(ready[fid], params, stack=(idx > 0))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not apply preset {preset_name}: {exc}")


def render_workspace(editing, filename, registry):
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

    render_presets(editing, registry)

    st.subheader("Applied Filters")
    render_history(editing)

    with st.expander("Technical Analysis"):
        render_analysis(editing)


def render_parameter_sniper(editing, registry):
    state = st.session_state
    st.subheader("Parameter Sniper — Match the Target Image")
    st.write(
        "Reverse-engineer the hidden DIP filter settings to match the target image. "
        "Your score combines Structural Similarity (SSIM, 70%) and Grayscale Histogram Similarity (30%)."
    )

    if editing is None:
        st.info("Upload a JPG or PNG photo in the left sidebar to play Parameter Sniper.")
        return

    ready = {key: item for key, item in registry.items() if item.metadata["status"] == "ready"}
    if not ready:
        st.info("No ready filters available for the game.")
        return

    best_score = state.get("sniper_best_score", 0.0)
    rounds_played = state.get("sniper_rounds", 0)
    ctrl_left, ctrl_mid, ctrl_right = st.columns([2, 1, 1])
    difficulty = ctrl_left.radio(
        "Difficulty",
        ["Easy (Filter Shown)", "Hard (Filter Hidden)"],
        horizontal=True,
        key="sniper_difficulty",
    )
    if ctrl_mid.button("Start New Round", type="primary", width="stretch"):
        game_img = prepare_game_image(editing.original, max_side=600)
        mode = "Easy" if difficulty.startswith("Easy") else "Hard"
        state.sniper_game_image = game_img
        state.sniper_challenge = generate_challenge(game_img, ready, difficulty=mode)
        state.sniper_result = None
        state.sniper_params = {}
        # Clear previous round slider keys so new round starts from defaults.
        for key in [k for k in state if k.startswith("sniper:")]:
            del state[key]
        st.rerun()
    ctrl_right.metric("Best Score", f"{best_score:.1f} / 100", delta=f"{rounds_played} rounds", delta_color="off")

    challenge = state.get("sniper_challenge")
    if challenge is None:
        st.caption("Click **Start New Round** to generate a secret target image from your uploaded photo.")
        return

    game_img = state.sniper_game_image
    if challenge.difficulty == "Easy":
        chosen_id = challenge.filter_id
        st.markdown(f"**Target Filter:** `{challenge.filter_name}` — tune the parameters below to match the target.")
    else:
        chosen_id = st.selectbox(
            "Guess the Filter",
            list(ready),
            format_func=lambda key: ready[key].metadata["name"],
            key="sniper_filter_guess",
        )

    chosen_filter = ready[chosen_id]
    sniper_store = state.setdefault("sniper_params", {}).setdefault(chosen_id, {})
    attempt_params = render_parameters(
        chosen_id, chosen_filter.metadata["parameters"],
        key_prefix="sniper", store=sniper_store,
    )
    candidate_img = chosen_filter.apply(game_img.copy(), **attempt_params)

    target_col, attempt_col = st.columns(2)
    with target_col.container(border=True):
        st.subheader("Secret Target")
        st.image(challenge.target_image, width="stretch")
    with attempt_col.container(border=True):
        st.subheader("Your Live Attempt")
        st.image(candidate_img, width="stretch")

    if st.button("Submit Attempt", type="primary", width="stretch"):
        result = evaluate_attempt(challenge, candidate_img, chosen_id)
        state.sniper_result = result
        state.sniper_rounds = state.get("sniper_rounds", 0) + 1
        state.sniper_best_score = max(state.get("sniper_best_score", 0.0), result.score)

    result = state.get("sniper_result")
    if result is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Match Score", f"{result.score:.1f} / 100")
        m2.metric("Rating", result.rating)
        m3.metric("SSIM", f"{result.ssim:.3f}")
        m4.metric("Histogram Match", f"{result.histogram_similarity:.1f}%")

        secret_summary = ", ".join(f"{k}={v}" for k, v in challenge.secret_params.items())
        if result.matched_filter:
            st.success(f"Filter matched! Secret target: **{challenge.filter_name}** ({secret_summary})")
        else:
            st.warning(f"Filter mismatch. Secret target was **{challenge.filter_name}** ({secret_summary})")


def main():
    st.set_page_config(page_title="Cartoon Me!", layout="wide", initial_sidebar_state="expanded")
    st.html(f"<style>{(ROOT / 'assets' / 'styles.css').read_text(encoding='utf-8')}</style>")
    st.html("""
        <header class="studio-header">
            <p class="studio-label">Creative Photo Studio</p>
            <h1>Cartoon Me!</h1>
            <p>Transform your photos with classical digital image processing filters and test your eye in Parameter Sniper.</p>
        </header>
    """)
    registry, errors = discover_filters()
    with st.sidebar:
        editing, filename = render_controls(registry, errors)

    tab_studio, tab_game, tab_painting, tab_year, tab_colors = st.tabs([
        "Photo Studio", "Parameter Sniper Game", "Find the Painting", "Which Year?", "How Many Colours?",
    ])
    with tab_studio:
        render_workspace(editing, filename, registry)
    with tab_game:
        render_parameter_sniper(editing, registry)
    with tab_painting:
        render_painting_game(editing)
    with tab_year:
        render_year_game(editing)
    with tab_colors:
        render_color_count_game()


if __name__ == "__main__":
    main()
