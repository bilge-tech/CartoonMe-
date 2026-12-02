"""Streamlit screen for the Find the Painting game (rules live in mini_games.py).

Only buttons and radios are used here, so the sidebar's widget order stays unchanged.
"""

import numpy as np
import streamlit as st

from filters._color_transfer import lab_statistics
from mini_games import (
    GAME_SIDE,
    Scoreboard,
    answer_round,
    draw_from_deck,
    new_painting_round,
    random_sample_photo,
)
from utils.image_utils import fit_within
from utils.samples import PAINTINGS, available, load_sample

SAMPLE = "Sample photo"
UPLOADED = "My uploaded photo"


def _rng():
    return np.random.default_rng()


def _board(game):
    return st.session_state.setdefault(f"mg_{game}_board", Scoreboard())


def _scoreline(board, round_number):
    """One compact line instead of three tall metric boxes, so the game fits on one screen."""
    streak = f" · Streak {board.streak} 🔥" if board.streak >= 2 else ""
    st.markdown(
        f"**Round {round_number}** · Score **{board.score}** · Correct {board.correct} / {board.rounds}{streak}"
    )


def _square(image):
    """Centre-crop to a square (slightly above centre, where faces usually are)."""
    side = min(image.shape[:2])
    top, left = (image.shape[0] - side) // 3, (image.shape[1] - side) // 2
    return image[top:top + side, left:left + side]


def _photo_source(editing, key):
    if editing is None:
        return SAMPLE
    return st.radio("Photo", [SAMPLE, UPLOADED], horizontal=True, key=key)


def _game_photo(editing, source, rng):
    if source == UPLOADED and editing is not None:
        return fit_within(editing.original, GAME_SIDE)
    # Never the same sample photo twice in a row.
    key, photo = random_sample_photo(rng, exclude=st.session_state.get("mg_last_photo"))
    st.session_state.mg_last_photo = key
    return photo


# --- Find the Painting ------------------------------------------------------------------

def _new_painting_round(editing, source):
    state = st.session_state
    rng = _rng()
    previous = state.get("mg_painting_round")
    correct, state.mg_painting_deck = draw_from_deck(
        state.get("mg_painting_deck", []), list(available("paintings")), rng,
        last=previous.painting if previous is not None else None,
    )
    state.mg_painting_round = new_painting_round(_game_photo(editing, source, rng), rng, correct=correct)
    state.mg_painting_count = state.get("mg_painting_count", 0) + 1


def _answer_painting(guess):
    answer_round(st.session_state.mg_painting_round, guess, _board("painting"))


def _lab_table(photo, painting, result):
    rows = []
    for label, image in (("Photo", photo), ("Painting", painting), ("Result", result)):
        mean, std = lab_statistics(image)
        rows.append({
            "Image": label,
            "Mean L": round(float(mean[0]), 1), "Mean A": round(float(mean[1]), 1),
            "Mean B": round(float(mean[2]), 1), "Std L": round(float(std[0]), 1),
            "Std A": round(float(std[1]), 1), "Std B": round(float(std[2]), 1),
        })
    return rows


def _title(key):
    """"The Kiss (Klimt)" -> "The Kiss": short enough for one line under a thumbnail."""
    return PAINTINGS[key].split(" (")[0]


def _choice_label(game_round, key):
    if not game_round.solved:
        return _title(key)
    if key == game_round.painting:
        return f"✅ {_title(key)}"
    return f"❌ {_title(key)}" if key == game_round.answer else _title(key)


def render_painting_game(editing):
    state = st.session_state
    st.subheader("Find the Painting")
    st.write("A photo has borrowed the colours of a famous painting. Which painting was it?")
    board = _board("painting")
    source = _photo_source(editing, "mg_painting_source")
    game_round = state.get("mg_painting_round")

    if game_round is None:
        st.button("Start the game", type="primary", key="mg_painting_new",
                  on_click=_new_painting_round, args=(editing, source))
        return

    # Top row: score, and once answered, the verdict and the Next button, always on screen.
    status, next_round = st.columns([3, 1], vertical_alignment="center")
    with status:
        _scoreline(board, state.get("mg_painting_count", 1))
        if game_round.solved:
            answer = PAINTINGS[game_round.painting]
            if game_round.answer == game_round.painting:
                st.markdown(f":green[**✅ Correct! It was {answer}.**]")
            else:
                st.markdown(f":red[**❌ Not quite. It was {answer}.**]")
    if game_round.solved:
        next_round.button("Next painting →", type="primary", key="mg_painting_next",
                          on_click=_new_painting_round, args=(editing, source), width="stretch")
    # A new key per round re-mounts the container, which plays the CSS slide-in animation.
    with st.container(key=f"mg-round-{state.get('mg_painting_count', 1)}"):
        original, recoloured = st.columns(2, gap="large")
        original.image(fit_within(game_round.photo, 520), caption="Original photo", width=340)
        recoloured.image(fit_within(game_round.result, 520), caption="Photo with the painting's colours", width=340)

        st.markdown("**Which painting lent its colours?**")
        for column, key in zip(st.columns(len(game_round.choices)), game_round.choices):
            column.image(_square(load_sample("paintings", key, max_side=260)), width=140)
            column.button(
                _choice_label(game_round, key), key=f"mg_painting_choice_{key}", width="stretch",
                help=PAINTINGS[key],
                disabled=game_round.solved, on_click=_answer_painting, args=(key,),
            )

        if game_round.solved:
            with st.expander("How does it work? (Reinhard colour transfer)"):
                before, painting_column = st.columns(2)
                painting = load_sample("paintings", game_round.painting, max_side=400)
                before.image(game_round.photo, caption="Original photo", width="stretch")
                painting_column.image(painting, caption=PAINTINGS[game_round.painting], width="stretch")
                st.write(
                    "The photo is converted to **LAB** (L = brightness, A = green↔red, B = blue↔yellow). "
                    "For each channel: `new = (pixel − photo mean) / photo std × painting std + painting mean`. "
                    "The result's means and spreads (std) now closely match the painting's "
                    "(not exactly: values are clipped to the valid colour range):"
                )
                st.dataframe(_lab_table(game_round.photo, painting, game_round.result), hide_index=True)
