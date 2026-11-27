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
    new_painting_round,
    random_sample_photo,
)
from utils.image_utils import fit_within
from utils.samples import PAINTINGS, load_sample

SAMPLE = "Sample photo"
UPLOADED = "My uploaded photo"


def _rng():
    return np.random.default_rng()


def _board(game):
    return st.session_state.setdefault(f"mg_{game}_board", Scoreboard())


def _show_scoreboard(board):
    score, accuracy, streak = st.columns(3)
    score.metric("Score", board.score)
    accuracy.metric("Correct", f"{board.correct} / {board.rounds}")
    streak.metric("Streak", f"{board.streak} 🔥" if board.streak >= 2 else board.streak)


def _photo_source(editing, key):
    if editing is None:
        return SAMPLE
    return st.radio("Photo", [SAMPLE, UPLOADED], horizontal=True, key=key)


def _game_photo(editing, source):
    if source == UPLOADED and editing is not None:
        return fit_within(editing.original, GAME_SIDE)
    return random_sample_photo(_rng())[1]


def _show_result(game_round, correct_label, guess_label):
    if game_round.answer is None:
        return
    if game_round.answer == correct_label:
        st.success(f"Correct! It was **{guess_label}**.")
    else:
        st.error(f"Not quite. The answer was **{guess_label}**.")


# --- Find the Painting ------------------------------------------------------------------

def _new_painting_round(editing, source):
    st.session_state.mg_painting_round = new_painting_round(_game_photo(editing, source), _rng())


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
        })
    return rows


def render_painting_game(editing):
    st.subheader("Find the Painting")
    st.write(
        "A photo has borrowed the colour palette of a famous painting. "
        "Which painting did the colours come from?"
    )
    board = _board("painting")
    source = _photo_source(editing, "mg_painting_source")
    st.button("New Round", type="primary", key="mg_painting_new",
              on_click=_new_painting_round, args=(editing, source))
    _show_scoreboard(board)

    game_round = st.session_state.get("mg_painting_round")
    if game_round is None:
        st.caption("Click **New Round** to start.")
        return

    before, after = st.columns(2)
    before.image(game_round.photo, caption="Original photo", width="stretch")
    after.image(game_round.result, caption="Recoloured photo", width="stretch")

    st.markdown("**Which painting lent its colours?**")
    for column, key in zip(st.columns(len(game_round.choices)), game_round.choices):
        column.image(load_sample("paintings", key, max_side=300), width="stretch")
        column.button(
            PAINTINGS[key], key=f"mg_painting_choice_{key}", width="stretch",
            disabled=game_round.solved, on_click=_answer_painting, args=(key,),
        )

    _show_result(game_round, game_round.painting, PAINTINGS[game_round.painting])
    if game_round.solved:
        with st.expander("How does it work? (Reinhard colour transfer)", expanded=True):
            st.write(
                "The photo is converted to **LAB** (L = brightness, A = green↔red, B = blue↔yellow). "
                "For each channel: `new = (pixel − photo mean) / photo std × painting std + painting mean`. "
                "The result's averages now match the painting's:"
            )
            painting = load_sample("paintings", game_round.painting, max_side=400)
            st.dataframe(_lab_table(game_round.photo, painting, game_round.result), hide_index=True)
