"""Rules and scoring for the Find the Painting game, independent of Streamlit.

A photo is recoloured with a painting's palette and the players guess which painting.
Every challenge image is computed live by the Painting Palette filter: nothing is pre-rendered.
"""

from dataclasses import dataclass

import numpy as np

from filters import painting_palette
from utils.samples import PAINTINGS, available, load_sample

CHOICES = 4
GAME_SIDE = 600  # Game images are downscaled so each round is generated instantly.


@dataclass
class Scoreboard:
    score: int = 0
    rounds: int = 0
    correct: int = 0
    streak: int = 0

    def record(self, is_correct, points):
        """Add one answered round; a correct answer earns ``points`` and extends the streak."""
        self.rounds += 1
        if is_correct:
            self.correct += 1
            self.streak += 1
            self.score += points
        else:
            self.streak = 0


@dataclass
class PaintingRound:
    photo: np.ndarray
    painting: str  # Key of the correct painting.
    choices: list
    result: np.ndarray
    answer: str | None = None

    @property
    def solved(self):
        return self.answer is not None


def random_sample_photo(rng, exclude=None):
    """Pick a random bundled photo; returns (key, image)."""
    keys = [key for key in available("photos") if key != exclude] or list(available("photos"))
    if not keys:
        raise ValueError("No sample photos found in assets/samples/photos.")
    key = keys[int(rng.integers(len(keys)))]
    return key, load_sample("photos", key, max_side=GAME_SIDE)


def _pick_choices(rng, correct, pool):
    """Return ``CHOICES`` options in random order, always including ``correct``."""
    decoys = [item for item in pool if item != correct]
    picked = list(rng.choice(decoys, size=min(CHOICES - 1, len(decoys)), replace=False))
    options = [correct, *picked]
    rng.shuffle(options)
    return [str(option) for option in options]


def draw_from_deck(deck, pool, rng, last=None):
    """Draw the next answer like a card from a shuffled deck; returns (key, remaining deck).

    Every painting comes up once before any repeats. When the deck runs out it is reshuffled,
    and if the new deck would start with ``last`` (the previous answer), that card is swapped
    to the back so the same painting never appears twice in a row.
    """
    deck = [key for key in deck if key in pool]  # Drop paintings that are no longer on disk.
    if not deck:
        deck = [str(key) for key in rng.permutation(list(pool))]
        if len(deck) > 1 and deck[0] == last:
            deck[0], deck[-1] = deck[-1], deck[0]
    return deck[0], deck[1:]


def new_painting_round(photo, rng, correct=None):
    """Build one round; ``correct`` picks the answer (random when omitted)."""
    paintings = list(available("paintings"))
    if len(paintings) < 2:
        raise ValueError("At least two sample paintings are needed for this game.")
    if correct is None:
        correct = paintings[int(rng.integers(len(paintings)))]
    elif correct not in paintings:
        raise KeyError(f"Unknown painting: {correct!r}")
    result = painting_palette.apply(photo, painting=PAINTINGS[correct])
    return PaintingRound(photo, correct, _pick_choices(rng, correct, paintings), result)


def answer_round(game_round, guess, board, points=100):
    """Store the guess, update the scoreboard, and return whether it was right."""
    if game_round.solved:
        raise ValueError("This round has already been answered.")
    correct = {
        PaintingRound: lambda r: r.painting,
    }[type(game_round)](game_round)
    game_round.answer = guess
    is_correct = guess == correct
    board.record(is_correct, points)
    return is_correct
