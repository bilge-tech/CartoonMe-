"""Rules and scoring for three audience mini-games, independent of Streamlit.

* Find the Painting  - a photo is recoloured with a painting's palette; guess which painting.
* Which Year?        - a photo is restyled by the Time Machine; guess the era.
* How Many Colours?  - a photo is revealed with 2, 3, 4 ... k-means colours; name it early.

Every challenge image is computed live by the filters: nothing is pre-rendered.
"""

from dataclasses import dataclass, field

import numpy as np

from filters import painting_palette, time_machine
from filters._kmeans import posterize
from utils.samples import PAINTINGS, available, load_sample

CHOICES = 4
# "How Many Colours?" reveal steps and the points for a correct guess at each step.
COLOR_STAGES = (2, 3, 4, 6, 8, 12, 16)
COLOR_POINTS = (100, 80, 65, 50, 35, 20, 10)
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


@dataclass
class YearRound:
    photo: np.ndarray
    era: str
    result: np.ndarray
    answer: str | None = None

    @property
    def solved(self):
        return self.answer is not None


@dataclass
class ColorRound:
    photo: np.ndarray
    subject: str  # Key of the correct sample photo.
    choices: list
    stage: int = 0
    answer: str | None = None
    _images: dict = field(default_factory=dict, repr=False)

    @property
    def solved(self):
        return self.answer is not None

    @property
    def colors(self):
        return COLOR_STAGES[self.stage]

    @property
    def points(self):
        return COLOR_POINTS[self.stage]

    def image(self):
        """The photo painted with only ``colors`` k-means colours (cached per stage)."""
        if self.stage not in self._images:
            self._images[self.stage] = posterize(self.photo, self.colors)
        return self._images[self.stage]

    def reveal_more(self):
        if self.stage < len(COLOR_STAGES) - 1:
            self.stage += 1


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


def new_painting_round(photo, rng):
    paintings = list(available("paintings"))
    if len(paintings) < 2:
        raise ValueError("At least two sample paintings are needed for this game.")
    correct = paintings[int(rng.integers(len(paintings)))]
    result = painting_palette.apply(photo, painting=PAINTINGS[correct])
    return PaintingRound(photo, correct, _pick_choices(rng, correct, paintings), result)


def new_year_round(photo, rng, previous=None):
    eras = [era for era in time_machine.ERAS if era != previous]
    era = eras[int(rng.integers(len(eras)))]
    return YearRound(photo, era, time_machine.apply(photo, era=era))


def new_color_round(rng, previous=None):
    subject, photo = random_sample_photo(rng, exclude=previous)
    return ColorRound(photo, subject, _pick_choices(rng, subject, list(available("photos"))))


def answer_round(game_round, guess, board, points=100):
    """Store the guess, update the scoreboard, and return whether it was right."""
    if game_round.solved:
        raise ValueError("This round has already been answered.")
    correct = {
        PaintingRound: lambda r: r.painting,
        YearRound: lambda r: r.era,
        ColorRound: lambda r: r.subject,
    }[type(game_round)](game_round)
    game_round.answer = guess
    is_correct = guess == correct
    board.record(is_correct, points)
    return is_correct
