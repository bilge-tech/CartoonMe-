"""Bundled sample photos and paintings for the mini-games and the Painting Palette filter.

The images live in ``assets/samples`` (see ``assets/samples/CREDITS.txt`` for sources and
licences). They are inputs only: every game result is computed live by the filters.
"""

from functools import lru_cache
from pathlib import Path

from utils.image_utils import fit_within, load_image

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "assets" / "samples"

# File stem -> display name. Only files that exist on disk are offered.
PAINTINGS = {
    "starry_night": "The Starry Night (Van Gogh)",
    "great_wave": "The Great Wave (Hokusai)",
    "pearl_earring": "Girl with a Pearl Earring (Vermeer)",
    "the_kiss": "The Kiss (Klimt)",
    "impression_sunrise": "Impression, Sunrise (Monet)",
    "the_scream": "The Scream (Munch)",
    "night_watch": "The Night Watch (Rembrandt)",
    "birth_of_venus": "The Birth of Venus (Botticelli)",
    "water_lilies": "Water Lilies (Monet)",
    "grande_jatte": "A Sunday on La Grande Jatte (Seurat)",
    "composition_vii": "Composition VII (Kandinsky)",
}

PHOTOS = {
    "einstein": "Albert Einstein",
    "moon_landing": "Moon Landing",
    "blue_marble": "Planet Earth",
    "mona_lisa": "Mona Lisa",
    "eiffel_tower": "Eiffel Tower",
    "cat": "Cat",
    "astronaut_jemison": "Astronaut Mae Jemison",
    "astronaut_chawla": "Astronaut Kalpana Chawla",
    "artemis_crew": "Artemis II Crew",
}

_GROUPS = {"paintings": PAINTINGS, "photos": PHOTOS}


def available(group):
    """Return {key: display name} for the sample files of a group that exist on disk."""
    names = _GROUPS[group]
    return {key: name for key, name in names.items() if (SAMPLES_DIR / group / f"{key}.jpg").is_file()}


@lru_cache(maxsize=32)
def _load(group, key, max_side):
    image = load_image((SAMPLES_DIR / group / f"{key}.jpg").read_bytes())
    image = fit_within(image, max_side)
    image.setflags(write=False)  # The cached copy is shared, so keep it read-only.
    return image


def load_sample(group, key, max_side=800):
    """Return a fresh, writable RGB uint8 copy of a bundled sample image."""
    if key not in _GROUPS[group]:
        raise KeyError(f"Unknown {group} sample: {key!r}")
    return _load(group, key, max_side).copy()


def painting_key(display_name):
    """Map a painting display name back to its file key."""
    for key, name in PAINTINGS.items():
        if name == display_name:
            return key
    raise KeyError(f"Unknown painting: {display_name!r}")


# The bundled photo on which each filter looks its best ("Try it on a sample photo").
RECOMMENDED_PHOTO = {
    "cartoon": "astronaut_chawla",
    "sketch": "einstein",
    "pixel_art": "cat",
    "cartoon_night": "eiffel_tower",
    "spider_verse": "astronaut_jemison",
    "ghibli": "eiffel_tower",
    "painting_palette": "blue_marble",
    "time_machine": "moon_landing",
    "neon_glow": "artemis_crew",
    "pop_art": "mona_lisa",
}
