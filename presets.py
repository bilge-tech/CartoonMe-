"""Quick Presets: one-click multi-filter recipes for the timed live battle."""

# Curated multi-filter recipes for fast exploration during the live competition.
PRESETS = {
    "Comic Noir": [
        ("cartoon", {"smoothing": 3, "colors": 8, "line_thickness": 1.4, "line_strength": 1.0}),
        ("time_machine", {"era": "1920s Sepia Photo", "strength": 0.45}),
    ],
    "Cyber Arcade": [
        ("pixel_art", {"pixel_size": 10, "color_levels": 8}),
        ("neon_glow", {"glow_radius": 13, "edge_gain": 2.4, "background_dim": 0.25}),
    ],
    "Starry Toon": [
        ("cartoon", {"smoothing": 3, "colors": 10, "line_thickness": 1.4, "line_strength": 1.0}),
        ("painting_palette", {"painting": "The Starry Night (Van Gogh)", "strength": 0.7}),
    ],
    "Wave Sketchbook": [
        ("sketch", {"blur_strength": 21, "intensity": 1.0}),
        ("painting_palette", {"painting": "The Great Wave (Hokusai)", "strength": 0.6}),
    ],
}
