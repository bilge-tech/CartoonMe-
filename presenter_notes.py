"""Short, plain-language explanations of every effect, shown in the studio for presenting.

Each entry has a one-sentence pitch and 3-4 steps. The full technical explanation (formulas,
parameters, likely questions) lives in docs/FILTER_TECHNIQUES.md.
"""

NOTES = {
    "cartoon": {
        "pitch": "Smooth the photo, keep only a few colours, then draw ink lines on top.",
        "steps": [
            "Bilateral filter (3x): removes texture such as skin pores, but keeps edges sharp.",
            "K-means: repaints the photo with about 10 of its own colours.",
            "XDoG: subtracts two Gaussian blurs; the difference is negative at edges -> ink lines.",
            "Multiply the lines onto the flat colours.",
        ],
    },
    "sketch": {
        "pitch": "A pencil drawing on white paper, made with one division per pixel.",
        "steps": [
            "Convert to grayscale and invert it (a negative).",
            "Blur the negative with a Gaussian filter.",
            "Colour dodge: gray / (1 - blurred negative). Flat areas turn white, edges stay dark.",
        ],
    },
    "pixel_art": {
        "pitch": "Big square pixels and few colours, like an old video game.",
        "steps": [
            "Shrink the photo with area averaging (each new pixel = average of a block).",
            "Round every colour channel to a few even levels (colour quantization).",
            "Enlarge with nearest neighbour, so every small pixel becomes a sharp square.",
        ],
    },
    "cartoon_night": {
        "pitch": "The same photo, but as the night scene of an animated film.",
        "steps": [
            "Flat k-means colours, like Cartoon Me Pro.",
            "Find the sky: blue or white, connected to the top edge and smooth (low Sobel gradient).",
            "Night palette: only the ~10 k-means colours are darkened and shifted to blue.",
            "Paint stars and a moon in the sky; the distance transform finds the widest spot for the moon.",
        ],
    },
    "spider_verse": {
        "pitch": "A comic-book page: halftone dots, hatching, ink and misaligned print colours.",
        "steps": [
            "Flat, extra-vivid k-means colours.",
            "Halftone: a 45-degree dot grid; dots grow where the photo is darker.",
            "Hatching in the deepest shadows and thick XDoG ink lines.",
            "Shift the red channel right and the blue channel left, like a misprinted comic.",
        ],
    },
    "ghibli": {
        "pitch": "A soft, hand-painted scene with airy light and a deep blue sky.",
        "steps": [
            "Mean shift: similar neighbouring colours merge into painted patches.",
            "LAB tone lift: shadows get lighter and the light a little warmer.",
            "Blue hues get extra saturation for the sky.",
            "Thin brown lines and a light paper texture.",
        ],
    },
    "painting_palette": {
        "pitch": "Borrow the colour mood of a famous painting (also used by the Find the Painting game).",
        "steps": [
            "Convert the photo and the painting to LAB (lightness + two colour axes).",
            "For each channel: subtract the photo's mean, divide by its spread.",
            "Multiply by the painting's spread and add the painting's mean (Reinhard transfer).",
        ],
    },
    "time_machine": {
        "pitch": "Send the photo to another decade; every era reuses one of our filters.",
        "steps": [
            "1890s: grayscale -> gradient map from Prussian blue to paper.",
            "1920s: sepia colour matrix + film grain + vignette.",
            "1989: Pixel Art steps + 4 greens with Bayer dithering.",
            "2020s: Cartoon Me Pro with 8 colours.",
        ],
    },
    "neon_glow": {
        "pitch": "Edges light up like neon signs on a dark background.",
        "steps": [
            "Sobel finds how fast brightness changes: strong change = edge.",
            "Colour the edges with boosted HSV colours.",
            "Dilate and blur the edges into a glow, then add it to the darkened photo.",
        ],
    },
    "pop_art": {
        "pitch": "Warhol-style portraits: a few bold colours, repeated in a 2 x 2 grid.",
        "steps": [
            "Grayscale + contrast stretch (darkest -> 0, brightest -> 255).",
            "Split brightness into a few tone levels and map each to a bold palette colour.",
            "Darken Canny edges and tile four differently coloured copies.",
        ],
    },
}
