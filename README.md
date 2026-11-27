# Cartoon Me!

CS4007 Digital Image Processing – Fall 2026

## Project Overview

Cartoon Me! is a local, offline interactive photo studio for exploring how classical digital image processing transforms photographs. Users can upload any photograph, apply single or stacked artistic filters with adjustable parameters, inspect quantitative DIP metrics, and play **Parameter Sniper** to reverse-engineer hidden filter settings.

## Features

- Upload JPG, JPEG, or PNG photos and compare the original and processed images side by side.
- Apply 12 classical DIP filters with adjustable parameters: **Cartoon**, **Pencil Sketch**, **Pixel Art**, **Sepia**, **Pop Art**, **Oil Painting (Kuwahara)**, **Neon Glow**, **Miniature (Tilt-Shift)**, **Glitch**, **Painting Palette**, **Time Machine**, and **Paint by Numbers**.
- Stack multiple filters in sequence or apply one-click **Quick Presets** for timed live-competition workflows. Review applied steps, undo, reset the image, or restore default parameters.
- Play **Parameter Sniper** (Easy or Hard mode) to match a hidden target image and receive a real-time DIP similarity score (SSIM + Histogram Similarity).
- Play three audience mini-games — **Find the Painting**, **Which Year?**, and **How Many Colours?** — with bundled public-domain sample images.
- Download the processed image as PNG or JPEG and inspect its technical analysis. Photos larger than 1600 px are downscaled on upload so filters stay fast.

## Technologies

Python 3.12+ is the reference environment. Streamlit provides the interface and charts, OpenCV and NumPy perform all classical image processing, Pillow decodes and exports images, and pytest runs the automated test suite. All processing runs locally and works offline after installation — no generative AI models or external image APIs are used.

## Installation

Clone the GitHub repository or download and extract it, then open a terminal in the folder containing `app.py`.

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`. To run the test suite, replace `-m streamlit run app.py` with `-m pytest` in the last command for your platform.

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── samples/          # paintings/, photos/, CREDITS.md
│   └── styles.css
├── filters/
│   ├── __init__.py
│   ├── _color_transfer.py
│   ├── _kmeans.py
│   ├── _quantization.py
│   ├── _template.py
│   ├── cartoon.py
│   ├── glitch.py
│   ├── miniature.py
│   ├── neon_glow.py
│   ├── oil_painting.py
│   ├── paint_by_numbers.py
│   ├── painting_palette.py
│   ├── pixel_art.py
│   ├── pop_art.py
│   ├── sepia.py
│   ├── sketch.py
│   └── time_machine.py
├── test_images/
│   └── .gitkeep
├── tests/
│   ├── test_analysis.py
│   ├── test_filters.py
│   ├── test_image_utils.py
│   ├── test_mini_games.py
│   └── test_new_filters_and_game.py
├── utils/
│   ├── __init__.py
│   ├── editing.py
│   ├── filter_loader.py
│   ├── image_utils.py
│   └── samples.py
├── analysis.py
├── app.py
├── game.py
├── mini_games.py
├── mini_games_ui.py
├── README.md
└── requirements.txt
```

- `app.py`, `assets/`, and `.streamlit/` contain the interface, styles, and local server settings.
- `filters/` contains one module per classical DIP filter. Underscore-prefixed files provide shared quantization and a starting template.
- `utils/` handles dynamic filter discovery, image I/O, and bounded editing history.
- `analysis.py` computes grayscale histograms, unique color count, edge density, RGB channel means, and SSIM/histogram similarity.
- `game.py` implements the **Parameter Sniper** game logic and curated **Quick Presets**.
- `mini_games.py` holds the rules and scoring of the three mini-games; `mini_games_ui.py` draws their tabs.
- `assets/samples/` contains redistributable sample paintings and photos; `utils/samples.py` loads them.
- `tests/` contains automated unit and Streamlit `AppTest` integration tests.

## Image Processing Filters

| Filter | Classical DIP Algorithm | Adjustable Parameters |
| --- | --- | --- |
| Cartoon Effect | Bilateral smoothing preserves edges, uniform RGB quantization flattens colors, and Canny edge detection overlays dark outlines, thickened by morphological dilation. | Smoothing Strength, Edge Threshold, Color Levels per Channel, Line Thickness |
| Pencil Sketch Effect | Grayscale conversion, intensity inversion, Gaussian blur, color-dodge intensity transform, and weighted blending. | Blur Strength, Sketch Intensity |
| Pixel Art Effect | Area interpolation downsampling, uniform RGB color quantization, and nearest-neighbor upsampling. | Pixel Size, Color Levels per Channel |
| Sepia Filter | Explicit 3×3 RGB color matrix transform, linear blending with original, brightness scaling, and clipping. | Sepia Intensity, Brightness |
| Pop Art Effect | Contrast stretching, discrete luminance quantization, bold RGB palette mapping, Canny contours, and optional 2×2 Warhol tiling. | Tone Levels, Layout, Outline Strength |
| Oil Painting Effect | Vectorized 4-quadrant Kuwahara filter (`cv2.boxFilter` local mean & variance minimization) with HSV saturation boost. | Brush Radius, Color Richness |
| Neon Glow Effect | Sobel gradient magnitude edge detection, morphological dilation, Gaussian halo blur, HSV boost, and additive blending. | Glow Spread, Edge Brightness, Background Visibility |
| Miniature (Tilt-Shift) Effect | HSV toy-color saturation boost, two-pass Gaussian blur, smoothstep vertical focus-band mask, and alpha blending. | Focus Band Position, Blur Strength, Toy Color Boost |
| Glitch Effect | Horizontal RGB chromatic channel shift, deterministic seeded scanline slice displacement, and CRT scanline modulation. | RGB Channel Shift, Slice Distortion, Scanline Darkness |
| Painting Palette | Reinhard colour transfer: convert to LAB, then match each channel's mean and standard deviation to a bundled painting. | Painting, Colour Strength |
| Time Machine | Four era recipes: sepia tint + film grain + vignette (1920s), desaturation + tone curve + warm cast (1970s), downsampling + Bayer dithering + 4-colour palette (1989), bilateral smoothing + saturation boost + adaptive-threshold lines (2020s). | Era, Era Strength |
| Paint by Numbers | Bilateral smoothing, k-means colour clustering, median filtering of the label map, boundary detection, connected components, and distance-transform number placement. | Number of Paints, Region Cleanup, Mode, Show Paint Legend |

## Stack Filters & Quick Presets

With **Stack Filters** off (default), **Apply Filter** starts from the original image. With it on, **Apply Filter** chains the effect onto the current processed image. **Quick Presets (Live Battle)** provides four one-click multi-filter combinations (*Comic Noir*, *Cyber Arcade*, *Toy Warhol*, *Oil Glitch*) for rapid exploration during timed live challenges.

## Parameter Sniper (Interactive Game)

In the **Parameter Sniper Game** tab, the app downscales the uploaded photo (max 600 px) for instant responsiveness and generates a secret target using a random ready filter and random parameters.
- **Easy mode:** The filter name is revealed; players tune the sliders to reproduce the target.
- **Hard mode:** Both the filter and parameters are hidden.
- Submitting computes a real 0–100 DIP similarity score combining **SSIM (70%)** and **Grayscale Histogram Similarity (30%)**, then reveals the secret target settings.

## Mini-Games

Each tab has its own scoreboard (score, correct answers, streak). Challenge images are computed live from the bundled samples or from the uploaded photo.

- **Find the Painting:** a photo is recoloured with one painting's palette; pick the painting among four. The answer reveals the LAB statistics before and after.
- **Which Year?:** the Time Machine restyles a photo; guess the era. The answer reveals the processing recipe.
- **How Many Colours?:** a sample photo is shown with only 2 k-means colours; reveal 3, 4, 6 … 16 colours and name it as early as possible (100 points at 2 colours, 10 at 16).

Sample image sources and licences are listed in [assets/samples/CREDITS.md](assets/samples/CREDITS.md).

## Technical Analysis

The Technical Analysis panel compares original and processed images using:
- Normalized **Grayscale Intensity Histogram** (0–255, % of pixels), mean intensity shift, and L1/2 histogram distance.
- **Unique Color Count** (verifies color quantization reduction).
- **Edge Density (%)** via Canny edge detection.
- **RGB Channel Means** (captures color-tone transformations such as Sepia, Pop Art, and Miniature).
- Image dimensions and per-step / total filter execution time (ms).

## How to Add a New Filter

1. Copy [filters/_template.py](filters/_template.py) to a new module in `filters/` (e.g., `filters/negative.py`).
2. Define `METADATA` (`id`, `name`, `description`, `techniques`, `parameters`, `status: "ready"`) and `apply(image, ...)`.
3. Accept a nonempty RGB `uint8` NumPy array `(height, width, 3)`, leave the input untouched, and return a new RGB `uint8` array of the same shape. Keep Streamlit and file I/O out of filter modules.
4. Restart Streamlit — `utils/filter_loader.py` discovers the module and generates its UI controls automatically without editing `app.py`.

## Team Contributions

| Team member | Contributions |
| --- | --- |
| | |
| | |
| | |
| | |
| | |
