# Cartoon Me!

CS4007 Digital Image Processing – Fall 2026

## Project Overview

Cartoon Me! is a local, offline interactive photo studio for exploring how classical digital image processing transforms photographs. Users can upload any photograph, apply single or stacked artistic filters with adjustable parameters, inspect quantitative DIP metrics, and play **Find the Painting**.

## Features

- Upload JPG, JPEG, or PNG photos and compare the original and processed images side by side.
- Apply 10 classical DIP filters, grouped into three categories:
  - **Course Essentials** (the course's required effects): Cartoon Me Pro, Pencil Sketch, Pixel Art.
  - **Cartoon Worlds**: Cartoon Night, Spider-Verse Comic, Studio Ghibli.
  - **Creative Effects**: Painting Palette, Time Machine, Neon Glow, Pop Art.
- Start without a photo: pick one from the sample gallery, or press **Try it on a sample photo** to load the bundled photo on which the selected effect looks its best. See [docs/FILTER_TECHNIQUES.md](docs/FILTER_TECHNIQUES.md) for a step-by-step explanation of every technique.
- Stack multiple filters in sequence, review the applied steps, undo, reset the image, or restore default parameters. A short reveal animation and a notification with the processing time mark every new result.
- **Photo library:** every bundled photo is one click away, on the start screen and in the studio.
- **Presentation mode:** the 🖥️ button above the studio hides every control and shows only a large before/after view with the explanation, for the projector.
- **Presenter notes:** under the result, a 🗣️ *How it works* card explains the applied effects in a few plain steps (texts in `presenter_notes.py`).
- Play the audience game **Find the Painting** with bundled public-domain sample images or your own photo.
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
│   ├── _cartoon_tools.py
│   ├── _color_transfer.py
│   ├── _kmeans.py
│   ├── _quantization.py
│   ├── _template.py
│   ├── cartoon.py
│   ├── cartoon_night.py
│   ├── ghibli.py
│   ├── neon_glow.py
│   ├── painting_palette.py
│   ├── pixel_art.py
│   ├── pop_art.py
│   ├── sketch.py
│   ├── spider_verse.py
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
├── mini_games.py
├── mini_games_ui.py
├── presenter_notes.py
├── README.md
└── requirements.txt
```

- `app.py`, `assets/`, and `.streamlit/` contain the interface, styles, and local server settings.
- `filters/` contains one module per classical DIP filter. Underscore-prefixed files provide shared quantization and a starting template.
- `utils/` handles dynamic filter discovery, image I/O, and bounded editing history.
- `analysis.py` computes grayscale histograms, unique color count, edge density, and RGB channel means.
- `presenter_notes.py` holds the short plain-language explanation of every effect shown in the studio.
- `mini_games.py` holds the rules and scoring of Find the Painting; `mini_games_ui.py` draws its tab.
- `assets/samples/` contains redistributable sample paintings and photos; `utils/samples.py` loads them.
- `tests/` contains automated unit and Streamlit `AppTest` integration tests.

## Image Processing Filters

| Filter | Classical DIP Algorithm | Adjustable Parameters |
| --- | --- | --- |
| Cartoon Me Pro | Repeated bilateral smoothing removes texture, k-means clustering repaints the photo with K of its own colours, and XDoG (eXtended Difference of Gaussians) draws ink outlines that are multiplied onto the flat colours. | Smoothing Passes, Number of Colours, Line Thickness, Line Strength |
| Cartoon Night | Turns a daytime photo into an animated-film night: flat k-means regions recoloured with a dark blue night palette, the sky (smooth blue or white areas connected to the top edge, found with connected components and a Sobel texture test) replaced by a navy gradient with outlined stars and a moon placed by the distance transform, warm compact light patches glowing with a Gaussian halo, and XDoG ink lines. | Night Darkness, Number of Stars, Show Moon |
| Spider-Verse Comic | Vivid flat k-means regions, a 45° halftone dot screen sized by local darkness, hatching in deep shadows, thick XDoG ink (erosion), and red/blue print misregistration. | Number of Colours, Halftone Dot Size, Print Offset |
| Studio Ghibli | Two passes of mean-shift filtering, LAB shadow lift and warm light, extra saturation for blue sky hues, thin brown XDoG lines, and a subtle paper texture. | Paint Softness, Line Strength |
| Pencil Sketch Effect | Grayscale conversion, intensity inversion, Gaussian blur, color-dodge intensity transform, and weighted blending. | Blur Strength, Sketch Intensity |
| Pixel Art Effect | Area interpolation downsampling, uniform RGB color quantization, and nearest-neighbor upsampling. | Pixel Size, Color Levels per Channel |
| Pop Art Effect | Contrast stretching, discrete luminance quantization, bold RGB palette mapping, Canny contours, and optional 2×2 Warhol tiling. | Tone Levels, Layout, Outline Strength |
| Neon Glow Effect | Sobel gradient magnitude edge detection, morphological dilation, Gaussian halo blur, HSV boost, and additive blending. | Glow Spread, Edge Brightness, Background Visibility |
| Painting Palette | Reinhard colour transfer: convert to LAB, then match each channel's mean and standard deviation to a bundled painting. | Painting, Colour Strength |
| Time Machine | Four eras, each reusing one of our filters: gradient map to Prussian blue (1890s Cyanotype), sepia colour matrix + film grain + vignette (1920s), Pixel Art steps + Bayer dithering + 4-colour palette (1989 Handheld), Cartoon Me Pro with 8 colours (2020s Anime). | Era, Era Strength |

## Stack Filters

With **Stack Filters** off (default), **Apply Filter** starts from the original image. With it on, **Apply Filter** chains the effect onto the current processed image.

## Find the Painting (Audience Game)

Open it from the **🎮 Find the Painting** switch at the top of the page or the *Play now* card in the studio.

The tab keeps a scoreboard (score, correct answers, streak). Challenge images are computed live from the bundled samples or from the uploaded photo.

- **Find the Painting:** a photo is recoloured with one painting's palette; pick the painting among four. The answer reveals the LAB statistics before and after.

Sample image sources and licences are listed in [assets/samples/CREDITS.md](assets/samples/CREDITS.md).

## Technical Analysis

The Technical Analysis panel compares original and processed images using:
- Normalized **Grayscale Intensity Histogram** (0–255, % of pixels), mean intensity shift, and L1/2 histogram distance.
- **Unique Color Count** (verifies color quantization reduction).
- **Edge Density (%)** via Canny edge detection.
- **RGB Channel Means** (captures color-tone transformations such as Time Machine and Pop Art).
- Image dimensions and per-step / total filter execution time (ms).

## How to Add a New Filter

1. Copy [filters/_template.py](filters/_template.py) to a new module in `filters/` (e.g., `filters/negative.py`).
2. Define `METADATA` (`id`, `name`, `description`, `techniques`, `parameters`, `category`, `status: "ready"`) and `apply(image, ...)`. `category` is one of `Course Essentials`, `Cartoon Worlds` or `Creative Effects` (filters without one appear under Creative Effects). Optionally add the filter's best sample photo to `RECOMMENDED_PHOTO` in `utils/samples.py`.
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
