# Cartoon Me!

CS4007 Digital Image Processing – Fall 2026

## Project Overview

Cartoon Me! is a local photo editor for exploring how classical digital image processing changes photographs. It lets users compare an original with a filtered result and inspect changes in grayscale intensity.

## Features

- Upload JPG, JPEG, or PNG photos and compare the original and processed images side by side.
- Apply Cartoon, Pencil Sketch, Pixel Art, or Sepia with adjustable settings.
- Apply effects individually or in sequence. Review the applied steps, undo an edit, reset the image, or restore the selected filter's default settings.
- Download the processed image as PNG or JPEG and inspect its technical analysis.

## Technologies

Python 3.12 is the reference environment. Streamlit provides the interface and charts, OpenCV and NumPy perform image processing, Pillow decodes and exports images, and pytest runs the tests. Processing runs locally and works offline after installation.

## Installation

Clone the GitHub repository or download and extract it, then open a terminal in the folder containing `app.py`. Install Python 3.12 before running the commands for your platform.

### macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`. To run the test suite, replace `-m streamlit run app.py` with `-m pytest` in the last command for your platform.

## Project Structure

```text
.
├── .github/
│   └── copilot-instructions.md
├── .streamlit/
│   └── config.toml
├── assets/
│   └── styles.css
├── filters/
│   ├── __init__.py
│   ├── _quantization.py
│   ├── _template.py
│   ├── cartoon.py
│   ├── pixel_art.py
│   ├── sepia.py
│   └── sketch.py
├── test_images/
│   └── .gitkeep
├── tests/
│   ├── test_analysis.py
│   ├── test_filters.py
│   └── test_image_utils.py
├── utils/
│   ├── __init__.py
│   ├── editing.py
│   ├── filter_loader.py
│   └── image_utils.py
├── .gitignore
├── analysis.py
├── app.py
├── PROJECT_SPEC.md
├── README.md
└── requirements.txt
```

- `app.py`, `assets/`, and `.streamlit/` contain the interface, styles, and local server settings.
- `filters/` contains one module per filter. Underscore-prefixed files provide shared quantization and a starting template.
- `utils/` handles filter discovery, image I/O, and editing history. `analysis.py` computes histogram metrics.
- `tests/` contains automated tests. `test_images/` is a local scratch directory whose photos are ignored by Git.
- `requirements.txt` lists application and test dependencies. `PROJECT_SPEC.md` preserves the original brief and course deliverables.

## Image Processing Filters

| Filter | Purpose and algorithm | Adjustable parameters |
| --- | --- | --- |
| Cartoon Effect | Creates flat colors and dark outlines. Bilateral smoothing preserves boundaries, uniform RGB quantization reduces the palette, and Canny edge detection identifies pixels to draw in black. | Smoothing Strength, Edge Threshold, Color Levels per Channel |
| Pencil Sketch Effect | Simulates pencil strokes on light paper. Converts the image to grayscale, inverts it, smooths the inverse with a Gaussian kernel, then uses a color dodge intensity transform and blends the result with the grayscale input. | Blur Strength, Sketch Intensity |
| Pixel Art Effect | Creates visible blocks with fewer colors. Area interpolation downsamples the image, RGB quantization reduces its palette, and nearest-neighbor resizing restores the original dimensions. | Pixel Size, Color Levels per Channel |
| Sepia Filter | Adds warm tones. A weighted RGB matrix mixes the channels, then linear blending and intensity scaling control the strength and brightness. | Sepia Intensity, Brightness |

## Stack Filters

With **Stack Filters** off (the default), **Apply Filter** starts from the original and the result shows only that filter. With it on, **Apply Filter** adds the effect to the current result. Toggling the checkbox affects the next application. **Applied Filters** shows the chain that produced the displayed image, and **Undo** restores the previous image and its chain.

## Technical Analysis

The original and processed grayscale histograms share a scale of 0–255. Each bin shows a percentage of image pixels, so the distributions can be compared across image sizes. The change in mean intensity indicates whether the result is lighter or darker on average. Histogram distance measures redistribution across intensity bins. The panel also shows dimensions, applied settings, and filter execution time per step and in total for the current result.

## How to Add a New Filter

1. Work on your own branch. Copy [filters/_template.py](filters/_template.py) to a public module such as `filters/negative.py`. Keep the filename and filter ID unique so teammates can work in separate files.
2. Define `METADATA` and `apply(image, ...)`. Filter functions accept a nonempty RGB NumPy array of shape `(height, width, 3)` and dtype `uint8`. Return a new array in the same format and leave the input untouched. Keep Streamlit and file I/O outside the filter.
3. Match parameter names and defaults between the metadata and function signature. Numeric controls use `int` or `float` with `min`, `max`, and `step`. A `bool` becomes a checkbox, and a `choice` uses string `options` that include the default.
4. Set the status to `ready` and restart Streamlit. The loader discovers public modules in `filters/` and builds their controls automatically. Use `coming_soon` for an unfinished filter. No edit to `app.py` is needed.
5. Add a focused test in `tests/test_negative.py`. For the example below, input pixel `[0, 128, 255]` should become `[255, 127, 0]` at full strength and stay the same at zero strength. Also check output shape, dtype, and input immutability. Run the test suite and try the filter both alone and stacked before opening a pull request.

Example `filters/negative.py`:

```python
import numpy as np

METADATA = {
    "id": "negative",
    "name": "Negative",
    "description": "Invert RGB colors and blend them with the input.",
    "techniques": ["Intensity transformation", "Linear blending"],
    "parameters": {
        "strength": {
            "label": "Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "status": "ready",
}


def apply(image, *, strength=1.0):
    inverted = 255 - image
    return np.rint((1 - strength) * image + strength * inverted).astype(np.uint8)
```

## Team Contributions

| Team member | Contributions |
| --- | --- |
| | |
| | |
| | |
| | |
| | |
