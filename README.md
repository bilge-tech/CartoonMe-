# Cartoon Me!

Cartoon Me! is a local Streamlit photo studio for applying classical image processing filters and playing Find the Painting.

## Dependencies

- Python 3.12 or later
- [`requirements.txt`](requirements.txt) lists Streamlit, NumPy, Pillow, OpenCV and pytest. Pytest is used for the automated tests.

## Installation

Open a terminal in the project directory containing `app.py` and `requirements.txt`.

### macOS and Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the app

From the same project directory, run the command for your operating system.

**macOS and Linux**

```bash
./.venv/bin/python -m streamlit run app.py
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`. Press Ctrl+C in the terminal to stop the app.

Bundled image sources and licences are listed in [Sample Image Credits](assets/samples/CREDITS.txt).
