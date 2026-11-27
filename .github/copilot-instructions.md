# Cartoon Me! — Copilot instructions

## Project context

- Check sections 13–14 of [`PROJECT_SPEC.md`](../PROJECT_SPEC.md) for course requirements and deliverables. The earlier sections record the initial plan.
- Read [`README.md`](../README.md) for setup and team conventions before making changes.
- Treat features explicitly described as future, undecided, or unfinished as out of scope unless asked. Distinguish planned requirements from implemented behavior.
- Keep the application local-first and compatible with macOS and Windows. Do not add a database, accounts, backend service, or external API.
- Use classical Digital Image Processing (DIP) algorithms. Do not add generative models, pretrained image-generation models, or external image-editing APIs.

## Architecture and image-processing conventions

- Follow the modular structure in the README; keep image algorithms separate from Streamlit UI, file loading, and export code.
- A standard filter belongs in its own module under `filters/` and must not require changes to `app.py`.
- Use the shared image contract: NumPy arrays in RGB order, `uint8`, shape `(height, width, 3)`, values in `[0, 255]`.
- Implement filters with `apply(image, **params)`. Do not mutate the input; return a new image conforming to the shared contract. Convert to/from OpenCV's BGR format only inside the relevant filter.
- Follow the existing filter metadata schema for IDs, display details, DIP techniques, parameter definitions, and implementation status. Mark unfinished filters as unavailable/coming soon; never present placeholders as working algorithms.
- Keep filter discovery resilient: report an individual module's loading error clearly without making the whole application unusable.
- Apply filters to the original by default. With Stack Filters enabled, apply to the current processed image. Parameter and checkbox changes take effect on the next application.
- Preserve image aspect ratio, support unseen input dimensions, and avoid hardcoded sample outputs. Keep private user photographs and generated test images out of source control.
- Keep the UI text in English. Avoid introducing network-loaded fonts or assets.

## Change and validation workflow

- Make focused changes that follow the existing code and README. Do not redesign architecture or alter another teammate's filter unnecessarily.
- Add or update focused tests for behavior changes. Prefer small synthetic NumPy images; cover RGB/`uint8` output, input immutability, parameter boundaries, and relevant error paths.
- Inspect the available dependency manifest and test configuration before choosing commands. When the test setup exists, run the focused tests (normally `python -m pytest <test-file>`); do not report unrun checks as passing.
- For application changes, also verify imports/syntax and, when dependencies are available, that `python -m streamlit run app.py` starts successfully.
- Update the README when a change affects setup, filter conventions, usage, or project status. Do not initialize a Git repository, create a remote, commit, or push unless explicitly requested.
