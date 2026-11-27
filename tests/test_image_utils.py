from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from utils.image_utils import export_image, load_image, validate_rgb


def test_grayscale_png_becomes_rgb_uint8():
    buffer = BytesIO()
    Image.fromarray(np.array([[25, 250]], dtype=np.uint8)).save(buffer, format="PNG")
    image = load_image(buffer.getvalue())
    validate_rgb(image)
    np.testing.assert_array_equal(image, [[[25, 25, 25], [250, 250, 250]]])


def test_png_alpha_composites_on_white():
    buffer = BytesIO()
    Image.new("RGBA", (1, 1), (255, 0, 0, 128)).save(buffer, format="PNG")
    np.testing.assert_array_equal(load_image(buffer.getvalue()), [[[255, 127, 127]]])


def test_jpeg_exif_orientation():
    buffer = BytesIO()
    image = Image.new("RGB", (4, 2), (100, 150, 200))
    exif = image.getexif()
    exif[274] = 6
    image.save(buffer, format="JPEG", exif=exif)
    assert load_image(buffer.getvalue()).shape == (4, 2, 3)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_export_uses_rgb_pixels_and_real_file_format(fmt):
    image = np.full((5, 9, 3), (32, 90, 180), dtype=np.uint8)
    data = export_image(image, fmt)
    with Image.open(BytesIO(data)) as encoded:
        assert encoded.format == fmt
        assert encoded.mode == "RGB"
        assert encoded.size == (9, 5)
    np.testing.assert_allclose(load_image(data), image, atol=3 if fmt == "JPEG" else 0)


def test_invalid_images_and_output_formats():
    with pytest.raises(ValueError, match="Could not read"):
        load_image(b"invalid")
    with pytest.raises(ValueError, match="RGB uint8"):
        export_image(np.zeros((5, 4, 3)), "PNG")
    with pytest.raises(ValueError, match="Export format"):
        export_image(np.zeros((5, 4, 3), dtype=np.uint8), "GIF")
