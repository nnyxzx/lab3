"""Тесты функций обработки изображений."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from image_utils import blend_images, load_uploaded_image, save_rgb_histogram


def test_blend_alpha_zero_keeps_first_image():
    first = Image.new("RGB", (4, 4), (20, 40, 60))
    second = Image.new("RGB", (4, 4), (200, 180, 160))

    result = blend_images(first, second, 0.0)

    assert result.getpixel((1, 1)) == (20, 40, 60)


def test_blend_alpha_one_uses_second_image():
    first = Image.new("RGB", (4, 4), (20, 40, 60))
    second = Image.new("RGB", (4, 4), (200, 180, 160))

    result = blend_images(first, second, 1.0)

    assert result.getpixel((1, 1)) == (200, 180, 160)


def test_blend_alpha_half_averages_rgb_channels():
    first = Image.new("RGB", (2, 2), (0, 0, 0))
    second = Image.new("RGB", (2, 2), (200, 100, 50))

    result = blend_images(first, second, 0.5)

    assert result.getpixel((0, 0)) == (100, 50, 25)


def test_only_selected_right_quadrants_are_blended():
    first = Image.new("RGB", (8, 8), (255, 0, 0))
    second = Image.new("RGB", (8, 8), (0, 0, 255))

    result = blend_images(first, second, 0.5, {1, 2})

    assert result.getpixel((6, 1)) == (127, 0, 127)  # Верхняя правая зона.
    assert result.getpixel((6, 6)) == (127, 0, 127)  # Нижняя правая зона.
    assert result.getpixel((1, 1)) == (255, 0, 0)    # Верхняя левая без изменений.
    assert result.getpixel((1, 6)) == (255, 0, 0)    # Нижняя левая без изменений.


def test_no_selected_zones_returns_first_image():
    first = Image.new("RGB", (4, 4), (12, 34, 56))
    second = Image.new("RGB", (4, 4), (200, 210, 220))

    result = blend_images(first, second, 0.75, set())

    assert result.tobytes() == first.tobytes()


def test_all_four_zones_match_full_image_blend():
    first = Image.new("RGB", (8, 8), (255, 0, 0))
    second = Image.new("RGB", (8, 8), (0, 0, 255))

    with_zones = blend_images(first, second, 0.5, {1, 2, 3, 4})
    full_image = blend_images(first, second, 0.5)

    assert with_zones.tobytes() == full_image.tobytes()


@pytest.mark.parametrize("alpha", [-0.01, 1.01, float("nan")])
def test_blend_rejects_alpha_outside_range(alpha):
    image = Image.new("RGB", (2, 2))

    with pytest.raises(ValueError, match="диапазоне от 0 до 1"):
        blend_images(image, image, alpha)


def test_blend_rejects_different_image_sizes():
    first = Image.new("RGB", (2, 2))
    second = Image.new("RGB", (3, 2))

    with pytest.raises(ValueError, match="размеры изображений должны совпадать"):
        blend_images(first, second, 0.5)


def test_blend_rejects_unknown_zone():
    image = Image.new("RGB", (4, 4))

    with pytest.raises(ValueError, match="от 1 до 4"):
        blend_images(image, image, 0.5, {5})


def test_load_uploaded_image_converts_to_rgb():
    buffer = BytesIO()
    Image.new("RGBA", (3, 2), (10, 20, 30, 128)).save(buffer, format="PNG")
    buffer.seek(0)

    loaded = load_uploaded_image(SimpleNamespace(stream=buffer))

    assert loaded.mode == "RGB"
    assert loaded.size == (3, 2)


def test_load_uploaded_image_rejects_non_image():
    upload = SimpleNamespace(stream=BytesIO(b"this is not an image"))

    with pytest.raises(ValueError, match="Не удалось прочитать файл"):
        load_uploaded_image(upload)


def test_rgb_histogram_is_saved_as_png(tmp_path):
    image = Image.new("RGB", (4, 4), (255, 0, 0))
    output = tmp_path / "histogram.png"

    save_rgb_histogram(image, output, "Тестовая гистограмма")

    assert output.exists()
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
