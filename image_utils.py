"""Функции обработки изображений и построения RGB-гистограмм."""

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, UnidentifiedImageError


class UploadedImage(Protocol):
    stream: object


MAX_IMAGE_PIXELS = 16_000_000
QUADRANT_LABELS = {
    1: "Верхняя правая",
    2: "Нижняя правая",
    3: "Нижняя левая",
    4: "Верхняя левая",
}


def load_uploaded_image(upload: UploadedImage) -> Image.Image:
    """Проверяет загруженный файл и возвращает копию изображения в RGB."""
    try:
        upload.stream.seek(0)
        with Image.open(upload.stream) as probe:
            if probe.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
                raise ValueError("Поддерживаются форматы PNG, JPG, WEBP и BMP.")
            if probe.width * probe.height > MAX_IMAGE_PIXELS:
                raise ValueError("Изображение слишком большое: максимум 16 миллионов пикселей.")
            probe.verify()

        upload.stream.seek(0)
        with Image.open(upload.stream) as source:
            return ImageOps.exif_transpose(source).convert("RGB").copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Не удалось прочитать файл. Убедитесь, что это корректное изображение.") from error


def blend_images(
    image1: Image.Image,
    image2: Image.Image,
    alpha: float,
    zones: Iterable[int] | None = None,
) -> Image.Image:
    """Смешивает выбранные четверти, оставляя остальные из первого изображения.

    Нумерация зон идёт по часовой стрелке: 1 — верхняя правая,
    2 — нижняя правая, 3 — нижняя левая, 4 — верхняя левая.
    Если zones равен None, смешивается всё изображение (обратная совместимость).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Уровень смешения должен находиться в диапазоне от 0 до 1.")
    if image1.size != image2.size:
        raise ValueError("Перед смешиванием размеры изображений должны совпадать.")

    selected_zones = set(QUADRANT_LABELS if zones is None else zones)
    if not selected_zones.issubset(QUADRANT_LABELS):
        raise ValueError("Номер зоны должен быть от 1 до 4.")

    first = image1.convert("RGB")
    second = image2.convert("RGB")
    result = first.copy()
    middle_x, middle_y = first.width // 2, first.height // 2
    boxes = {
        1: (middle_x, 0, first.width, middle_y),
        2: (middle_x, middle_y, first.width, first.height),
        3: (0, middle_y, middle_x, first.height),
        4: (0, 0, middle_x, middle_y),
    }

    for zone in selected_zones:
        box = boxes[zone]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        blended_part = Image.blend(first.crop(box), second.crop(box), alpha)
        result.paste(blended_part, box[:2])

    return result


def save_rgb_histogram(image: Image.Image, output_path: Path, title: str) -> None:
    """Сохраняет график количества пикселей для каждого значения каналов RGB."""
    histogram = image.convert("RGB").histogram()
    red, green, blue = histogram[:256], histogram[256:512], histogram[512:768]
    levels = range(256)

    figure, axis = plt.subplots(figsize=(8.2, 4.1), dpi=130)
    axis.plot(levels, red, color="#e45756", linewidth=1.5, label="Красный (R)")
    axis.plot(levels, green, color="#54a24b", linewidth=1.5, label="Зелёный (G)")
    axis.plot(levels, blue, color="#4c78a8", linewidth=1.5, label="Синий (B)")
    axis.set(title=title, xlabel="Интенсивность цвета (0–255)", ylabel="Количество пикселей")
    axis.set_xlim(0, 255)
    axis.grid(alpha=0.22)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
