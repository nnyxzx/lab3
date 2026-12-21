"""Интеграционные тесты Flask-приложения."""

from io import BytesIO

import pytest
from PIL import Image

from app import create_app


@pytest.fixture

def app(tmp_path):
    return create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "pytest-secret-key",
            "RESULTS_DIR": tmp_path,
        }
    )


@pytest.fixture

def client(app):
    return app.test_client()


def make_png(color: tuple[int, int, int], size: tuple[int, int] = (12, 8)) -> BytesIO:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def correct_captcha_answer(client) -> str:
    """Получает правильный ответ из тестовой сессии после открытия формы."""
    client.get("/")
    with client.session_transaction() as session:
        return session["captcha_answer"]


def test_home_page_returns_html_and_shows_captcha(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"<!DOCTYPE html" in response.data or b"<html" in response.data
    assert b"captcha_answer" in response.data


def test_health_endpoint_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json == {"status": "ok"}


def test_form_contains_four_zone_checkboxes(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.data.count(b'type="checkbox" name="zones"') == 4
    for value in (b'value="1"', b'value="2"', b'value="3"', b'value="4"'):
        assert value in response.data


def test_valid_upload_creates_blended_image_and_histograms(client, app):
    answer = correct_captcha_answer(client)

    response = client.post(
        "/",
        data={
            "blend": "0.5",
            "captcha_answer": answer,
            "zones": ["1", "2"],
            "image1": (make_png((255, 0, 0)), "first.png"),
            "image2": (make_png((0, 0, 255), size=(6, 6)), "second.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert "Результат обработки".encode("utf-8") in response.data
    assert "Верхняя правая, Нижняя правая".encode("utf-8") in response.data

    result_path = next(app.config["RESULTS_DIR"].glob("*/mixed.png"))
    with Image.open(result_path) as result:
        assert result.size == (12, 8)
        assert result.getpixel((10, 1)) == (127, 0, 127)
        assert result.getpixel((10, 6)) == (127, 0, 127)
        assert result.getpixel((1, 1)) == (255, 0, 0)
        assert result.getpixel((1, 6)) == (255, 0, 0)

    assert len(list(app.config["RESULTS_DIR"].glob("*/*.png"))) == 4
    assert len(list(app.config["RESULTS_DIR"].glob("*/*.jpg"))) == 2


def test_wrong_captcha_is_rejected(client, app):
    correct_captcha_answer(client)

    response = client.post(
        "/",
        data={"captcha_answer": "wrong", "blend": "0.5", "zones": ["1"]},
    )

    assert response.status_code == 400
    assert "Неверный ответ CAPTCHA".encode("utf-8") in response.data
    assert list(app.config["RESULTS_DIR"].iterdir()) == []


def test_invalid_blend_value_is_rejected(client, app):
    answer = correct_captcha_answer(client)

    response = client.post(
        "/",
        data={"blend": "1.5", "captcha_answer": answer},
    )

    assert response.status_code == 400
    assert "от 0 до 1".encode("utf-8") in response.data
    assert list(app.config["RESULTS_DIR"].iterdir()) == []


def test_missing_images_are_rejected(client, app):
    answer = correct_captcha_answer(client)

    response = client.post(
        "/",
        data={"blend": "0.5", "captcha_answer": answer},
    )

    assert response.status_code == 400
    assert "Выберите оба изображения".encode("utf-8") in response.data
    assert list(app.config["RESULTS_DIR"].iterdir()) == []


def test_unknown_zone_is_rejected(client, app):
    answer = correct_captcha_answer(client)

    response = client.post(
        "/",
        data={
            "blend": "0.5",
            "captcha_answer": answer,
            "zones": ["9"],
            "image1": (make_png((255, 0, 0)), "first.png"),
            "image2": (make_png((0, 0, 255)), "second.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "неизвестную зону".encode("utf-8") in response.data
    assert list(app.config["RESULTS_DIR"].iterdir()) == []


def test_generated_result_can_be_downloaded(client, app):
    answer = correct_captcha_answer(client)
    response = client.post(
        "/",
        data={
            "blend": "0.25",
            "captcha_answer": answer,
            "zones": ["1", "2", "3", "4"],
            "image1": (make_png((0, 0, 0)), "first.png"),
            "image2": (make_png((200, 100, 50)), "second.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    result_file = next(app.config["RESULTS_DIR"].glob("*/mixed.png"))
    job_id = result_file.parent.name

    download = client.get(f"/download/{job_id}")

    assert download.status_code == 200
    assert download.mimetype == "image/png"
    assert download.data.startswith(b"\x89PNG\r\n\x1a\n")
