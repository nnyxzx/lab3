"""Flask-приложение для смешивания двух изображений и построения RGB-гистограмм."""

from __future__ import annotations

import os
import random
import uuid
from pathlib import Path

from flask import Flask, flash, render_template, request, send_from_directory, session, url_for
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

from image_utils import QUADRANT_LABELS, blend_images, load_uploaded_image, save_rgb_histogram

BASE_DIR = Path(__file__).resolve().parent


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.getenv("SECRET_KEY", "local-development-key-change-me"),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        RESULTS_DIR=BASE_DIR / "instance" / "generated",
    )
    if test_config:
        app.config.update(test_config)

    def new_captcha() -> None:
        first = random.randint(2, 9)
        second = random.randint(1, 9)
        session["captcha_answer"] = str(first + second)
        session["captcha_question"] = f"{first} + {second} = ?"

    def show_form(
        result: dict | None = None,
        blend_value: str = "0.5",
        selected_zones: set[int] | None = None,
    ):
        if "captcha_question" not in session:
            new_captcha()
        return render_template(
            "index.html",
            result=result,
            captcha_question=session["captcha_question"],
            blend_value=blend_value,
            selected_zones=selected_zones or set(),
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}, 200

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "GET":
            new_captcha()
            return show_form()

        blend_value = request.form.get("blend", "0.5")
        zone_values = request.form.getlist("zones")
        selected_zones = {int(value) for value in zone_values if value in {"1", "2", "3", "4"}}
        answer = request.form.get("captcha_answer", "").strip()
        if answer != session.get("captcha_answer"):
            flash("Неверный ответ CAPTCHA. Попробуйте ещё раз.", "error")
            new_captcha()
            return show_form(blend_value=blend_value, selected_zones=selected_zones), 400

        try:
            if any(value not in {"1", "2", "3", "4"} for value in zone_values):
                raise ValueError("Выбрана неизвестная зона изображения.")
            alpha = float(blend_value)
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("Уровень смешения должен находиться в диапазоне от 0 до 1.")

            first_file = request.files.get("image1")
            second_file = request.files.get("image2")
            if not first_file or not first_file.filename or not second_file or not second_file.filename:
                raise ValueError("Выберите оба изображения.")

            image1 = load_uploaded_image(first_file)
            image2_original = load_uploaded_image(second_file)
            image2 = image2_original.resize(image1.size, Image.Resampling.LANCZOS)
            mixed = blend_images(image1, image2, alpha, selected_zones)

            job_id = uuid.uuid4().hex
            result_dir = Path(app.config["RESULTS_DIR"]) / job_id
            result_dir.mkdir(parents=True, exist_ok=True)

            image1.save(result_dir / "image1.jpg", format="JPEG", quality=90)
            image2.save(result_dir / "image2.jpg", format="JPEG", quality=90)
            mixed.save(result_dir / "mixed.png", format="PNG")

            save_rgb_histogram(image1, result_dir / "histogram1.png", "Распределение цветов: изображение 1")
            save_rgb_histogram(image2, result_dir / "histogram2.png", "Распределение цветов: изображение 2")
            save_rgb_histogram(mixed, result_dir / "histogram_mixed.png", "Распределение цветов: результат")

            result = {
                "job_id": job_id,
                "blend": alpha,
                "width": image1.width,
                "height": image1.height,
                "zones": sorted(selected_zones),
                "zone_names": [QUADRANT_LABELS[zone] for zone in sorted(selected_zones)],
                "image1": url_for("generated_file", filename=f"{job_id}/image1.jpg"),
                "image2": url_for("generated_file", filename=f"{job_id}/image2.jpg"),
                "mixed": url_for("generated_file", filename=f"{job_id}/mixed.png"),
                "histogram1": url_for("generated_file", filename=f"{job_id}/histogram1.png"),
                "histogram2": url_for("generated_file", filename=f"{job_id}/histogram2.png"),
                "histogram_mixed": url_for("generated_file", filename=f"{job_id}/histogram_mixed.png"),
                "download": url_for("download_result", job_id=job_id),
            }
            new_captcha()
            return show_form(result=result, blend_value=str(alpha), selected_zones=selected_zones)

        except (ValueError, OSError) as error:
            flash(str(error) or "Не удалось обработать одно из изображений.", "error")
            new_captcha()
            return show_form(blend_value=blend_value, selected_zones=selected_zones), 400

    @app.get("/generated/<path:filename>")
    def generated_file(filename: str):
        return send_from_directory(app.config["RESULTS_DIR"], filename)

    @app.get("/download/<job_id>")
    def download_result(job_id: str):
        return send_from_directory(
            app.config["RESULTS_DIR"],
            f"{job_id}/mixed.png",
            as_attachment=True,
            download_name="mixed_image.png",
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        flash("Файл слишком большой. Максимальный общий размер загрузки — 16 МБ.", "error")
        new_captcha()
        return show_form(), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
