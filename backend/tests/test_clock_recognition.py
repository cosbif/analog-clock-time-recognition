from math import radians, sin, cos
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.clock_recognition import ClockRecognitionError, format_time, predict_time_from_image


FIXTURES_DIR = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).parents[2]
LOCAL_TEST_IMAGES_DIR = PROJECT_ROOT / "тестовые_изображения"


def point_from_angle(center: tuple[int, int], length: int, angle: float) -> tuple[int, int]:
    cx, cy = center
    rad = radians(angle)
    return int(cx + length * sin(rad)), int(cy - length * cos(rad))


def create_clock_image(path, hour: int, minute: int) -> None:
    image = np.full((500, 500, 3), 255, dtype=np.uint8)
    center = (250, 250)
    cv2.circle(image, center, 190, (20, 20, 20), 5, cv2.LINE_AA)

    for mark in range(12):
        angle = mark * 30
        outer = point_from_angle(center, 178, angle)
        inner = point_from_angle(center, 158, angle)
        cv2.line(image, inner, outer, (30, 30, 30), 4, cv2.LINE_AA)

    minute_angle = minute * 6
    hour_angle = ((hour % 12) + minute / 60) * 30
    cv2.line(image, center, point_from_angle(center, 150, minute_angle), (0, 0, 0), 5, cv2.LINE_AA)
    cv2.line(image, center, point_from_angle(center, 105, hour_angle), (0, 0, 0), 9, cv2.LINE_AA)
    cv2.circle(image, center, 9, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)


def test_format_time_returns_twelve_hour_value() -> None:
    assert format_time(312.5, 150) == "10:25"
    assert format_time(0, 0) == "12:00"
    assert format_time(312.5, 150, 90) == "10:25:15"


def test_predict_time_from_generated_clock(tmp_path) -> None:
    image_path = tmp_path / "clock.jpg"
    create_clock_image(image_path, 10, 25)

    assert predict_time_from_image(image_path) == "10:25"


def test_predict_time_from_wall_clock_fixture() -> None:
    assert predict_time_from_image(FIXTURES_DIR / "wall_clock_10_10.jpg") == "10:10:30"


def test_predict_time_from_wrist_watch_fixture() -> None:
    assert predict_time_from_image(FIXTURES_DIR / "wrist_watch_10_58.jpg") == "12:58:54"


@pytest.mark.parametrize(
    ("filename", "expected_time"),
    [
        ("1.jpg", "10:10:30"),
        ("2.jpg", "10:10:32"),
        ("3.png", "10:10"),
        ("4.jpg", "02:04:32"),
        ("5.jpg", "09:01:53"),
    ],
)
def test_predict_time_from_local_test_images(filename: str, expected_time: str) -> None:
    assert predict_time_from_image(LOCAL_TEST_IMAGES_DIR / filename) == expected_time


def test_predict_time_rejects_local_photo_without_clock() -> None:
    with pytest.raises(ClockRecognitionError):
        predict_time_from_image(LOCAL_TEST_IMAGES_DIR / "Я.jpg")


def test_predict_time_rejects_image_without_clock(tmp_path) -> None:
    image_path = tmp_path / "no_clock.jpg"
    image = np.random.default_rng(42).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    cv2.imwrite(str(image_path), image)

    with pytest.raises(ClockRecognitionError):
        predict_time_from_image(image_path)


def test_predict_time_rejects_circle_with_random_lines(tmp_path) -> None:
    image_path = tmp_path / "circle_random_lines.jpg"
    image = np.full((700, 700, 3), 230, dtype=np.uint8)
    cv2.circle(image, (350, 350), 250, (40, 40, 40), 8, cv2.LINE_AA)
    cv2.line(image, (220, 200), (500, 500), (0, 0, 0), 8, cv2.LINE_AA)
    cv2.line(image, (200, 500), (500, 250), (0, 0, 0), 6, cv2.LINE_AA)
    cv2.imwrite(str(image_path), image)

    with pytest.raises(ClockRecognitionError):
        predict_time_from_image(image_path)


def test_predict_time_rejects_invalid_image(tmp_path) -> None:
    file_path = tmp_path / "invalid.jpg"
    file_path.write_text("not image", encoding="utf-8")

    with pytest.raises(ClockRecognitionError):
        predict_time_from_image(file_path)
