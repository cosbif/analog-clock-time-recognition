import argparse
import csv
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "datasets" / "synthetic_clocks"


def point_from_angle(center: tuple[int, int], length: float, angle: float) -> tuple[int, int]:
    radians = angle * pi / 180
    return int(round(center[0] + length * sin(radians))), int(round(center[1] - length * cos(radians)))


def draw_hand(
    image: np.ndarray,
    center: tuple[int, int],
    angle: float,
    length: float,
    width: int,
    color: tuple[int, int, int],
    tail_length: float = 0.0,
) -> None:
    tip = point_from_angle(center, length, angle)
    tail = point_from_angle(center, -tail_length, angle)
    cv2.line(image, tail, tip, color, width, cv2.LINE_AA)


def draw_clock(hour: int, minute: int, second: int, rng: np.random.Generator) -> np.ndarray:
    size = 512
    image = np.full((size, size, 3), int(rng.integers(232, 256)), dtype=np.uint8)
    center = (
        int(size / 2 + rng.integers(-12, 13)),
        int(size / 2 + rng.integers(-12, 13)),
    )
    radius = int(rng.integers(185, 220))
    rim_color = tuple(int(value) for value in rng.integers(20, 80, size=3))
    face_color = tuple(int(value) for value in rng.integers(225, 256, size=3))

    cv2.circle(image, center, radius + 10, rim_color, -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, face_color, -1, cv2.LINE_AA)

    for mark in range(60):
        angle = mark * 6
        if mark % 5 == 0:
            inner = point_from_angle(center, radius * 0.82, angle)
            outer = point_from_angle(center, radius * 0.95, angle)
            width = int(rng.integers(3, 7))
        else:
            inner = point_from_angle(center, radius * 0.89, angle)
            outer = point_from_angle(center, radius * 0.95, angle)
            width = 1
        cv2.line(image, inner, outer, (30, 30, 30), width, cv2.LINE_AA)

    hour_angle = ((hour % 12) + minute / 60 + second / 3600) * 30
    minute_angle = (minute + second / 60) * 6
    second_angle = second * 6

    hand_palette = [(0, 0, 0), (30, 30, 30), (80, 65, 35), (120, 105, 65)]
    main_color = hand_palette[int(rng.integers(0, len(hand_palette)))]
    minute_color = main_color if rng.random() < 0.7 else hand_palette[int(rng.integers(0, len(hand_palette)))]
    second_color = (0, 0, 210) if rng.random() < 0.55 else (35, 35, 35)

    draw_hand(image, center, hour_angle, radius * rng.uniform(0.45, 0.60), int(rng.integers(7, 12)), main_color, radius * 0.08)
    draw_hand(image, center, minute_angle, radius * rng.uniform(0.65, 0.80), int(rng.integers(4, 8)), minute_color, radius * 0.08)
    draw_hand(image, center, second_angle, radius * rng.uniform(0.65, 0.83), int(rng.integers(1, 4)), second_color, radius * 0.16)

    cv2.circle(image, center, int(rng.integers(6, 10)), (20, 20, 20), -1, cv2.LINE_AA)
    return image


def generate_dataset(output_dir: Path, count: int, seed: int) -> None:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    labels_path = output_dir / "labels.csv"

    with labels_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "hour", "minute", "second"])
        writer.writeheader()
        for index in range(count):
            hour = int(rng.integers(1, 13))
            minute = int(rng.integers(0, 60))
            second = int(rng.integers(0, 60))
            image = draw_clock(hour, minute, second, rng)
            filename = f"clock_{index:05d}_{hour:02d}_{minute:02d}_{second:02d}.png"
            cv2.imwrite(str(images_dir / filename), image)
            writer.writerow({"filename": filename, "hour": hour, "minute": minute, "second": second})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.output_dir, args.count, args.seed)
    print(f"Синтетический датасет создан: {args.output_dir}")


if __name__ == "__main__":
    main()
