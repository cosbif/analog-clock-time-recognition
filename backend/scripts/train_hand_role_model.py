import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.clock_recognition import (
    ClockRecognitionError,
    angular_difference,
    candidate_feature_vector,
    detect_clock_face,
    detect_hands_with_hough,
    normalize_image,
)


DEFAULT_DATASET_DIR = PROJECT_ROOT / "datasets" / "ticktockvqa"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "app" / "ml_models" / "hand_role_model.json"


def resize_for_training(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    current_max_side = max(height, width)
    if current_max_side <= max_side:
        return image
    scale = max_side / current_max_side
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def role_angles(hour: int, minute: int, second: int) -> dict[str, float]:
    return {
        "hour": ((hour % 12) + minute / 60 + second / 3600) * 30,
        "minute": (minute + second / 60) * 6,
        "second": second * 6,
    }


def extract_synthetic_samples(dataset_dir: Path, limit: int | None, max_side: int) -> dict[str, list[list[float]]]:
    labels_path = dataset_dir / "labels.csv"
    images_dir = dataset_dir / "images"
    samples: dict[str, list[list[float]]] = {"hour": [], "minute": [], "second": []}

    with labels_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            image = cv2.imread(str(images_dir / row["filename"]))
            if image is None:
                continue
            image = resize_for_training(normalize_image(image), max_side)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            try:
                face = detect_clock_face(gray)
                candidates = detect_hands_with_hough(image, gray, face)
            except ClockRecognitionError:
                continue

            angles = role_angles(int(row["hour"]), int(row["minute"]), int(row["second"]))
            used_indexes: set[int] = set()
            for role, expected_angle in sorted(angles.items(), key=lambda item: {"second": 0, "minute": 1, "hour": 2}[item[0]]):
                best_index = None
                best_delta = 360.0
                for index, candidate in enumerate(candidates):
                    if index in used_indexes:
                        continue
                    delta = angular_difference(candidate.angle, expected_angle)
                    if delta < best_delta:
                        best_index = index
                        best_delta = delta
                if best_index is not None and best_delta <= 12:
                    used_indexes.add(best_index)
                    samples[role].append(candidate_feature_vector(candidates[best_index], face))

    return samples


def extract_ticktock_samples(dataset_dir: Path, limit: int | None, max_side: int) -> dict[str, list[list[float]]]:
    samples: dict[str, list[list[float]]] = {"hour": [], "minute": [], "second": []}
    processed = 0

    for parquet_path in sorted(dataset_dir.glob("train-*.parquet")):
        parquet_file = pq.ParquetFile(parquet_path)
        columns = ["hour", "minute", "image"]
        for batch in parquet_file.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if limit is not None and processed >= limit:
                    return samples
                processed += 1

                encoded = row.get("image") or {}
                image_bytes = encoded.get("bytes")
                if not image_bytes:
                    continue

                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                if image is None:
                    continue

                image = resize_for_training(normalize_image(image), max_side)
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                try:
                    face = detect_clock_face(gray)
                    candidates = detect_hands_with_hough(image, gray, face)
                except ClockRecognitionError:
                    continue

                hour = int(row["hour"])
                minute = int(row["minute"])
                angles = role_angles(hour, minute, 0)
                used_indexes: set[int] = set()

                for role in ("minute", "hour"):
                    best_index = None
                    best_delta = 360.0
                    for index, candidate in enumerate(candidates):
                        if index in used_indexes:
                            continue
                        delta = angular_difference(candidate.angle, angles[role])
                        if delta < best_delta:
                            best_index = index
                            best_delta = delta
                    if best_index is not None and best_delta <= 18:
                        used_indexes.add(best_index)
                        samples[role].append(candidate_feature_vector(candidates[best_index], face))

                if processed % 100 == 0:
                    print(
                        json.dumps(
                            {
                                "processed": processed,
                                "hour": len(samples["hour"]),
                                "minute": len(samples["minute"]),
                                "second": len(samples["second"]),
                            },
                            ensure_ascii=False,
                        )
                    )

    return samples


def extract_samples(dataset_dir: Path, source: str, limit: int | None, max_side: int) -> dict[str, list[list[float]]]:
    if source == "synthetic":
        return extract_synthetic_samples(dataset_dir, limit, max_side)
    return extract_ticktock_samples(dataset_dir, limit, max_side)


def train_model(samples: dict[str, list[list[float]]]) -> dict:
    classes = ["hour", "minute", "second"]
    fallback = {
        "hour": [[0.56, 0.82, 0.01, 0.75]],
        "minute": [[0.70, 0.64, 0.01, 0.90]],
        "second": [[0.68, 0.42, 0.10, 0.70]],
    }
    usable_samples = {
        role: samples[role] if len(samples[role]) >= 10 else fallback[role]
        for role in classes
    }
    total = sum(len(usable_samples[role]) for role in classes)
    if total == 0:
        raise RuntimeError("Недостаточно обучающих примеров")

    means = {}
    stds = {}
    priors = {}

    for role in classes:
        values = np.array(usable_samples[role], dtype=np.float32)
        means[role] = np.mean(values, axis=0).round(6).tolist()
        stds[role] = np.maximum(np.std(values, axis=0), 0.05).round(6).tolist()
        priors[role] = round(len(usable_samples[role]) / total, 6)

    return {
        "classes": classes,
        "features": ["reach_ratio", "width_ratio", "red_score", "score_ratio"],
        "means": means,
        "stds": stds,
        "priors": priors,
        "counts": {role: len(samples[role]) for role in classes},
        "used_counts": {role: len(usable_samples[role]) for role in classes},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--source", choices=["ticktock", "synthetic"], default="ticktock")
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--max-side", type=int, default=640)
    args = parser.parse_args()

    samples = extract_samples(args.dataset_dir, args.source, args.limit, args.max_side)
    model = train_model(samples)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as file:
        json.dump(model, file, ensure_ascii=False, indent=2)
    print(f"Модель ролей стрелок сохранена: {args.output_path}")
    print(json.dumps(model["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
