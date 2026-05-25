import json
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, degrees, hypot, pi, sin
from pathlib import Path

import cv2
import numpy as np


class ClockRecognitionError(Exception):
    pass


@dataclass(frozen=True)
class ClockFace:
    center: tuple[float, float]
    radius: float
    score: float = 0.0


@dataclass(frozen=True)
class HandCandidate:
    angle: float
    reach: float
    score: float
    width: float = 0.0
    red_score: float = 0.0


@dataclass(frozen=True)
class HandRoles:
    hour: HandCandidate
    minute: HandCandidate
    second: HandCandidate | None = None


@dataclass(frozen=True)
class HandRoleModel:
    classes: tuple[str, ...]
    means: dict[str, list[float]]
    stds: dict[str, list[float]]
    priors: dict[str, float]


MODEL_PATH = Path(__file__).resolve().parents[1] / "ml_models" / "hand_role_model.json"


def predict_time_from_image(image_path: str | Path) -> str:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ClockRecognitionError("Файл не является изображением")

    image = normalize_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = detect_clock_face(gray)
    if dial_mark_score(gray, face) < 0.12:
        raise ClockRecognitionError("Не удалось найти циферблат на изображении")

    candidates = detect_hands_with_hough(image, gray, face)

    if len(candidates) < 2:
        raise ClockRecognitionError("Не удалось определить время на изображении")

    roles = choose_hand_roles(candidates, face)
    second_angle = roles.second.angle if roles.second is not None else None
    return format_time(roles.hour.angle, roles.minute.angle, second_angle)


def normalize_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    max_side = max(height, width)
    if max_side <= 1000:
        return image
    scale = 1000 / max_side
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def detect_clock_face(gray: np.ndarray) -> ClockFace:
    height, width = gray.shape
    min_dimension = min(height, width)
    blurred = cv2.medianBlur(gray, 5)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    global_edge_density = float(np.mean(edges > 0))
    if global_edge_density < 0.001 or global_edge_density > 0.18:
        raise ClockRecognitionError("Не удалось найти циферблат на изображении")
    candidates: list[ClockFace] = []

    for param2 in (58, 50, 42, 34, 28):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(50, min_dimension // 4),
            param1=100,
            param2=param2,
            minRadius=max(30, int(min_dimension * 0.12)),
            maxRadius=int(min_dimension * 0.55),
        )
        if circles is None:
            continue
        for rank, circle in enumerate(np.round(circles[0]).astype(int)[:12]):
            scored = score_clock_circle(gray, edges, circle, rank, param2)
            if scored is not None:
                candidates.append(scored)

    if candidates:
        return max(candidates, key=lambda item: item.score)

    edges = cv2.Canny(blurred, 60, 160)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_dimension * min_dimension * 0.05:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < min_dimension * 0.20 or radius > min_dimension * 0.55:
            continue
        circularity = area / (pi * radius * radius)
        if circularity < 0.50:
            continue
        scored = score_clock_circle(gray, edges, (int(x), int(y), int(radius)), 0, 18)
        if scored is not None:
            candidates.append(ClockFace(scored.center, scored.radius, scored.score + circularity * 20))

    if candidates:
        return max(candidates, key=lambda item: item.score)

    raise ClockRecognitionError("Не удалось найти циферблат на изображении")


def detect_hands_with_hough(image: np.ndarray, gray: np.ndarray, face: ClockFace) -> list[HandCandidate]:
    radius = face.radius
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 125)
    mask = create_face_mask(gray.shape, face, 0.74)
    center_mask = create_face_mask(gray.shape, face, 0.06)
    edges = cv2.bitwise_and(edges, mask)
    edges = cv2.bitwise_and(edges, cv2.bitwise_not(center_mask))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(12, int(radius * 0.09)),
        minLineLength=max(18, int(radius * 0.12)),
        maxLineGap=max(6, int(radius * 0.08)),
    )

    if lines is None:
        return []

    candidates: list[HandCandidate] = []
    center = face.center

    for line in lines[:, 0]:
        x1, y1, x2, y2 = map(float, line)
        first = (x1, y1)
        second = (x2, y2)
        length = distance(first, second)
        if length < radius * 0.12:
            continue

        center_distance = distance_point_to_segment(center, first, second)
        first_distance = distance(center, first)
        second_distance = distance(center, second)
        near_distance = min(first_distance, second_distance)
        far_distance = max(first_distance, second_distance)
        if center_distance > radius * 0.14:
            continue
        if near_distance > radius * 0.45 and center_distance > radius * 0.08:
            continue
        if far_distance < radius * 0.25 or far_distance > radius * 0.82:
            continue

        far_point = first if first_distance >= second_distance else second
        angle = angle_from_center(center, far_point)
        support, width, red_score = ray_features(image, gray, face, angle, far_distance)
        score = length + far_distance * 0.45 - center_distance * 2.0 + support * radius
        candidates.append(HandCandidate(angle=angle, reach=far_distance, score=score, width=width, red_score=red_score))

    return group_candidates(candidates, max_angle_delta=8.0)


def detect_hands_radial(gray: np.ndarray, face: ClockFace) -> list[HandCandidate]:
    radius = face.radius
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    block_size = max(21, int(radius // 4) * 2 + 1)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        6,
    )
    mask = create_face_mask(gray.shape, face, 0.86)
    binary = cv2.bitwise_and(binary, mask)

    y_indexes, x_indexes = np.where(binary > 0)
    if len(x_indexes) == 0:
        return []

    cx, cy = face.center
    dx = x_indexes.astype(np.float32) - cx
    dy = y_indexes.astype(np.float32) - cy
    distances = np.sqrt(dx * dx + dy * dy)
    valid = (distances > radius * 0.12) & (distances < radius * 0.86)
    if not np.any(valid):
        return []

    dx = dx[valid]
    dy = dy[valid]
    distances = distances[valid]
    angles = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360
    bins = np.round(angles).astype(int) % 360
    weights = np.power(distances / radius, 1.4)
    histogram = np.zeros(360, dtype=np.float32)
    np.add.at(histogram, bins, weights)
    kernel = np.ones(9, dtype=np.float32) / 9
    smoothed = np.convolve(np.r_[histogram[-4:], histogram, histogram[:4]], kernel, mode="valid")

    candidates: list[HandCandidate] = []
    selected_angles: list[int] = []

    for angle_bin in np.argsort(smoothed)[::-1]:
        if len(selected_angles) >= 8:
            break
        if any(angular_difference(float(angle_bin), float(existing)) < 18 for existing in selected_angles):
            continue
        selected_angles.append(int(angle_bin))
        local = np.array([angular_difference(angle, float(angle_bin)) <= 7 for angle in angles])
        if not np.any(local):
            continue
        reach = float(np.percentile(distances[local], 98))
        if reach < radius * 0.28:
            continue
        score = float(smoothed[angle_bin] + reach)
        candidates.append(HandCandidate(angle=float(angle_bin), reach=reach, score=score))

    return group_candidates(candidates, max_angle_delta=14.0)


def score_clock_circle(
    gray: np.ndarray,
    edges: np.ndarray,
    circle: np.ndarray | tuple[int, int, int],
    rank: int,
    param2: int,
) -> ClockFace | None:
    height, width = gray.shape
    x, y, radius = map(float, circle)
    min_dimension = min(height, width)
    if radius < min_dimension * 0.12 or radius > min_dimension * 0.56:
        return None
    if not 0 <= x < width or not 0 <= y < height:
        return None

    inside_ratio = circle_inside_ratio(gray.shape, (x, y), radius)
    if inside_ratio < 0.90:
        return None

    edge_support = circle_edge_support(edges, (x, y), radius)
    if edge_support < 0.20:
        return None

    face = ClockFace(center=(x, y), radius=radius)
    dial_mask = create_face_mask(gray.shape, face, 0.85)
    inner_mask = create_face_mask(gray.shape, face, 0.55)
    dial_edge_density = float(np.mean(edges[dial_mask > 0] > 0))
    inner_edge_density = float(np.mean(edges[inner_mask > 0] > 0))
    if dial_edge_density > 0.14 or inner_edge_density > 0.16:
        return None

    center_distance = distance((x, y), (width / 2, height / 2))
    center_score = max(0.0, 1.0 - center_distance / max(width, height))
    radius_score = min(radius / min_dimension, 0.55)
    score = edge_support * 100 + inside_ratio * 20 + center_score * 8 + radius_score * 10 + param2 * 0.2 - rank
    return ClockFace(center=(x, y), radius=radius, score=score)


def circle_inside_ratio(shape: tuple[int, int], center: tuple[float, float], radius: float) -> float:
    height, width = shape
    x, y = center
    left = max(0.0, x - radius)
    right = min(float(width), x + radius)
    top = max(0.0, y - radius)
    bottom = min(float(height), y + radius)
    visible_area = max(0.0, right - left) * max(0.0, bottom - top)
    return visible_area / max(1.0, 4.0 * radius * radius)


def circle_edge_support(edges: np.ndarray, center: tuple[float, float], radius: float) -> float:
    cx, cy = center
    hits = 0
    for angle in np.linspace(0, 2 * pi, 360, endpoint=False):
        found = False
        for delta in (-3, 0, 3):
            x = int(round(cx + (radius + delta) * cos(angle)))
            y = int(round(cy + (radius + delta) * sin(angle)))
            if 0 <= x < edges.shape[1] and 0 <= y < edges.shape[0] and edges[y, x] > 0:
                found = True
                break
        if found:
            hits += 1
    return hits / 360.0


def dial_mark_score(gray: np.ndarray, face: ClockFace) -> float:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    block_size = max(15, int(face.radius * 0.14) // 2 * 2 + 1)
    dark = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        5,
    )
    edges = cv2.Canny(blurred, 40, 130)
    cx, cy = face.center
    hits = 0

    for angle in np.linspace(0, 360, 60, endpoint=False):
        radians = angle * pi / 180
        ux = sin(radians)
        uy = -cos(radians)
        support = 0
        for radius in np.linspace(face.radius * 0.66, face.radius * 0.91, 16):
            x = int(round(cx + ux * radius))
            y = int(round(cy + uy * radius))
            if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]:
                support += int(dark[y, x] > 0 or edges[y, x] > 0)
        hits += int(support >= 2)

    return hits / 60.0


def ray_features(
    image: np.ndarray,
    gray: np.ndarray,
    face: ClockFace,
    angle: float,
    reach: float,
) -> tuple[float, float, float]:
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 125)
    block_size = max(15, int(face.radius * 0.18) // 2 * 2 + 1)
    dark = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        7,
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] < 10) | (hsv[:, :, 0] > 170)) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 80))

    cx, cy = face.center
    radians = angle * pi / 180
    ux = sin(radians)
    uy = -cos(radians)
    px = cos(radians)
    py = sin(radians)
    edge_hits = 0
    dark_hits = 0
    red_hits = 0
    total = 0
    row_widths: list[int] = []

    for offset_along in np.linspace(face.radius * 0.08, min(reach, face.radius * 0.78), 80):
        row_dark_hits = 0
        for offset_side in np.linspace(-face.radius * 0.035, face.radius * 0.035, 9):
            x = int(round(cx + ux * offset_along + px * offset_side))
            y = int(round(cy + uy * offset_along + py * offset_side))
            if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]:
                total += 1
                edge_hits += int(edges[y, x] > 0)
                dark_value = int(dark[y, x] > 0)
                dark_hits += dark_value
                row_dark_hits += dark_value
                red_hits += int(red[y, x])
        if row_dark_hits:
            row_widths.append(row_dark_hits)

    if total == 0:
        return 0.0, 0.0, 0.0

    width = float(np.percentile(row_widths, 80)) if row_widths else 0.0
    support = edge_hits / total * 2.0 + dark_hits / total
    return support, width, red_hits / total


def create_face_mask(shape: tuple[int, int], face: ClockFace, scale: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    center = (int(round(face.center[0])), int(round(face.center[1])))
    radius = int(round(face.radius * scale))
    cv2.circle(mask, center, radius, 255, -1)
    return mask


def group_candidates(candidates: list[HandCandidate], max_angle_delta: float) -> list[HandCandidate]:
    if not candidates:
        return []

    clusters: list[list[HandCandidate]] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        for cluster in clusters:
            cluster_angle = circular_mean([item.angle for item in cluster], [item.score for item in cluster])
            if angular_difference(candidate.angle, cluster_angle) <= max_angle_delta:
                cluster.append(candidate)
                break
        else:
            clusters.append([candidate])

    grouped: list[HandCandidate] = []
    for cluster in clusters:
        weights = [max(item.score, 1.0) for item in cluster]
        angle = circular_mean([item.angle for item in cluster], weights)
        reach = max(item.reach for item in cluster)
        score = sum(item.score for item in cluster) + reach
        width = max(item.width for item in cluster)
        red_score = max(item.red_score for item in cluster)
        grouped.append(HandCandidate(angle=angle, reach=reach, score=score, width=width, red_score=red_score))

    return sorted(grouped, key=lambda item: (item.reach, item.score), reverse=True)


def choose_hand_roles(candidates: list[HandCandidate], face: ClockFace) -> HandRoles:
    sorted_candidates = sorted(candidates, key=lambda item: item.score, reverse=True)[:10]
    three_hand_result = best_hand_assignment(sorted_candidates, face, include_second=True, require_confident_second=True)
    if three_hand_result is not None:
        return three_hand_result

    non_red_candidates = [candidate for candidate in sorted_candidates if candidate.red_score < 0.055]
    two_hand_candidates = non_red_candidates if len(non_red_candidates) >= 2 else sorted_candidates
    two_hand_result = best_hand_assignment(two_hand_candidates, face, include_second=False)
    if two_hand_result is not None:
        return two_hand_result

    if three_hand_result is not None:
        return HandRoles(hour=three_hand_result.hour, minute=three_hand_result.minute)

    raise ClockRecognitionError("Не удалось уверенно разделить стрелки часов")


def choose_hour_and_minute_hands(candidates: list[HandCandidate]) -> tuple[HandCandidate, HandCandidate]:
    non_red_candidates = [candidate for candidate in candidates if candidate.red_score < 0.045]
    if len(non_red_candidates) >= 2:
        candidates = non_red_candidates

    sorted_candidates = sorted(candidates, key=lambda item: item.score, reverse=True)[:8]
    best_pair: tuple[float, HandCandidate, HandCandidate] | None = None

    for minute_hand in sorted_candidates:
        minute = minute_from_angle(minute_hand.angle)
        for hour_hand in sorted_candidates:
            if hour_hand is minute_hand:
                continue
            if angular_difference(minute_hand.angle, hour_hand.angle) < 8:
                continue

            consistency = hour_consistency_error(hour_hand.angle, minute)
            if consistency > 20:
                continue

            width_difference = hour_hand.width - minute_hand.width
            width_score = -max(width_difference, 0.0) * 7.0 + max(-width_difference, 0.0) * 7.0
            length_penalty = max(0.0, (hour_hand.reach - minute_hand.reach) / max(minute_hand.reach, 1.0)) * 2
            score = (
                consistency * 4
                + length_penalty
                + width_score
                - minute_hand.score * 0.001
                - hour_hand.score * 0.003
            )
            if best_pair is None or score < best_pair[0]:
                best_pair = (score, hour_hand, minute_hand)

    if best_pair is None:
        raise ClockRecognitionError("Не удалось уверенно разделить часовую и минутную стрелки")

    return best_pair[1], best_pair[2]


def best_hand_assignment(
    candidates: list[HandCandidate],
    face: ClockFace,
    include_second: bool,
    require_confident_second: bool = False,
) -> HandRoles | None:
    if include_second and len(candidates) < 3:
        return None
    if not include_second and len(candidates) < 2:
        return None

    best_score: float | None = None
    best_roles: HandRoles | None = None

    for hour_hand in candidates:
        for minute_hand in candidates:
            if minute_hand is hour_hand:
                continue
            minute = minute_from_angle(minute_hand.angle)
            consistency = hour_consistency_error(hour_hand.angle, minute)
            if consistency > 28:
                continue

            second_options: list[HandCandidate | None] = [None]
            if include_second:
                second_options = [
                    candidate
                    for candidate in candidates
                    if candidate is not hour_hand and candidate is not minute_hand
                ]

            for second_hand in second_options:
                if second_hand is not None and min(
                    angular_difference(second_hand.angle, hour_hand.angle),
                    angular_difference(second_hand.angle, minute_hand.angle),
                ) < 5:
                    continue

                roles = HandRoles(hour=hour_hand, minute=minute_hand, second=second_hand)
                if require_confident_second and not has_confident_second_hand(roles, face):
                    continue

                score = assignment_score(hour_hand, minute_hand, second_hand, face, consistency)
                if best_score is None or score < best_score:
                    best_score = score
                    best_roles = roles

    return best_roles


def assignment_score(
    hour_hand: HandCandidate,
    minute_hand: HandCandidate,
    second_hand: HandCandidate | None,
    face: ClockFace,
    consistency: float,
) -> float:
    score = consistency * 4.0
    score += role_cost(hour_hand, face, "hour") * 1.4
    score += role_cost(minute_hand, face, "minute") * 1.2

    if hour_hand.red_score > 0.055:
        score += 12.0
    if minute_hand.red_score > 0.055:
        score += 10.0

    width_difference = hour_hand.width - minute_hand.width
    score -= max(width_difference, 0.0) * 11.0
    score += max(-width_difference, 0.0) * 11.0
    score += max((hour_hand.reach - minute_hand.reach) / max(face.radius, 1.0), 0.0) * 3.0
    score -= minute_hand.score / max(face.radius * 8.0, 1.0)
    score -= hour_hand.score / max(face.radius * 10.0, 1.0)

    if second_hand is not None:
        score += role_cost(second_hand, face, "second")
        score -= second_hand.red_score * 20.0
        score += max(second_hand.width - min(hour_hand.width, minute_hand.width), 0.0) * 16.0
        score -= second_hand.score / max(face.radius * 12.0, 1.0)

    return score


def has_confident_second_hand(roles: HandRoles, face: ClockFace) -> bool:
    if roles.second is None:
        return False

    second = roles.second
    reach_ratio = second.reach / max(face.radius, 1.0)
    score_ratio = second.score / max(face.radius, 1.0)
    thinner_than_main = second.width + 0.75 < min(roles.hour.width, roles.minute.width)

    if second.red_score >= 0.04 and reach_ratio >= 0.38:
        return True
    if reach_ratio >= 0.50 and thinner_than_main:
        return True
    if reach_ratio >= 0.58 and score_ratio >= 2.0 and second.width + 0.5 < min(roles.hour.width, roles.minute.width):
        return True
    return False


def format_time(hour_angle: float, minute_angle: float, second_angle: float | None = None) -> str:
    minute = minute_from_angle(minute_angle)
    normalized_hour_angle = (hour_angle - minute * 0.5) % 360
    hour_index = int(round(normalized_hour_angle / 30.0)) % 12
    hour = 12 if hour_index == 0 else hour_index
    if second_angle is None:
        return f"{hour:02d}:{minute:02d}"
    second = second_from_angle(second_angle)
    return f"{hour:02d}:{minute:02d}:{second:02d}"


def minute_from_angle(angle: float) -> int:
    minute = int(round(angle / 6.0)) % 60
    nearest_five = int(round(minute / 5.0) * 5) % 60
    diff = min(abs(minute - nearest_five), 60 - abs(minute - nearest_five))
    if 7 <= minute <= 53 and diff <= 1:
        return nearest_five
    return minute


def second_from_angle(angle: float) -> int:
    return int(round(angle / 6.0)) % 60


def role_cost(candidate: HandCandidate, face: ClockFace, role: str) -> float:
    model = load_hand_role_model()
    vector = candidate_feature_vector(candidate, face)
    mean = np.array(model.means[role], dtype=np.float32)
    std = np.array(model.stds[role], dtype=np.float32)
    normalized = (np.array(vector, dtype=np.float32) - mean) / np.maximum(std, 0.001)
    prior = max(model.priors.get(role, 0.001), 0.001)
    return min(float(np.sum(normalized * normalized) - np.log(prior)), 6.0)


def candidate_feature_vector(candidate: HandCandidate, face: ClockFace) -> list[float]:
    return [
        float(candidate.reach / max(face.radius, 1.0)),
        float(candidate.width / 8.0),
        float(min(candidate.red_score, 0.35)),
        float(min(candidate.score / max(face.radius * 10.0, 1.0), 3.0)),
    ]


@lru_cache(maxsize=1)
def load_hand_role_model() -> HandRoleModel:
    if MODEL_PATH.exists():
        with MODEL_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return HandRoleModel(
            classes=tuple(data["classes"]),
            means={key: list(value) for key, value in data["means"].items()},
            stds={key: list(value) for key, value in data["stds"].items()},
            priors={key: float(value) for key, value in data["priors"].items()},
        )
    return default_hand_role_model()


def default_hand_role_model() -> HandRoleModel:
    return HandRoleModel(
        classes=("hour", "minute", "second"),
        means={
            "hour": [0.56, 0.82, 0.01, 0.75],
            "minute": [0.70, 0.64, 0.01, 0.90],
            "second": [0.68, 0.42, 0.10, 0.70],
        },
        stds={
            "hour": [0.18, 0.30, 0.035, 0.55],
            "minute": [0.16, 0.27, 0.035, 0.65],
            "second": [0.18, 0.24, 0.14, 0.70],
        },
        priors={"hour": 0.34, "minute": 0.34, "second": 0.32},
    )


def hour_consistency_error(hour_angle: float, minute: int) -> float:
    expected_angles = [((hour % 12) + minute / 60.0) * 30.0 for hour in range(12)]
    return min(angular_difference(hour_angle, expected_angle) for expected_angle in expected_angles)


def angle_from_center(center: tuple[float, float], point: tuple[float, float]) -> float:
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    return (degrees(atan2(dx, -dy)) + 360) % 360


def angular_difference(first: float, second: float) -> float:
    diff = abs((first - second) % 360)
    return min(diff, 360 - diff)


def circular_mean(angles: list[float], weights: list[float]) -> float:
    sin_sum = 0.0
    cos_sum = 0.0
    for angle, weight in zip(angles, weights, strict=True):
        radians = angle * pi / 180
        sin_sum += sin(radians) * weight
        cos_sum += cos(radians) * weight
    return (degrees(atan2(sin_sum, cos_sum)) + 360) % 360


def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return hypot(first[0] - second[0], first[1] - second[1])


def distance_point_to_segment(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    px, py = point
    x1, y1 = first
    x2, y2 = second
    dx = x2 - x1
    dy = y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return distance(point, first)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_squared))
    projection = (x1 + t * dx, y1 + t * dy)
    return distance(point, projection)
