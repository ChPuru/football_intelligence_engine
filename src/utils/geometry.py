from typing import Tuple, Optional
import numpy as np
import cv2


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)


def transform_point(point: Tuple[float, float], matrix: np.ndarray) -> Optional[Tuple[float, float]]:
    try:
        p = np.array([point[0], point[1], 1.0])
        result = matrix @ p
        result = result / result[2]
        return (float(result[0]), float(result[1]))
    except Exception:
        return None


def get_bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def get_bbox_foot_position(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


def get_bbox_width(bbox: Tuple[float, float, float, float]) -> float:
    return bbox[2] - bbox[0]


def get_bbox_height(bbox: Tuple[float, float, float, float]) -> float:
    return bbox[3] - bbox[1]


def point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon.astype(np.float32), point, False) >= 0


def calculate_convex_hull_area(points: np.ndarray) -> float:
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(points)
        return hull.volume
    except Exception:
        return 0.0


def normalize_to_pitch(position: Tuple[float, float], pitch_length: float = 105.0, pitch_width: float = 68.0) -> Tuple[float, float]:
    return (position[0] / pitch_length, position[1] / pitch_width)
