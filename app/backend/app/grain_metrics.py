from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .config import GSAT_DIR
from .image_ops import rotate_same_size

SIZE_CLASS_BUCKETS = [
    ("Микрозернистый", "<0.1 мм", 1),
    ("Мелкозернистый", "0.1-0.4 мм", 2),
    ("Мелкозернистый", "0.4-1 мм", 3),
    ("Мелкозернистый", "1-2 мм", 4),
    ("Среднезернистый", "2-5 мм", 5),
    ("Крупнозернистый", ">5 мм", 6),
]

sys.path.insert(0, str(GSAT_DIR / "imppy3d_functions"))
try:
    from grain_size_functions import find_intersections
except Exception:
    def find_intersections(pixel_arr_in):
        pairs = []
        start = -1
        for idx in range(pixel_arr_in.size - 1):
            val = pixel_arr_in[idx]
            nxt = pixel_arr_in[idx + 1]
            if nxt < val:
                start = idx + 1
            if nxt > val and start != -1:
                end = idx + 1
                if end - start > 2:
                    pairs.append([start, end])
                start = -1
        return np.array(pairs)


def calculate_grain_parameters(
    mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float = 0.0,
    row_step: int = 60,
    angles: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0),
    roi_mask: np.ndarray | None = None,
) -> dict:
    binary = _white_foreground_mask(mask)
    roi = _normalize_roi_mask(roi_mask, binary.shape)
    if roi is not None:
        binary[roi == 0] = 0
        binary = np.maximum(binary, _roi_inner_perimeter(roi, thickness_px=2))
    row_step = max(1, min(int(row_step), binary.shape[0] - 1))
    distances_px: list[float] = []

    pad = int(np.ceil((np.hypot(*binary.shape) - min(binary.shape)) * 0.55))
    padded = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    for angle in angles:
        if angle:
            rotated = rotate_same_size(padded, angle).astype(np.uint8)
            rotated = np.where(rotated >= 128, 255, 0).astype(np.uint8)
        else:
            rotated = padded

        for row_idx in range(0, rotated.shape[0], row_step):
            segments = find_intersections(rotated[row_idx])
            if segments.size:
                distances_px.extend((segments[:, 1] - segments[:, 0]).astype(float).tolist())

    distances = np.array(distances_px, dtype=np.float64)
    total_segments = int(distances.size)
    if min_grain_size_um > 0 and distances.size:
        distances = distances[(distances * microns_per_pixel) >= min_grain_size_um]
    if distances.size == 0:
        return {
            "segments": 0,
            "segments_before_filter": total_segments,
            "mean_um": 0.0,
            "median_um": 0.0,
            "std_um": 0.0,
            "min_um": 0.0,
            "max_um": 0.0,
            "microns_per_pixel": microns_per_pixel,
            "min_grain_size_um": min_grain_size_um,
        }

    distances_um = distances * microns_per_pixel
    return {
        "segments": int(distances_um.size),
        "segments_before_filter": total_segments,
        "mean_um": float(np.mean(distances_um)),
        "median_um": float(np.median(distances_um)),
        "std_um": float(np.std(distances_um)),
        "min_um": float(np.min(distances_um)),
        "max_um": float(np.max(distances_um)),
        "microns_per_pixel": float(microns_per_pixel),
        "min_grain_size_um": float(min_grain_size_um),
    }


def calculate_grain_regions(
    mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float = 0.0,
    roi_mask: np.ndarray | None = None,
    exclude_roi_edge: bool = False,
) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    boundaries = _white_foreground_mask(mask)
    roi = _normalize_roi_mask(roi_mask, boundaries.shape)
    roi_perimeter = np.zeros_like(boundaries)
    if roi is not None:
        boundaries[roi == 0] = 0
        roi_perimeter = _roi_inner_perimeter(roi, thickness_px=2)
        boundaries = np.maximum(boundaries, roi_perimeter)
    _, region_boundaries = _region_boundaries_from_mask(boundaries)

    if roi is None:
        interiors = np.where(region_boundaries > 0, 0, 255).astype(np.uint8)
    else:
        interiors = np.where((region_boundaries == 0) & (roi > 0), 255, 0).astype(np.uint8)
    labels_count, labels, stats, centroids = cv2.connectedComponentsWithStats(interiors, 8)
    edge_labels: set[int] = set()
    if roi is not None and np.count_nonzero(roi_perimeter):
        contact_band = cv2.dilate(roi_perimeter, np.ones((5, 5), np.uint8), iterations=1)
        edge_labels = {int(value) for value in np.unique(labels[contact_band > 0]) if int(value) > 0}
    excluded_edge_labels = edge_labels if exclude_roi_edge else set()

    grains: list[dict] = []
    encoded_labels = np.zeros((*boundaries.shape, 3), dtype=np.uint8)
    color_map = np.zeros((*boundaries.shape, 3), dtype=np.uint8)
    valid_count = 0
    rejected_count = 0

    for label_id in range(1, labels_count):
        if label_id in excluded_edge_labels:
            continue
        area_px = int(stats[label_id, cv2.CC_STAT_AREA])
        if area_px <= 0:
            continue

        area_um2 = area_px * microns_per_pixel * microns_per_pixel
        eq_diameter_um = float(2.0 * np.sqrt(area_um2 / np.pi))
        if min_grain_size_um > 0 and eq_diameter_um < min_grain_size_um:
            rejected_count += 1
            continue

        component = (labels == label_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter_px = float(sum(cv2.arcLength(contour, True) for contour in contours))
        perimeter_um = perimeter_px * microns_per_pixel
        circularity = float(4.0 * np.pi * area_px / (perimeter_px * perimeter_px)) if perimeter_px > 0 else 0.0

        major_axis_um = 0.0
        minor_axis_um = 0.0
        aspect_ratio = 0.0
        if contours:
            contour = max(contours, key=cv2.contourArea)
            if len(contour) >= 5:
                (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
            else:
                (_, _), (axis_a, axis_b), _ = cv2.minAreaRect(contour)
            major_axis_px = max(float(axis_a), float(axis_b))
            minor_axis_px = max(1.0, min(float(axis_a), float(axis_b)))
            major_axis_um = major_axis_px * microns_per_pixel
            minor_axis_um = minor_axis_px * microns_per_pixel
            aspect_ratio = major_axis_px / minor_axis_px

        valid_count += 1
        out_id = valid_count
        region = labels == label_id
        encoded_labels[..., 2][region] = out_id & 255
        encoded_labels[..., 1][region] = (out_id >> 8) & 255
        encoded_labels[..., 0][region] = (out_id >> 16) & 255
        color = np.array([
            (37 * out_id + 80) % 220 + 20,
            (83 * out_id + 45) % 220 + 20,
            (131 * out_id + 15) % 220 + 20,
        ], dtype=np.uint8)
        color_map[region] = color

        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label_id]
        grains.append({
            "id": out_id,
            "area_px": area_px,
            "area_um2": float(area_um2),
            "equivalent_diameter_um": eq_diameter_um,
            "perimeter_um": float(perimeter_um),
            "circularity": circularity,
            "major_axis_um": float(major_axis_um),
            "minor_axis_um": float(minor_axis_um),
            "aspect_ratio": float(aspect_ratio),
            "centroid": {"x": float(cx), "y": float(cy)},
            "bbox": {"x": x, "y": y, "width": w, "height": h},
            "touches_roi_edge": label_id in edge_labels,
            "size_class": classify_grain_size(eq_diameter_um),
            "map_color_rgb": [int(color[2]), int(color[1]), int(color[0])],
        })

    classification = summarize_size_classes(grains)
    visible_boundaries = region_boundaries > 0
    if roi is not None:
        visible_boundaries &= roi > 0
    color_map[visible_boundaries] = (255, 255, 255)
    available_regions = max(0, labels_count - 1 - len(excluded_edge_labels))
    summary = {
        "grains": valid_count,
        "grains_before_filter": available_regions,
        "rejected_small_grains": rejected_count,
        "excluded_incomplete_edge_grains": int(len(excluded_edge_labels)),
        "included_edge_grains": int(sum(bool(grain.get("touches_roi_edge")) for grain in grains)),
        "edge_regions_before_filter": int(len(edge_labels)),
        "min_grain_size_um": float(min_grain_size_um),
        "region_boundary_pixels": int(np.count_nonzero(visible_boundaries)),
        "classification": classification,
    }
    return grains, encoded_labels, color_map, summary

def classify_grain_size(equivalent_diameter_um: float) -> dict:
    diameter_mm = equivalent_diameter_um / 1000.0
    if diameter_mm < 0.1:
        label = "Микрозернистый"
        range_label = "<0.1 мм"
        order = 1
    elif diameter_mm < 0.4:
        label = "Мелкозернистый"
        range_label = "0.1-0.4 мм"
        order = 2
    elif diameter_mm < 1.0:
        label = "Мелкозернистый"
        range_label = "0.4-1 мм"
        order = 3
    elif diameter_mm < 2.0:
        label = "Мелкозернистый"
        range_label = "1-2 мм"
        order = 4
    elif diameter_mm < 5.0:
        label = "Среднезернистый"
        range_label = "2-5 мм"
        order = 5
    else:
        label = "Крупнозернистый"
        range_label = ">5 мм"
        order = 6
    return {
        "label": label,
        "range": range_label,
        "diameter_mm": float(diameter_mm),
        "order": order,
    }


def summarize_size_classes(grains: list[dict]) -> list[dict]:
    counts = {order: 0 for _, _, order in SIZE_CLASS_BUCKETS}
    for grain in grains:
        size_class = grain.get("size_class") or classify_grain_size(float(grain.get("equivalent_diameter_um", 0.0) or 0.0))
        counts[int(size_class["order"])] += 1
    total = max(1, len(grains))
    return [
        {
            "label": label,
            "range": range_label,
            "count": int(counts[order]),
            "share": float(counts[order] / total if grains else 0.0),
        }
        for label, range_label, order in SIZE_CLASS_BUCKETS
    ]


def fill_small_grains_on_mask(
    mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float = 0.0,
) -> tuple[np.ndarray, dict, np.ndarray]:
    boundaries, region_boundaries = _region_boundaries_from_mask(mask)
    filled_regions = np.zeros_like(boundaries)
    if min_grain_size_um <= 0:
        return boundaries, {
            "filled_small_grains": 0,
            "filled_small_grain_pixels": 0,
            "min_grain_size_um": float(min_grain_size_um),
        }, filled_regions

    interiors = np.where(region_boundaries > 0, 0, 255).astype(np.uint8)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(interiors, 8)
    filtered = boundaries.copy()
    filled_count = 0
    filled_pixels = 0

    for label_id in range(1, labels_count):
        area_px = int(stats[label_id, cv2.CC_STAT_AREA])
        if area_px <= 0:
            continue

        area_um2 = area_px * microns_per_pixel * microns_per_pixel
        eq_diameter_um = float(2.0 * np.sqrt(area_um2 / np.pi))
        if eq_diameter_um >= min_grain_size_um:
            continue

        region = labels == label_id
        filtered[region] = 255
        filled_regions[region] = 255
        filled_count += 1
        filled_pixels += int(np.count_nonzero(region))

    return filtered, {
        "filled_small_grains": filled_count,
        "filled_small_grain_pixels": filled_pixels,
        "min_grain_size_um": float(min_grain_size_um),
    }, filled_regions


def _region_boundaries_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    boundaries = _white_foreground_mask(mask)
    if np.mean(boundaries > 0) < 0.08:
        region_boundaries = cv2.dilate(boundaries, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)
    else:
        region_boundaries = boundaries
    return boundaries, region_boundaries


def _normalize_roi_mask(roi_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if roi_mask is None:
        return None
    roi = roi_mask
    if roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if roi.shape != shape:
        roi = cv2.resize(roi, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(roi > 0, 255, 0).astype(np.uint8)


def _roi_inner_perimeter(roi: np.ndarray, thickness_px: int = 2) -> np.ndarray:
    padded = cv2.copyMakeBorder(roi, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=max(1, int(thickness_px)))
    eroded = eroded[1:-1, 1:-1]
    return np.where((roi > 0) & (eroded == 0), 255, 0).astype(np.uint8)


def _white_foreground_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)
