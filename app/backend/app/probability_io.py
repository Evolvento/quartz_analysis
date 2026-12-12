from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .image_io import imwrite_unicode, try_imread_unicode


def save_response_map(path: Path, values: np.ndarray, roi_mask: np.ndarray | None = None) -> Path:
    response = normalize_response_map(values)
    if roi_mask is not None:
        roi = normalize_roi(roi_mask, response.shape)
        response = response.copy()
        response[~roi] = 0.0
    encoded = np.round(response * 255.0).astype(np.uint8)
    imwrite_unicode(path, encoded)
    return path


def load_response_map(path: Path, shape: tuple[int, int] | None = None) -> np.ndarray | None:
    encoded = try_imread_unicode(path, cv2.IMREAD_GRAYSCALE)
    if encoded is None:
        return None
    response = encoded.astype(np.float32) / 255.0
    if shape is not None and response.shape != shape:
        response = cv2.resize(response, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(response, 0.0, 1.0)


def effective_response_map(
    probability: np.ndarray,
    raw_mask: np.ndarray,
    current_mask: np.ndarray,
    *,
    added_strength: float = 0.78,
) -> np.ndarray:
    """Respect manual/pipeline edits while retaining the original ECPN evidence."""
    shape = current_mask.shape[:2]
    response = normalize_response_map(probability, shape).copy()
    raw = normalize_roi(raw_mask, shape)
    current = normalize_roi(current_mask, shape)
    added = current & ~raw
    removed = raw & ~current
    response[added] = np.maximum(response[added], float(np.clip(added_strength, 0.0, 1.0)))
    response[removed] = 0.0
    return response


def agreement_statistics(
    agreement: np.ndarray | None,
    probability: np.ndarray,
    *,
    threshold: float,
    group_count: int,
) -> dict:
    response = normalize_response_map(probability)
    boundary = response >= float(threshold)
    available = agreement is not None and group_count > 1
    if not available:
        return {
            "available": False,
            "method": "single_input" if group_count <= 1 else "unavailable",
            "batch_count": int(max(1, group_count)),
            "threshold": round(float(threshold), 4),
            "mean_support_pct": None,
            "multi_batch_boundary_pct": None,
        }
    support = normalize_response_map(agreement, response.shape)
    values = support[boundary]
    cutoff = min(1.0, (2.0 - 0.25) / max(1, group_count))
    return {
        "available": True,
        "method": "batch_vote",
        "batch_count": int(group_count),
        "threshold": round(float(threshold), 4),
        "mean_support_pct": round(100.0 * float(np.mean(values)), 3) if values.size else 0.0,
        "multi_batch_boundary_pct": round(100.0 * float(np.mean(values >= cutoff)), 3) if values.size else 0.0,
    }


def coverage_statistics(valid_masks: list[np.ndarray] | None, shape: tuple[int, int]) -> dict:
    if not valid_masks:
        return {
            "coverage_min_frames": 1,
            "coverage_mean_frames": 1.0,
            "coverage_at_least_7_ratio": 0.0,
            "coverage_holes": 0,
        }
    coverage = np.zeros(shape, dtype=np.uint16)
    for mask in valid_masks:
        current = normalize_roi(mask, shape)
        coverage += current.astype(np.uint16)
    covered = coverage > 0
    values = coverage[covered]
    holes = _coverage_holes(covered)
    return {
        "coverage_min_frames": int(values.min()) if values.size else 0,
        "coverage_mean_frames": round(float(values.mean()), 3) if values.size else 0.0,
        "coverage_at_least_7_ratio": round(float(np.mean(coverage >= 7)), 6),
        "coverage_holes": holes,
    }


def normalize_response_map(values: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    response = np.asarray(values, dtype=np.float32)
    if response.ndim == 3:
        response = response[..., 0]
    if shape is not None and response.shape != shape:
        response = cv2.resize(response, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    if response.size and float(np.nanmax(response)) > 1.0:
        response = response / 255.0
    return np.clip(np.nan_to_num(response, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def normalize_roi(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    value = np.asarray(mask)
    if value.ndim == 3:
        value = cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)
    if value.shape != shape:
        value = cv2.resize(value.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return value > 0


def _coverage_holes(covered: np.ndarray) -> int:
    missing = ~covered
    count, labels = cv2.connectedComponents(missing.astype(np.uint8), 8)
    if count <= 1:
        return 0
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    border_labels = {int(value) for value in border if value > 0}
    return max(0, count - 1 - len(border_labels))
