from __future__ import annotations

import cv2
import numpy as np

from .image_ops import skeletonize
from .minimum_size_filter import merge_regions_below_diameter
from .postprocess import complete_boundary_lines_probability, prune_dangling_branches


def build_one_click_grain_map(
    probability_map: np.ndarray,
    roi_mask: np.ndarray | None,
    roi_perimeter: np.ndarray | None,
    *,
    microns_per_pixel: float,
    min_grain_size_um: float,
    strong_threshold: float = 0.68,
    weak_threshold: float = 0.34,
    output_thickness_px: int = 2,
) -> tuple[np.ndarray, dict]:
    """Build a calculated-ready, cycle-only boundary map from ECPN response.

    The pipeline deliberately starts from the saved continuous ECPN response,
    not from a mask modified by earlier post-processing steps:

    1. hysteresis keeps weak pixels only when connected to a strong response;
    2. strong lines are temporarily thickened to seal sub-pixel defects;
    3. topology-preserving skeletonization normalizes them to about 3 px;
    4. short gaps are completed along the ECPN response by geodesic A*;
    5. graph bridge removal keeps only edges belonging to closed cycles;
    6. optional minimum-diameter merging and a final cycle pass guarantee that
       no dangling fragments survive the operation.
    """
    probability = _normalize_probability(probability_map)
    roi = _normalize_roi(roi_mask, probability.shape)
    perimeter = _normalize_perimeter(roi_perimeter, roi)
    strong_threshold = float(np.clip(strong_threshold, 0.05, 0.99))
    weak_threshold = float(np.clip(weak_threshold, 0.01, strong_threshold))
    output_thickness_px = int(np.clip(output_thickness_px, 1, 3))

    selected, hysteresis_stats = _select_supported_boundaries(
        probability,
        roi,
        perimeter,
        strong_threshold=strong_threshold,
        weak_threshold=weak_threshold,
    )

    # A wide temporary core closes tiny sampling defects before thinning. The
    # following skeletonization is topology-preserving, so it cannot sever a
    # component merely because its original ECPN line was wide.
    dense_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dense = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, dense_kernel, iterations=1)
    dense = cv2.dilate(dense, dense_kernel, iterations=1)
    dense[~roi] = 0
    dense[perimeter > 0] = 255

    skeleton = skeletonize(dense > 0, method="zhang_suen").astype(np.uint8) * 255
    normalized = _thicken_skeleton(skeleton, output_thickness_px)
    normalized[~roi] = 0
    normalized[perimeter > 0] = 255

    completed, completion_stats = complete_boundary_lines_probability(
        normalized,
        probability,
        preserve_mask=perimeter,
        thickness_px=output_thickness_px,
        strong_threshold=strong_threshold,
        weak_threshold=weak_threshold,
        max_path_distance=56,
        directional_length=17,
        min_endpoint_alignment=-0.10,
        min_path_mean_probability=0.16,
        probability_cost_weight=1.25,
        length_cost_weight=0.07,
        turn_penalty=0.45,
        max_path_stretch=1.8,
        search_margin=18,
        allow_endpoint_to_segment=True,
        max_candidates_per_endpoint=4,
        max_candidate_paths=256,
        max_search_nodes=24000,
    )

    cycles, first_cycle_stats = prune_dangling_branches(
        completed,
        max_branch_length=10000,
        thickness_px=output_thickness_px,
        skeleton_method="zhang_suen",
    )
    cycles[~roi] = 0
    cycles[perimeter > 0] = 255

    size_filtered, size_stats, _ = merge_regions_below_diameter(
        cycles,
        microns_per_pixel,
        min_grain_size_um,
        roi_mask=(roi.astype(np.uint8) * 255),
        probability_map=probability,
        boundary_thickness_px=output_thickness_px,
    )
    final_mask, final_cycle_stats = prune_dangling_branches(
        size_filtered,
        max_branch_length=10000,
        thickness_px=output_thickness_px,
        skeleton_method="zhang_suen",
    )
    final_mask[~roi] = 0
    final_mask[perimeter > 0] = 255

    final_skeleton = skeletonize(final_mask > 0, method="zhang_suen").astype(np.uint8)
    endpoint_count = _endpoint_count(final_skeleton)
    stats = {
        "enabled": True,
        "method": "one_click_strong_ecpn_closed_cycles",
        "strong_threshold": round(strong_threshold, 4),
        "weak_threshold": round(weak_threshold, 4),
        "output_line_width_px": 2 * output_thickness_px - 1,
        "strong_pixels": hysteresis_stats["strong_pixels"],
        "hysteresis_pixels": hysteresis_stats["hysteresis_pixels"],
        "discarded_weak_pixels": hysteresis_stats["discarded_weak_pixels"],
        "temporary_dense_pixels": int(np.count_nonzero(dense)),
        "normalized_pixels": int(np.count_nonzero(normalized)),
        "connections_added": int(completion_stats.get("paths_added", 0) or 0),
        "bridge_pixels_added": int(completion_stats.get("added_pixels", 0) or 0),
        "completion": completion_stats,
        "removed_skeleton_pixels": int(first_cycle_stats.get("removed_skeleton_pixels", 0) or 0)
        + int(final_cycle_stats.get("removed_skeleton_pixels", 0) or 0),
        "removed_branches": int(first_cycle_stats.get("removed_branches", 0) or 0)
        + int(final_cycle_stats.get("removed_branches", 0) or 0),
        "merged_small_grains": int(size_stats.get("merged_small_grains", 0) or 0),
        "size_filter": size_stats,
        "final_cycle_skeleton_pixels": int(final_cycle_stats.get("cycle_skeleton_pixels", 0) or 0),
        # Tarjan bridge removal is the topological source of truth. A second
        # pixel skeletonization may create a few apparent endpoints at thick
        # diagonal junctions even though every retained graph edge is cyclic.
        "endpoints": int(final_cycle_stats.get("endpoints", 0) or 0),
        "pixel_skeleton_endpoint_artifacts": endpoint_count,
    }
    return final_mask, stats


def _select_supported_boundaries(
    probability: np.ndarray,
    roi: np.ndarray,
    perimeter: np.ndarray,
    *,
    strong_threshold: float,
    weak_threshold: float,
) -> tuple[np.ndarray, dict]:
    strong = (probability >= strong_threshold) & roi
    weak = (probability >= weak_threshold) & roi
    weak |= strong
    count, labels, component_stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    if count > 1 and np.any(strong):
        strong_labels = labels[strong]
        strong_counts = np.bincount(strong_labels, minlength=count)
        # A component needs more than a single strong speck; this rejects
        # isolated ECPN noise without imposing a grain-shape prior.
        keep = strong_counts >= 3
        keep[component_stats[:, cv2.CC_STAT_AREA] < 9] = False
        keep[0] = False
    selected = np.where(keep[labels], 255, 0).astype(np.uint8)
    selected[perimeter > 0] = 255
    selected[~roi] = 0
    return selected, {
        "strong_pixels": int(np.count_nonzero(strong)),
        "hysteresis_pixels": int(np.count_nonzero(selected & (perimeter == 0))),
        "discarded_weak_pixels": int(np.count_nonzero(weak & (selected == 0))),
    }


def _normalize_probability(probability_map: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability_map)
    if probability.ndim == 3:
        probability = probability.mean(axis=2)
    if probability.ndim != 2:
        raise ValueError("ECPN probability map must be two-dimensional")
    if np.issubdtype(probability.dtype, np.integer):
        probability = probability.astype(np.float32) / float(np.iinfo(probability.dtype).max)
    else:
        probability = probability.astype(np.float32, copy=True)
        finite = probability[np.isfinite(probability)]
        if finite.size and float(finite.max()) > 1.0:
            probability /= 255.0
    return np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _normalize_roi(roi_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if roi_mask is None:
        return np.ones(shape, bool)
    roi = np.asarray(roi_mask)
    if roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if roi.shape != shape:
        raise ValueError("ROI mask shape does not match ECPN probability map")
    return roi > 0


def _normalize_perimeter(perimeter_mask: np.ndarray | None, roi: np.ndarray) -> np.ndarray:
    # Reconstruct a mathematically closed inner ROI contour as the baseline.
    # Saved perimeter artifacts from old analyses may omit pixels where the ROI
    # touches an image edge; adding those pixels prevents false open endpoints.
    padded = cv2.copyMakeBorder(roi.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(
        padded,
        np.ones((3, 3), np.uint8),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )[1:-1, 1:-1]
    closed_perimeter = roi & (eroded == 0)
    if perimeter_mask is not None:
        perimeter = np.asarray(perimeter_mask)
        if perimeter.ndim == 3:
            perimeter = cv2.cvtColor(perimeter, cv2.COLOR_BGR2GRAY)
        if perimeter.shape != roi.shape:
            raise ValueError("ROI perimeter shape does not match ECPN probability map")
        closed_perimeter |= (perimeter > 0) & roi
    return np.where(closed_perimeter, 255, 0).astype(np.uint8)


def _thicken_skeleton(skeleton: np.ndarray, thickness_parameter: int) -> np.ndarray:
    if thickness_parameter <= 1:
        return np.where(skeleton > 0, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate(np.where(skeleton > 0, 255, 0).astype(np.uint8), kernel, iterations=thickness_parameter - 1)


def _endpoint_count(skeleton: np.ndarray) -> int:
    if not np.any(skeleton):
        return 0
    neighbors = cv2.filter2D(skeleton, cv2.CV_16U, np.ones((3, 3), np.uint8)) - skeleton
    return int(np.count_nonzero((skeleton > 0) & (neighbors == 1)))
