from __future__ import annotations

import cv2
import numpy as np


def merge_regions_below_diameter(
    mask: np.ndarray,
    microns_per_pixel: float,
    min_diameter_um: float,
    *,
    roi_mask: np.ndarray | None = None,
    probability_map: np.ndarray | None = None,
    boundary_thickness_px: int = 2,
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Merge undersized closed faces through one adjacent boundary.

    Unlike painting the whole small face white, this removes only a shared
    separator. Existing geometry that still separates two retained faces is
    kept pixel-for-pixel.
    """
    boundary = _binary(mask)
    if microns_per_pixel <= 0:
        raise ValueError("microns_per_pixel must be positive")
    minimum = max(0.0, float(min_diameter_um))
    if minimum <= 0:
        return boundary, _empty_stats(minimum), np.zeros_like(boundary)

    roi = _roi(roi_mask, boundary.shape)
    boundary[~roi] = 0
    thickness = max(1, min(6, int(boundary_thickness_px)))
    eroded = cv2.erode(
        roi.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        iterations=thickness,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    perimeter = roi & ~eroded
    boundary[perimeter] = 255

    interiors = roi & (boundary == 0)
    labels_count, labels, component_stats, _ = cv2.connectedComponentsWithStats(
        interiors.astype(np.uint8), 8
    )
    if labels_count <= 2:
        return boundary, _empty_stats(minimum), np.zeros_like(boundary)

    contact_band = cv2.dilate(
        perimeter.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1
    ).astype(bool)
    edge_labels = {
        int(value) for value in np.unique(labels[contact_band & interiors]) if int(value) > 0
    }
    areas = component_stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    minimum_area_px = float(np.pi * (minimum / (2.0 * microns_per_pixel)) ** 2)
    initial_small = [
        label_id
        for label_id in range(1, labels_count)
        if label_id not in edge_labels and float(areas[label_id]) < minimum_area_px
    ]
    if not initial_small:
        stats = _empty_stats(minimum)
        stats.update(
            {
                "grain_regions_before": int(labels_count - 1 - len(edge_labels)),
                "min_region_area_px": round(minimum_area_px, 3),
            }
        )
        return boundary, stats, np.zeros_like(boundary)

    partition = _fill_boundary_seams(labels, roi, iterations=max(8, thickness * 4))
    probability = _probability(probability_map, boundary.shape)
    edges = _region_edges(partition, boundary > 0, roi, probability, labels_count)

    parent = np.arange(labels_count, dtype=np.int32)
    root_area = areas.astype(np.int64, copy=True)
    root_edge = np.zeros(labels_count, dtype=bool)
    if edge_labels:
        root_edge[np.fromiter(edge_labels, dtype=np.int32)] = True

    def find(value: int) -> int:
        root = int(value)
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[value]) != root:
            previous = int(parent[value])
            parent[value] = root
            value = previous
        return root

    merged_count = 0
    while True:
        roots = {
            find(label_id)
            for label_id in range(1, labels_count)
            if not root_edge[find(label_id)] and float(root_area[find(label_id)]) < minimum_area_px
        }
        if not roots:
            break
        progressed = False
        for source in sorted(roots, key=lambda value: (root_area[value], value)):
            source = find(source)
            if root_edge[source] or float(root_area[source]) >= minimum_area_px:
                continue
            choices: list[tuple[tuple, int]] = []
            for left, right, strength, pixels in edges:
                left_root = find(left)
                right_root = find(right)
                if left_root == right_root:
                    continue
                if left_root == source:
                    target = right_root
                elif right_root == source:
                    target = left_root
                else:
                    continue
                key = (
                    1 if float(root_area[target]) < minimum_area_px and not root_edge[target] else 0,
                    float(strength),
                    -int(pixels),
                    -int(root_area[target]),
                    int(target),
                )
                choices.append((key, target))
            if not choices:
                continue
            target = find(min(choices, key=lambda item: item[0])[1])
            source = find(source)
            if source == target:
                continue
            parent[source] = target
            root_area[target] += root_area[source]
            root_area[source] = 0
            root_edge[target] = bool(root_edge[target] or root_edge[source])
            merged_count += 1
            progressed = True
            break
        if not progressed:
            break

    root_lookup = np.arange(labels_count, dtype=np.int32)
    for label_id in range(1, labels_count):
        root_lookup[label_id] = find(label_id)
    merged_partition = root_lookup[partition]
    transition = _partition_transitions(merged_partition, roi)
    support_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * thickness + 3, 2 * thickness + 3)
    )
    supported = cv2.dilate(transition, support_kernel, iterations=1) > 0
    filtered = np.where((boundary > 0) & supported, 255, 0).astype(np.uint8)
    filtered[perimeter] = 255
    filtered[~roi] = 0
    removed = np.where((boundary > 0) & (filtered == 0), 255, 0).astype(np.uint8)

    remaining_roots = {
        find(label_id)
        for label_id in range(1, labels_count)
        if not root_edge[find(label_id)] and float(root_area[find(label_id)]) < minimum_area_px
    }
    stats = {
        "method": "merge_small_faces_through_weakest_boundary",
        "filled_small_grains": int(merged_count),
        "merged_small_grains": int(merged_count),
        "small_regions_before": int(len(initial_small)),
        "remaining_small_regions": int(len(remaining_roots)),
        "removed_small_boundary_pixels": int(np.count_nonzero(removed)),
        "grain_regions_before": int(labels_count - 1 - len(edge_labels)),
        "rag_edges": int(len(edges)),
        "min_region_area_px": round(minimum_area_px, 3),
        "min_grain_size_um": minimum,
    }
    return filtered, stats, removed


def _binary(mask: np.ndarray) -> np.ndarray:
    current = np.asarray(mask)
    if current.ndim == 3:
        current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    return np.where(current > 0, 255, 0).astype(np.uint8)


def _roi(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    current = np.asarray(mask)
    if current.ndim == 3:
        current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    if current.shape != shape:
        current = cv2.resize(current.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return current > 0


def _probability(value: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if value is None:
        return np.zeros(shape, dtype=np.float32)
    current = np.asarray(value, dtype=np.float32)
    if current.shape != shape:
        current = cv2.resize(current, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.nan_to_num(current, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _fill_boundary_seams(labels: np.ndarray, roi: np.ndarray, *, iterations: int) -> np.ndarray:
    filled = labels.astype(np.int32, copy=True)
    pending = roi & (filled == 0)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iterations):
        if not np.any(pending):
            break
        dilated = cv2.dilate(filled.astype(np.float32), kernel, iterations=1).astype(np.int32)
        take = pending & (dilated > 0)
        if not np.any(take):
            break
        filled[take] = dilated[take]
        pending = roi & (filled == 0)
    filled[~roi] = 0
    return filled


def _region_edges(
    labels: np.ndarray,
    boundary: np.ndarray,
    roi: np.ndarray,
    probability: np.ndarray,
    labels_count: int,
) -> list[tuple[int, int, float, int]]:
    ids: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    pairs = (
        (labels[:, :-1], labels[:, 1:], boundary[:, :-1] | boundary[:, 1:], roi[:, :-1] & roi[:, 1:], probability[:, :-1], probability[:, 1:]),
        (labels[:-1, :], labels[1:, :], boundary[:-1, :] | boundary[1:, :], roi[:-1, :] & roi[1:, :], probability[:-1, :], probability[1:, :]),
    )
    for left, right, on_boundary, inside, left_probability, right_probability in pairs:
        valid = inside & on_boundary & (left > 0) & (right > 0) & (left != right)
        if not np.any(valid):
            continue
        low = np.minimum(left[valid], right[valid]).astype(np.int64)
        high = np.maximum(left[valid], right[valid]).astype(np.int64)
        ids.append(low * int(labels_count) + high)
        weights.append(np.maximum(left_probability[valid], right_probability[valid]).astype(np.float64))
    if not ids:
        return []
    encoded = np.concatenate(ids)
    response = np.concatenate(weights)
    unique, inverse = np.unique(encoded, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=response)
    edges: list[tuple[int, int, float, int]] = []
    for index, pair_id in enumerate(unique):
        left = int(pair_id // labels_count)
        right = int(pair_id % labels_count)
        edges.append((left, right, float(sums[index] / max(1, counts[index])), int(counts[index])))
    return edges


def _partition_transitions(labels: np.ndarray, roi: np.ndarray) -> np.ndarray:
    transition = np.zeros(labels.shape, np.uint8)
    horizontal = roi[:, :-1] & roi[:, 1:] & (labels[:, :-1] > 0) & (labels[:, 1:] > 0) & (labels[:, :-1] != labels[:, 1:])
    vertical = roi[:-1, :] & roi[1:, :] & (labels[:-1, :] > 0) & (labels[1:, :] > 0) & (labels[:-1, :] != labels[1:, :])
    transition[:, :-1][horizontal] = 255
    transition[:, 1:][horizontal] = 255
    transition[:-1, :][vertical] = 255
    transition[1:, :][vertical] = 255
    return transition


def _empty_stats(minimum: float) -> dict:
    return {
        "method": "merge_small_faces_through_weakest_boundary",
        "filled_small_grains": 0,
        "merged_small_grains": 0,
        "small_regions_before": 0,
        "remaining_small_regions": 0,
        "removed_small_boundary_pixels": 0,
        "grain_regions_before": 0,
        "rag_edges": 0,
        "min_region_area_px": 0.0,
        "min_grain_size_um": float(minimum),
    }
