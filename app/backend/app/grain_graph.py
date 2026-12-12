from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.uint8)

    def find(self, value: int) -> int:
        root = int(value)
        while int(self.parent[root]) != root:
            root = int(self.parent[root])
        while int(value) != root:
            parent = int(self.parent[value])
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        return True


def build_probability_rag_boundaries(
    probability: np.ndarray,
    roi_mask: np.ndarray,
    *,
    boundary_threshold: float = 0.50,
    merge_threshold: float = 0.48,
    seed_spacing_px: int = 24,
    smooth_sigma: float = 1.4,
    min_region_area_px: int = 36,
    boundary_thickness_px: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build a closed partition and merge technical regions across weak ECPN evidence."""
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 2:
        raise ValueError("probability must be a 2D array")
    probability = np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0)
    probability = np.clip(probability, 0.0, 1.0)
    roi = _binary_roi(roi_mask, probability.shape)
    if not np.any(roi):
        return np.zeros(probability.shape, np.uint8), np.zeros(probability.shape, np.int32), _empty_stats()

    spacing = max(5, min(96, int(seed_spacing_px)))
    sigma = max(0.0, min(8.0, float(smooth_sigma)))
    technical_labels = _technical_watershed(
        probability,
        roi,
        boundary_threshold=max(0.05, min(0.95, float(boundary_threshold))),
        seed_spacing_px=spacing,
        smooth_sigma=sigma,
    )
    technical_count = int(technical_labels.max())
    if technical_count <= 0:
        return np.zeros(probability.shape, np.uint8), np.zeros(probability.shape, np.int32), _empty_stats()

    edges = _rag_edges(technical_labels, probability, roi)
    areas = np.bincount(technical_labels[roi].ravel(), minlength=technical_count + 1).astype(np.int64)
    union_find = _UnionFind(technical_count + 1)
    merged_edges = 0

    # Tiny watershed fragments are technical artifacts. Merge each through its
    # weakest adjacent boundary before applying the user-visible threshold.
    best_neighbor: dict[int, tuple[float, int]] = {}
    for edge in edges:
        for source, target in ((edge["left"], edge["right"]), (edge["right"], edge["left"])):
            candidate = (edge["strength"], target)
            if source not in best_neighbor or candidate < best_neighbor[source]:
                best_neighbor[source] = candidate
    for label_id in range(1, technical_count + 1):
        if int(areas[label_id]) < max(1, int(min_region_area_px)) and label_id in best_neighbor:
            if union_find.union(label_id, best_neighbor[label_id][1]):
                merged_edges += 1

    threshold = max(0.0, min(1.0, float(merge_threshold)))
    for edge in sorted(edges, key=lambda item: (item["strength"], item["left"], item["right"])):
        if edge["strength"] >= threshold:
            continue
        if union_find.union(edge["left"], edge["right"]):
            merged_edges += 1

    merged_labels = _compact_merged_labels(technical_labels, union_find, roi)
    merged_labels = _fill_partition_seams(merged_labels, roi)
    boundary = _labels_to_boundary(merged_labels, roi, boundary_thickness_px)
    final_count = int(merged_labels.max())
    strengths = np.asarray([edge["strength"] for edge in edges], dtype=np.float32)
    stats = {
        "method": "probability_rag_union_find",
        "technical_regions": technical_count,
        "final_regions": final_count,
        "rag_edges": len(edges),
        "merged_edges": int(merged_edges),
        "preserved_edges": int(max(0, len(edges) - merged_edges)),
        "merge_threshold": round(threshold, 4),
        "boundary_threshold": round(float(boundary_threshold), 4),
        "seed_spacing_px": spacing,
        "smooth_sigma": round(sigma, 3),
        "median_edge_strength": round(float(np.median(strengths)), 4) if strengths.size else 0.0,
        "weak_edge_share": round(float(np.mean(strengths < threshold)), 6) if strengths.size else 0.0,
        "roi_pixels": int(np.count_nonzero(roi)),
        "boundary_pixels": int(np.count_nonzero(boundary)),
    }
    return boundary, merged_labels, stats


def _technical_watershed(
    probability: np.ndarray,
    roi: np.ndarray,
    *,
    boundary_threshold: float,
    seed_spacing_px: int,
    smooth_sigma: float,
) -> np.ndarray:
    passable = roi & (probability < boundary_threshold)
    distance = cv2.distanceTransform(passable.astype(np.uint8), cv2.DIST_L2, 5)
    if smooth_sigma > 0:
        distance = cv2.GaussianBlur(distance, (0, 0), smooth_sigma)

    kernel_size = max(3, (2 * seed_spacing_px + 1) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    local_max = cv2.dilate(distance, kernel)
    peak_floor = max(1.5, seed_spacing_px * 0.16)
    peaks = passable & (distance >= local_max - 1e-4) & (distance >= peak_floor)
    peak_count, peak_labels = cv2.connectedComponents(peaks.astype(np.uint8), 8)

    if peak_count <= 1:
        # A uniform or very small ROI still needs one internal seed.
        masked_distance = np.where(roi, distance, -1.0)
        y, x = np.unravel_index(int(np.argmax(masked_distance)), masked_distance.shape)
        peak_labels = np.zeros(probability.shape, np.int32)
        peak_labels[y, x] = 1
        peak_count = 2

    markers = np.zeros(probability.shape, np.int32)
    markers[~roi] = 1
    for peak_id in range(1, peak_count):
        markers[peak_labels == peak_id] = peak_id + 1

    topography = np.clip(probability * 255.0, 0, 255).astype(np.uint8)
    perimeter = roi & ~cv2.erode(roi.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    topography[perimeter] = 255
    image = cv2.cvtColor(topography, cv2.COLOR_GRAY2BGR)
    cv2.watershed(image, markers)

    labels = np.zeros(probability.shape, np.int32)
    inside = roi & (markers > 1)
    labels[inside] = markers[inside] - 1
    return labels


def _rag_edges(labels: np.ndarray, probability: np.ndarray, roi: np.ndarray) -> list[dict]:
    values: dict[tuple[int, int], list[float]] = defaultdict(list)
    seam = roi & (labels == 0)
    height, width = labels.shape
    for y, x in np.argwhere(seam):
        neighbors = set()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = int(y + dy), int(x + dx)
            if 0 <= yy < height and 0 <= xx < width and labels[yy, xx] > 0:
                neighbors.add(int(labels[yy, xx]))
        if len(neighbors) < 2:
            continue
        ordered = sorted(neighbors)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                values[(left, right)].append(float(probability[y, x]))

    edges: list[dict] = []
    for (left, right), samples in values.items():
        sample = np.asarray(samples, dtype=np.float32)
        median = float(np.median(sample))
        upper = float(np.percentile(sample, 80))
        strong_share = float(np.mean(sample >= 0.65))
        strength = 0.55 * median + 0.30 * upper + 0.15 * strong_share
        edges.append(
            {
                "left": int(left),
                "right": int(right),
                "strength": float(np.clip(strength, 0.0, 1.0)),
                "pixels": int(sample.size),
            }
        )
    return edges


def _compact_merged_labels(labels: np.ndarray, union_find: _UnionFind, roi: np.ndarray) -> np.ndarray:
    output = np.zeros(labels.shape, np.int32)
    root_to_label: dict[int, int] = {}
    next_label = 1
    for label_id in range(1, int(labels.max()) + 1):
        root = union_find.find(label_id)
        if root not in root_to_label:
            root_to_label[root] = next_label
            next_label += 1
        output[labels == label_id] = root_to_label[root]
    output[~roi] = 0
    return output


def _fill_partition_seams(labels: np.ndarray, roi: np.ndarray) -> np.ndarray:
    filled = labels.copy()
    pending = roi & (filled == 0)
    for _ in range(4):
        if not np.any(pending):
            break
        updated = filled.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            shifted = np.roll(filled, (dy, dx), axis=(0, 1))
            take = pending & (updated == 0) & (shifted > 0)
            updated[take] = shifted[take]
        filled = updated
        pending = roi & (filled == 0)
    if np.any(pending):
        # This only occurs for unusually thick unknown bands. Assigning the
        # nearest result through repeated dilation keeps a complete partition.
        for _ in range(max(labels.shape)):
            if not np.any(pending):
                break
            dilated = cv2.dilate(filled.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
            take = pending & (dilated > 0)
            filled[take] = dilated[take]
            pending = roi & (filled == 0)
    filled[~roi] = 0
    return filled


def _labels_to_boundary(labels: np.ndarray, roi: np.ndarray, thickness_px: int) -> np.ndarray:
    boundary = np.zeros(labels.shape, np.uint8)
    horizontal = roi[:, 1:] & roi[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    vertical = roi[1:, :] & roi[:-1, :] & (labels[1:, :] != labels[:-1, :])
    boundary[:, 1:][horizontal] = 255
    boundary[:, :-1][horizontal] = 255
    boundary[1:, :][vertical] = 255
    boundary[:-1, :][vertical] = 255

    eroded = cv2.erode(roi.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    boundary[roi & ~eroded] = 255
    thickness = max(1, min(6, int(thickness_px)))
    if thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * thickness - 1, 2 * thickness - 1))
        boundary = cv2.dilate(boundary, kernel, iterations=1)
    boundary[~roi] = 0
    return boundary


def _binary_roi(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    roi = np.asarray(mask)
    if roi.shape != shape:
        roi = cv2.resize(roi.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return roi > 0


def _empty_stats() -> dict:
    return {
        "method": "probability_rag_union_find",
        "technical_regions": 0,
        "final_regions": 0,
        "rag_edges": 0,
        "merged_edges": 0,
        "preserved_edges": 0,
        "merge_threshold": 0.0,
        "boundary_threshold": 0.0,
        "seed_spacing_px": 0,
        "smooth_sigma": 0.0,
        "median_edge_strength": 0.0,
        "weak_edge_share": 0.0,
        "roi_pixels": 0,
        "boundary_pixels": 0,
    }
