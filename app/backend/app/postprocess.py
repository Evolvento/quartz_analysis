from __future__ import annotations

import cv2
import numpy as np
from .image_ops import skeletonize
from .probability_completion import complete_boundary_lines_probability


COMPLETION_METHODS = [
    {
        "id": "none",
        "label": "Без достраивания",
        "description": "Только заливка мелких зерен, утоньшение и удаление трещин.",
    },
    {
        "id": "close",
        "label": "Мягкое замыкание",
        "description": "Закрывает небольшие разрывы компактным морфологическим ядром.",
    },
    {
        "id": "directional",
        "label": "Направленное",
        "description": "Достраивает разрывы линейными ядрами по направлениям с шагом 15 градусов.",
    },
    {
        "id": "combined",
        "label": "Комбинированное",
        "description": "Сначала направленно достраивает линии, потом мягко закрывает остаточные разрывы.",
    },
]


def get_completion_methods() -> list[dict]:
    return [method.copy() for method in COMPLETION_METHODS]


def remove_cracks(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    preserve_mask: np.ndarray | None = None,
    color_threshold: float = 5.0,
    majority: float = 0.90,
) -> tuple[np.ndarray, dict]:
    binary = _white_foreground_mask(mask)
    preserve = _white_foreground_mask(preserve_mask) if preserve_mask is not None else np.zeros_like(binary)
    if image_bgr.shape[:2] != binary.shape:
        image_bgr = cv2.resize(image_bgr, (binary.shape[1], binary.shape[0]), interpolation=cv2.INTER_AREA)
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    region_boundaries = _region_boundaries_for_labels(binary)
    interiors = np.where(region_boundaries > 0, 0, 255).astype(np.uint8)
    labels_count, label_ids, stats, _ = cv2.connectedComponentsWithStats(interiors, 8)
    dominant_colors = _dominant_grain_lab_colors(image_lab, label_ids, labels_count)
    pair_boundaries = _adjacent_grain_boundary_pixels(binary, label_ids)

    erase_mask = np.zeros_like(binary)
    color_deltas: list[float] = []
    removed_pairs: list[tuple[int, int, float]] = []
    candidate_pairs = 0
    protected_pixels = 0

    for pair, points in pair_boundaries.items():
        left_id, right_id = pair
        left_color = dominant_colors.get(left_id)
        right_color = dominant_colors.get(right_id)
        if left_color is None or right_color is None:
            continue

        candidate_pairs += 1
        delta = float(np.linalg.norm(left_color - right_color))
        color_deltas.append(delta)
        if delta > color_threshold:
            continue

        edge_mask = np.zeros_like(binary, dtype=np.uint8)
        for y, x in points:
            edge_mask[y, x] = 255
        edge_mask = cv2.dilate(edge_mask, np.ones((5, 5), np.uint8), iterations=1)
        edge_mask = np.where((edge_mask > 0) & (binary > 0), 255, 0).astype(np.uint8)
        protected = _pair_protected_boundaries(binary, label_ids, pair)
        protected_pixels += int(np.count_nonzero((edge_mask > 0) & (protected > 0)))
        edge_mask[(protected > 0) | (preserve > 0)] = 0
        if np.count_nonzero(edge_mask & binary) == 0:
            continue

        erase_mask[edge_mask > 0] = 255
        removed_pairs.append((left_id, right_id, delta))

    cleaned = binary.copy()
    removed_pixels = int(np.count_nonzero((erase_mask > 0) & (cleaned > 0)))
    cleaned[erase_mask > 0] = 0
    cleaned[preserve > 0] = 255
    stats_out = {
        "enabled": True,
        "method": "adjacent_grain_dominant_color",
        "removed_crack_components": len(removed_pairs),
        "removed_crack_pixels": removed_pixels,
        "protected_junction_pixels": int(protected_pixels),
        "preserved_small_grain_pixels": int(np.count_nonzero(preserve)),
        "crack_candidate_pixels": int(sum(len(points) for points in pair_boundaries.values())),
        "grain_regions": int(max(0, labels_count - 1)),
        "adjacent_pairs": int(len(pair_boundaries)),
        "color_pairs_analyzed": int(candidate_pairs),
        "color_threshold": float(color_threshold),
        "majority": float(majority),
        "min_side_color_delta": float(min(color_deltas, default=0.0)),
        "mean_side_color_delta": float(np.mean(color_deltas)) if color_deltas else 0.0,
    }
    return cleaned, stats_out


def _region_boundaries_for_labels(binary: np.ndarray) -> np.ndarray:
    if np.mean(binary > 0) < 0.08:
        region_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        region_boundaries = cv2.dilate(binary, region_kernel, iterations=1)
        region_boundaries = cv2.morphologyEx(region_boundaries, cv2.MORPH_CLOSE, region_kernel, iterations=1)
        return region_boundaries
    return binary


def _dominant_grain_lab_colors(
    image_lab: np.ndarray,
    label_ids: np.ndarray,
    labels_count: int,
    bin_size: float = 4.0,
) -> dict[int, np.ndarray]:
    colors: dict[int, np.ndarray] = {}
    erode_kernel = np.ones((3, 3), dtype=np.uint8)

    for label_id in range(1, labels_count):
        region = (label_ids == label_id).astype(np.uint8)
        if np.count_nonzero(region) == 0:
            continue

        core = cv2.erode(region, erode_kernel, iterations=1) > 0
        pixels_mask = core if np.count_nonzero(core) >= 20 else region > 0
        pixels = image_lab[pixels_mask]
        if pixels.size == 0:
            continue

        quantized = np.floor(pixels / bin_size).astype(np.int16)
        bins, counts = np.unique(quantized, axis=0, return_counts=True)
        dominant_bin = bins[int(np.argmax(counts))]
        dominant_pixels = pixels[np.all(quantized == dominant_bin, axis=1)]
        if dominant_pixels.size == 0:
            colors[label_id] = np.median(pixels, axis=0)
        else:
            colors[label_id] = np.median(dominant_pixels, axis=0)

    return colors


def _adjacent_grain_boundary_pixels(
    boundary: np.ndarray,
    label_ids: np.ndarray,
    radius: int = 5,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    pairs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    height, width = boundary.shape
    ys, xs = np.where(boundary > 0)

    for y, x in zip(ys.tolist(), xs.tolist()):
        nearby = label_ids[max(0, y - radius) : min(height, y + radius + 1), max(0, x - radius) : min(width, x + radius + 1)]
        ids = sorted(int(value) for value in np.unique(nearby) if int(value) > 0)
        if len(ids) < 2:
            continue
        for left_idx in range(len(ids)):
            for right_idx in range(left_idx + 1, len(ids)):
                pair = (ids[left_idx], ids[right_idx])
                pairs.setdefault(pair, []).append((int(y), int(x)))

    return pairs


def _pair_protected_boundaries(
    boundary: np.ndarray,
    label_ids: np.ndarray,
    pair: tuple[int, int],
) -> np.ndarray:
    pair_arr = np.array(pair, dtype=np.int32)
    unselected_regions = ((label_ids > 0) & ~np.isin(label_ids, pair_arr)).astype(np.uint8)
    protected = np.zeros_like(boundary)
    if np.count_nonzero(unselected_regions) > 0:
        contact_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        unselected_contact = cv2.dilate(unselected_regions, contact_kernel, iterations=1)
        protected = np.where((boundary > 0) & (unselected_contact > 0), 255, 0).astype(np.uint8)

    pair_contact = np.zeros(boundary.shape, dtype=np.uint8)
    junction_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for label_id in pair:
        pair_contact = np.maximum(
            pair_contact,
            cv2.dilate((label_ids == label_id).astype(np.uint8), junction_kernel, iterations=1),
        )
    junction_zone = np.where((protected > 0) & (pair_contact > 0), 255, 0).astype(np.uint8)
    if np.count_nonzero(junction_zone) > 0:
        junction_zone = cv2.dilate(junction_zone, np.ones((3, 3), np.uint8), iterations=1)
        protected = np.where(((protected > 0) | ((junction_zone > 0) & (boundary > 0))), 255, 0).astype(np.uint8)

    return protected


def prune_dangling_branches(
    mask: np.ndarray,
    max_branch_length: int = 10000,
    thickness_px: int = 2,
    skeleton_method: str = "zhang_suen",
) -> tuple[np.ndarray, dict]:
    """Keep exactly the skeleton edges that belong to closed cycles."""
    binary = _white_foreground_mask(mask)
    skeleton = skeletonize(binary > 0, method=skeleton_method).astype(np.uint8)
    kept, graph_stats = _cycle_only_skeleton(skeleton)
    result = _thicken_boundaries((kept * 255).astype(np.uint8), thickness_px)
    removed = int(np.count_nonzero(skeleton) - np.count_nonzero(kept))
    return result, {
        "enabled": True,
        "method": "cycle_edges_without_bridges",
        "removed_branches": int(graph_stats["bridges"]),
        "removed_skeleton_pixels": removed,
        "cycle_skeleton_pixels": int(np.count_nonzero(kept)),
        "graph_edges": int(graph_stats["edges"]),
        "bridge_edges": int(graph_stats["bridges"]),
        "endpoints": 0,
        "iterations": 1,
        "max_branch_length": int(max_branch_length),
        "skeleton_method": skeleton_method,
    }


def _cycle_only_skeleton(skeleton: np.ndarray) -> tuple[np.ndarray, dict]:
    points = [tuple(map(int, point)) for point in np.argwhere(skeleton > 0)]
    index_by_point = {point: index for index, point in enumerate(points)}
    adjacency: list[list[int]] = [[] for _ in points]
    edges: list[tuple[int, int]] = []
    for index, (y, x) in enumerate(points):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            other_point = (y + dy, x + dx)
            other = index_by_point.get(other_point)
            if other is None:
                continue
            if dy and dx and ((y, x + dx) in index_by_point or (y + dy, x) in index_by_point):
                continue
            edge_id = len(edges)
            edges.append((index, other))
            adjacency[index].append(edge_id)
            adjacency[other].append(edge_id)

    discovery = [-1] * len(points)
    low = [0] * len(points)
    parent_edge = [-1] * len(points)
    bridges: set[int] = set()
    clock = 0
    for root in range(len(points)):
        if discovery[root] != -1:
            continue
        discovery[root] = low[root] = clock
        clock += 1
        stack: list[tuple[int, int]] = [(root, 0)]
        while stack:
            vertex, cursor = stack[-1]
            if cursor < len(adjacency[vertex]):
                edge_id = adjacency[vertex][cursor]
                stack[-1] = (vertex, cursor + 1)
                if edge_id == parent_edge[vertex]:
                    continue
                left, right = edges[edge_id]
                neighbor = right if left == vertex else left
                if discovery[neighbor] == -1:
                    parent_edge[neighbor] = edge_id
                    discovery[neighbor] = low[neighbor] = clock
                    clock += 1
                    stack.append((neighbor, 0))
                else:
                    low[vertex] = min(low[vertex], discovery[neighbor])
            else:
                stack.pop()
                edge_id = parent_edge[vertex]
                if edge_id >= 0:
                    left, right = edges[edge_id]
                    parent = right if left == vertex else left
                    low[parent] = min(low[parent], low[vertex])
                    if low[vertex] > discovery[parent]:
                        bridges.add(edge_id)

    kept = np.zeros_like(skeleton, np.uint8)
    for edge_id, (left, right) in enumerate(edges):
        if edge_id not in bridges:
            kept[points[left]] = 1
            kept[points[right]] = 1
    return kept, {"edges": len(edges), "bridges": len(bridges)}


def thin_continuous_boundaries(
    mask: np.ndarray,
    preserve_mask: np.ndarray | None = None,
    thickness_px: int = 2,
    skeleton_method: str = "zhang_suen",
    cleanup_min_area: int = 0,
) -> tuple[np.ndarray, dict]:
    binary = _white_foreground_mask(mask)
    explicit_preserve = _white_foreground_mask(preserve_mask) if preserve_mask is not None else np.zeros_like(binary)
    dense_preserve = _dense_filled_regions(binary)
    preserve = np.maximum(explicit_preserve, dense_preserve)
    line_mask = binary.copy()
    line_mask[preserve > 0] = 0
    if cleanup_min_area > 1:
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats((line_mask > 0).astype(np.uint8), 8)
        cleaned = np.zeros_like(line_mask)
        for label_id in range(1, component_count):
            if int(stats[label_id, cv2.CC_STAT_AREA]) >= int(cleanup_min_area):
                cleaned[labels == label_id] = 255
        line_mask = cleaned

    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    closed = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
    closed = cv2.dilate(closed, bridge_kernel, iterations=1)
    skeleton = _stabilized_skeleton(closed, bridge_kernel, iterations=1, method=skeleton_method)
    thinned = _thicken_boundaries(skeleton, thickness_px)
    thinned[preserve > 0] = 255

    stats = {
        "boundary_pixels_before_thinning": int(np.count_nonzero(binary)),
        "boundary_pixels_after_thinning": int(np.count_nonzero(thinned)),
        "preserved_small_grain_pixels": int(np.count_nonzero(preserve)),
        "preserved_dense_pixels": int(np.count_nonzero(dense_preserve)),
        "thickness_px": int(thickness_px),
        "skeleton_method": skeleton_method,
        "cleanup_min_area": int(cleanup_min_area),
    }
    return thinned, stats


def complete_boundary_lines(
    mask: np.ndarray,
    method: str = "none",
    preserve_mask: np.ndarray | None = None,
    thickness_px: int = 2,
    directional_length: int = 13,
    endpoint_bridge_distance: int = 32,
    soft_close_max_size: int = 17,
) -> tuple[np.ndarray, dict]:
    """Add straight endpoint bridges without changing existing boundaries."""
    original = _white_foreground_mask(mask)
    preserve = _white_foreground_mask(preserve_mask) if preserve_mask is not None else np.zeros_like(original)
    if method == "none" or endpoint_bridge_distance <= 0:
        completed = np.maximum(original, preserve)
        return completed, _completion_stats(original, completed, method, 0, 0, endpoint_bridge_distance, thickness_px)

    skeleton = skeletonize(original > 0).astype(np.uint8) * 255
    endpoints = _find_endpoints(skeleton)
    trace_length = max(5, int(directional_length))
    directions = {point: _endpoint_outward_direction(skeleton, point, trace_length) for point in endpoints}
    candidates: list[tuple[float, int, int]] = []
    max_distance = float(endpoint_bridge_distance)
    for left_index, left in enumerate(endpoints):
        for right_index in range(left_index + 1, len(endpoints)):
            right = endpoints[right_index]
            delta = np.array([right[0] - left[0], right[1] - left[1]], dtype=np.float32)
            distance = float(np.linalg.norm(delta))
            if distance < 2.0 or distance > max_distance:
                continue
            unit = delta / distance
            left_alignment = float(np.dot(directions[left], unit))
            right_alignment = float(np.dot(directions[right], -unit))
            if min(left_alignment, right_alignment) < 0.30:
                continue
            score = distance + 12.0 * ((1.0 - left_alignment) + (1.0 - right_alignment))
            candidates.append((score, left_index, right_index))

    bridge_mask = np.zeros_like(original)
    used: set[int] = set()
    bridge_count = 0
    for _score, left_index, right_index in sorted(candidates):
        if left_index in used or right_index in used:
            continue
        left, right = endpoints[left_index], endpoints[right_index]
        candidate_line = np.zeros_like(original)
        cv2.line(candidate_line, (left[1], left[0]), (right[1], right[0]), 255, max(1, int(thickness_px)), cv2.LINE_8)
        interior = candidate_line.copy()
        endpoint_radius = max(2, int(thickness_px) + 1)
        cv2.circle(interior, (left[1], left[0]), endpoint_radius, 0, -1)
        cv2.circle(interior, (right[1], right[0]), endpoint_radius, 0, -1)
        if np.count_nonzero((interior > 0) & (original > 0)):
            continue
        bridge_mask = np.maximum(bridge_mask, candidate_line)
        used.update((left_index, right_index))
        bridge_count += 1

    completed = np.maximum(original, bridge_mask)
    completed[preserve > 0] = 255
    added_pixels = int(np.count_nonzero((completed > 0) & (original == 0)))
    return completed, _completion_stats(
        original, completed, "straight_endpoint_bridges", bridge_count, added_pixels,
        endpoint_bridge_distance, thickness_px,
    )



def _find_endpoints(skeleton: np.ndarray) -> list[tuple[int, int]]:
    binary = (skeleton > 0).astype(np.uint8)
    neighbor_count = cv2.filter2D(binary, cv2.CV_16U, np.ones((3, 3), dtype=np.uint8))
    degree = neighbor_count - binary.astype(np.uint16)
    points = np.argwhere((binary > 0) & (degree == 1))
    return [(int(y), int(x)) for y, x in points]


def _endpoint_outward_direction(skeleton: np.ndarray, endpoint: tuple[int, int], trace_length: int) -> np.ndarray:
    height, width = skeleton.shape
    path = [endpoint]
    previous = None
    current = endpoint
    for _ in range(max(2, trace_length)):
        neighbors = [point for point in _skeleton_neighbors(skeleton, current, height, width) if point != previous]
        if not neighbors:
            break
        next_point = max(neighbors, key=lambda point: (point[0] - endpoint[0]) ** 2 + (point[1] - endpoint[1]) ** 2)
        previous, current = current, next_point
        path.append(current)
        if len(neighbors) > 1:
            break
    anchor = path[min(len(path) - 1, max(1, trace_length // 2))]
    vector = np.array([endpoint[0] - anchor[0], endpoint[1] - anchor[1]], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.zeros(2, np.float32)


def _completion_stats(
    original: np.ndarray,
    completed: np.ndarray,
    method: str,
    bridges: int,
    added_pixels: int,
    max_distance: int,
    thickness_px: int,
) -> dict:
    return {
        "method": method,
        "boundary_pixels_before_completion": int(np.count_nonzero(original)),
        "boundary_pixels_after_completion": int(np.count_nonzero(completed)),
        "bridges_added": int(bridges),
        "added_pixels": int(added_pixels),
        "changed_existing_pixels": int(np.count_nonzero((original > 0) & (completed == 0))),
        "endpoint_bridge_distance": int(max_distance),
        "thickness_px": int(thickness_px),
    }


def _dense_filled_regions(binary: np.ndarray) -> np.ndarray:
    distance = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 3)
    core = np.where(distance >= 2.8, 255, 0).astype(np.uint8)
    if np.count_nonzero(core) == 0:
        return np.zeros_like(binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dense = cv2.dilate(core, kernel, iterations=1)
    dense = cv2.morphologyEx(dense, cv2.MORPH_CLOSE, kernel, iterations=1)
    dense = np.where((dense > 0) & (binary > 0), 255, 0).astype(np.uint8)

    # Preserve only compact filled islands. Thick ECPN boundary networks also
    # have a distance-transform core, but protecting a large elongated network
    # prevents thinning almost completely.
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats((dense > 0).astype(np.uint8), 8)
    protected = np.zeros_like(binary)
    max_area = max(64, int(binary.size * 0.002))
    for label_id in range(1, component_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        width = int(stats[label_id, cv2.CC_STAT_WIDTH])
        height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        box_area = max(1, width * height)
        compactness = area / box_area
        if area <= max_area and compactness >= 0.28:
            protected[labels == label_id] = 255
    return protected


def _trace_dangling_branch(
    skeleton: np.ndarray,
    degree: np.ndarray,
    endpoint: tuple[int, int],
    max_steps: int,
) -> list[tuple[int, int]]:
    height, width = skeleton.shape
    path = [endpoint]
    previous: tuple[int, int] | None = None
    current = endpoint

    for _ in range(max_steps):
        neighbors = [
            point
            for point in _skeleton_neighbors(skeleton, current, height, width)
            if point != previous
        ]
        if not neighbors:
            break

        if previous is not None and degree[current] >= 3:
            break
        if _is_image_border_point(current, skeleton.shape) and current != endpoint:
            break
        if len(neighbors) > 1:
            break

        previous = current
        current = neighbors[0]
        path.append(current)

        if degree[current] >= 3 or _is_image_border_point(current, skeleton.shape):
            break

    return path


def _is_image_border_point(point: tuple[int, int], shape: tuple[int, int]) -> bool:
    y, x = point
    height, width = shape
    return y <= 1 or x <= 1 or y >= height - 2 or x >= width - 2


def _trace_skeleton_edges(skeleton: np.ndarray, nodes: np.ndarray) -> list[list[tuple[int, int]]]:
    height, width = skeleton.shape
    visited_segments: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    edges: list[list[tuple[int, int]]] = []

    for y, x in np.argwhere(nodes & (skeleton > 0)):
        start = (int(y), int(x))
        for neighbor in _skeleton_neighbors(skeleton, start, height, width):
            segment = _segment_key(start, neighbor)
            if segment in visited_segments:
                continue

            path = [start, neighbor]
            visited_segments.add(segment)
            previous = start
            current = neighbor

            while not nodes[current]:
                neighbors = [
                    point
                    for point in _skeleton_neighbors(skeleton, current, height, width)
                    if point != previous
                ]
                if len(neighbors) != 1:
                    break

                next_point = neighbors[0]
                segment = _segment_key(current, next_point)
                if segment in visited_segments:
                    break

                visited_segments.add(segment)
                path.append(next_point)
                previous = current
                current = next_point

            if len(path) >= 2:
                edges.append(path)

    return edges


def _skeleton_neighbors(
    skeleton: np.ndarray,
    point: tuple[int, int],
    height: int,
    width: int,
) -> list[tuple[int, int]]:
    y, x = point
    neighbors: list[tuple[int, int]] = []
    for yy in range(max(0, y - 1), min(height, y + 2)):
        for xx in range(max(0, x - 1), min(width, x + 2)):
            if yy == y and xx == x:
                continue
            if skeleton[yy, xx] > 0:
                neighbors.append((int(yy), int(xx)))
    return neighbors


def _segment_key(
    a: tuple[int, int],
    b: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def _edge_side_color_profile(
    image_lab: np.ndarray,
    boundary: np.ndarray,
    path: list[tuple[int, int]],
    color_threshold: float,
) -> dict:
    trim = max(1, min(5, len(path) // 6))
    usable = range(trim, max(trim, len(path) - trim))
    stride = max(1, len(path) // 90)
    left_samples: list[np.ndarray] = []
    right_samples: list[np.ndarray] = []
    point_deltas: list[float] = []

    for index in list(usable)[::stride]:
        before = path[max(0, index - 2)]
        after = path[min(len(path) - 1, index + 2)]
        dy = float(after[0] - before[0])
        dx = float(after[1] - before[1])
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            continue

        normal = np.array([-dy / length, dx / length], dtype=np.float32)
        point = np.array([path[index][1], path[index][0]], dtype=np.float32)
        left = _sample_side_lab(image_lab, boundary, point, normal)
        right = _sample_side_lab(image_lab, boundary, point, -normal)
        if left is None or right is None:
            continue

        left_samples.append(left)
        right_samples.append(right)
        point_deltas.append(float(np.linalg.norm(left - right)))

    samples = len(point_deltas)
    if samples == 0:
        return {
            "similar_ratio": 0.0,
            "samples": 0,
            "median_delta": 0.0,
            "p90_delta": 0.0,
        }

    left_dominant = np.median(np.stack(left_samples, axis=0), axis=0)
    right_dominant = np.median(np.stack(right_samples, axis=0), axis=0)
    point_deltas_arr = np.array(point_deltas, dtype=np.float32)
    return {
        "similar_ratio": float(np.mean(point_deltas_arr <= color_threshold)),
        "samples": int(samples),
        "median_delta": float(np.linalg.norm(left_dominant - right_dominant)),
        "p90_delta": float(np.percentile(point_deltas_arr, 90)),
    }


def _sample_side_lab(
    image_lab: np.ndarray,
    boundary: np.ndarray,
    point: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray | None:
    height, width = boundary.shape
    for distance in (4, 7, 10, 14, 18):
        x = int(round(float(point[0] + normal[0] * distance)))
        y = int(round(float(point[1] + normal[1] * distance)))
        if x < 1 or y < 1 or x >= width - 1 or y >= height - 1:
            continue

        patch_boundary = boundary[y - 1 : y + 2, x - 1 : x + 2] == 0
        if np.count_nonzero(patch_boundary) < 3:
            continue

        patch_lab = image_lab[y - 1 : y + 2, x - 1 : x + 2]
        return patch_lab[patch_boundary].mean(axis=0)

    return None


def _trace_branch_to_junction(
    skeleton: np.ndarray,
    junctions: np.ndarray,
    endpoint: tuple[int, int],
    max_steps: int,
) -> list[tuple[int, int]]:
    path = [endpoint]
    previous: tuple[int, int] | None = None
    current = endpoint
    height, width = skeleton.shape

    for _ in range(max_steps):
        y, x = current
        neighbors: list[tuple[int, int]] = []
        for yy in range(max(0, y - 1), min(height, y + 2)):
            for xx in range(max(0, x - 1), min(width, x + 2)):
                point = (int(yy), int(xx))
                if point == current or point == previous:
                    continue
                if skeleton[yy, xx] > 0:
                    neighbors.append(point)

        if not neighbors:
            break
        if len(neighbors) > 1:
            break

        previous = current
        current = neighbors[0]
        path.append(current)
        if junctions[current]:
            return path

    return path


def _directional_kernels(length: int) -> list[np.ndarray]:
    length = max(5, int(length) | 1)
    kernels: list[np.ndarray] = []
    center = length // 2
    radius = center
    seen: set[bytes] = set()

    for angle_deg in range(0, 180, 15):
        radians = np.deg2rad(float(angle_deg))
        dx = int(round(np.cos(radians) * radius))
        dy = int(round(np.sin(radians) * radius))
        kernel = np.zeros((length, length), dtype=np.uint8)
        cv2.line(
            kernel,
            (center - dx, center - dy),
            (center + dx, center + dy),
            1,
            thickness=1,
        )
        key = kernel.tobytes()
        if key in seen:
            continue
        seen.add(key)
        kernels.append(kernel)
    return kernels


def _stabilized_skeleton(
    mask: np.ndarray,
    bridge_kernel: np.ndarray,
    iterations: int,
    method: str = "zhang_suen",
) -> np.ndarray:
    skeleton = skeletonize(mask > 0, method=method).astype(np.uint8) * 255
    for _ in range(iterations):
        bridged = cv2.morphologyEx(skeleton, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
        skeleton = skeletonize(bridged > 0, method=method).astype(np.uint8) * 255
    return skeleton


def _thicken_boundaries(mask: np.ndarray, thickness_px: int) -> np.ndarray:
    if thickness_px <= 1:
        return mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    iterations = max(1, int(thickness_px) - 1)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=iterations)


def _white_foreground_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)
