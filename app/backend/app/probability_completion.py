from __future__ import annotations

from dataclasses import dataclass
import heapq

import cv2
import numpy as np

from .image_ops import skeletonize


_MOVES: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)
_MOVE_LENGTHS = (1.0, 2.0**0.5, 1.0, 2.0**0.5, 1.0, 2.0**0.5, 1.0, 2.0**0.5)
_MOVE_DOTS = tuple(
    tuple(
        (left[0] * right[0] + left[1] * right[1])
        / (_MOVE_LENGTHS[left_index] * _MOVE_LENGTHS[right_index])
        for right_index, right in enumerate(_MOVES)
    )
    for left_index, left in enumerate(_MOVES)
)


@dataclass(frozen=True)
class _Candidate:
    kind: str
    start_index: int
    target_index: int | None
    target: tuple[int, int]
    distance: float
    geometric_score: float


@dataclass
class _PathProposal:
    candidate: _Candidate
    path: list[tuple[int, int]]
    score: float
    mean_probability: float
    path_length: float


def complete_boundary_lines_probability(
    mask: np.ndarray,
    probability_map: np.ndarray,
    preserve_mask: np.ndarray | None = None,
    *,
    thickness_px: int = 2,
    strong_threshold: float = 0.70,
    weak_threshold: float = 0.30,
    max_path_distance: int = 64,
    directional_length: int = 13,
    min_endpoint_alignment: float = 0.0,
    min_path_mean_probability: float = 0.20,
    probability_cost_weight: float = 1.0,
    length_cost_weight: float = 0.08,
    turn_penalty: float = 0.35,
    max_path_stretch: float = 2.0,
    search_margin: int = 16,
    allow_endpoint_to_segment: bool = True,
    max_candidates_per_endpoint: int = 5,
    max_candidate_paths: int = 512,
    max_search_nodes: int = 60000,
) -> tuple[np.ndarray, dict]:
    """Complete ECPN boundaries using their full-valued response map.

    The input mask is never rewritten: the result is the union of the original
    mask and accepted geodesic paths. Weak ECPN pixels only guide path costs;
    they are never copied wholesale into the result. Paths are searched locally
    with an orientation-aware A* and cannot pass through existing boundaries.

    ``probability_map`` is the ECPN sigmoid response in ``[0, 1]``.  ``uint8``
    maps are accepted as a compact on-disk representation and divided by 255.
    The values are response strengths, not statistically calibrated confidence.
    """
    original = _binary_mask(mask)
    preserve = _binary_mask(preserve_mask) if preserve_mask is not None else np.zeros_like(original)
    probability = _normalize_probability_map(probability_map, original.shape)

    strong_threshold = float(np.clip(strong_threshold, 0.0, 1.0))
    weak_threshold = float(np.clip(weak_threshold, 0.0, strong_threshold))
    min_path_mean_probability = float(np.clip(min_path_mean_probability, 0.0, 1.0))
    max_path_distance = max(0, int(max_path_distance))
    thickness_px = max(1, int(thickness_px))

    supported = _hysteresis_boundaries(probability, original, strong_threshold, weak_threshold)
    guide_pixels = int(np.count_nonzero((supported > 0) & (original == 0) & (preserve == 0)))
    # Keep the weak response as an A* guide only. Restoring it after pruning
    # would create new branches and endpoints before completion even starts.
    analysis_mask = np.maximum(original, preserve)
    hysteresis_added = 0
    preserve_added = int(np.count_nonzero((preserve > 0) & (original == 0)))

    if max_path_distance < 2:
        completed = np.maximum(original, analysis_mask)
        return completed, _probability_completion_stats(
            original,
            completed,
            strong_threshold=strong_threshold,
            weak_threshold=weak_threshold,
            hysteresis_added=hysteresis_added,
            hysteresis_guide_pixels=guide_pixels,
            preserve_added_pixels=preserve_added,
            endpoints=0,
            candidates=0,
            searched=0,
            accepted=[],
            rejected_low_probability=0,
            rejected_crossing=0,
            rejected_no_path=0,
            max_path_distance=max_path_distance,
            thickness_px=thickness_px,
        )

    skeleton = skeletonize(analysis_mask > 0).astype(np.uint8) * 255
    endpoints = _find_endpoints(skeleton)
    trace_length = max(5, int(directional_length))
    directions = [_endpoint_outward_direction(skeleton, point, trace_length) for point in endpoints]
    candidates = _generate_candidates(
        skeleton,
        endpoints,
        directions,
        max_distance=max_path_distance,
        min_alignment=float(np.clip(min_endpoint_alignment, -1.0, 1.0)),
        allow_endpoint_to_segment=bool(allow_endpoint_to_segment),
        max_per_endpoint=max(1, int(max_candidates_per_endpoint)),
    )
    candidates = sorted(
        candidates,
        key=lambda item: (
            item.geometric_score,
            item.kind,
            item.start_index,
            item.target_index if item.target_index is not None else -1,
            item.target,
        ),
    )[: max(0, int(max_candidate_paths))]

    forbidden = cv2.dilate(
        (analysis_mask > 0).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    ) > 0
    proposals: list[_PathProposal] = []
    rejected_low_probability = 0
    rejected_no_path = 0
    astar_searches = 0
    corridor_radius = max(4, int(search_margin))
    for candidate in candidates:
        start = endpoints[candidate.start_index]
        target_direction = (
            directions[candidate.target_index]
            if candidate.kind == "endpoint_endpoint" and candidate.target_index is not None
            else None
        )
        response_upper_bound = _corridor_response_upper_bound(
            probability,
            start,
            candidate.target,
            radius=corridor_radius,
        )
        if response_upper_bound + 1e-6 < 0.75 * min_path_mean_probability:
            rejected_low_probability += 1
            continue
        if not _topological_route_exists(
            analysis_mask,
            forbidden,
            start,
            candidate.target,
            distance=candidate.distance,
            search_margin=max(2, int(search_margin)),
        ):
            rejected_no_path += 1
            continue

        astar_searches += 1
        path, route_cost = _orientation_aware_astar(
            probability,
            analysis_mask,
            forbidden,
            start,
            candidate.target,
            directions[candidate.start_index],
            target_direction,
            distance=candidate.distance,
            probability_cost_weight=max(0.0, float(probability_cost_weight)),
            length_cost_weight=max(1e-4, float(length_cost_weight)),
            turn_penalty=max(0.0, float(turn_penalty)),
            max_path_stretch=max(1.0, float(max_path_stretch)),
            search_margin=max(2, int(search_margin)),
            max_search_nodes=max(100, int(max_search_nodes)),
        )
        if not path:
            rejected_no_path += 1
            continue

        path_length = _path_length(path)
        if path_length > max(3.0, float(max_path_stretch) * candidate.distance + 2.0):
            rejected_no_path += 1
            continue
        interior = path[1:-1] if len(path) > 2 else path
        mean_probability = float(np.mean([probability[y, x] for y, x in interior])) if interior else 0.0
        if mean_probability < min_path_mean_probability:
            rejected_low_probability += 1
            continue

        normalized_route_cost = float(route_cost) / max(1.0, path_length)
        score = normalized_route_cost + 0.002 * candidate.geometric_score
        proposals.append(
            _PathProposal(
                candidate=candidate,
                path=path,
                score=score,
                mean_probability=mean_probability,
                path_length=path_length,
            )
        )

    proposals.sort(
        key=lambda item: (
            item.score,
            -item.mean_probability,
            item.candidate.kind,
            item.candidate.start_index,
            item.candidate.target,
        )
    )
    accepted: list[_PathProposal] = []
    used_endpoints: set[int] = set()
    accepted_path_mask = np.zeros_like(original)
    rejected_crossing = 0
    guard_kernel = np.ones((3, 3), dtype=np.uint8)

    for proposal in proposals:
        candidate = proposal.candidate
        involved = {candidate.start_index}
        if candidate.target_index is not None:
            involved.add(candidate.target_index)
        if involved & used_endpoints:
            continue

        proposal_mask = _rasterize_path(proposal.path, original.shape, thickness_px)
        interior_mask = proposal_mask.copy()
        endpoint_radius = max(1, thickness_px)
        start = endpoints[candidate.start_index]
        cv2.circle(interior_mask, (start[1], start[0]), endpoint_radius, 0, -1)
        cv2.circle(interior_mask, (candidate.target[1], candidate.target[0]), endpoint_radius, 0, -1)

        if np.count_nonzero((interior_mask > 0) & (analysis_mask > 0)):
            rejected_crossing += 1
            continue
        if np.count_nonzero(accepted_path_mask):
            accepted_guard = cv2.dilate(accepted_path_mask, guard_kernel, iterations=1)
            if np.count_nonzero((interior_mask > 0) & (accepted_guard > 0)):
                rejected_crossing += 1
                continue

        accepted_path_mask = np.maximum(accepted_path_mask, proposal_mask)
        used_endpoints.update(involved)
        accepted.append(proposal)

    completed = np.maximum(analysis_mask, accepted_path_mask)
    completed = np.maximum(completed, original)
    completed[preserve > 0] = 255
    return completed, _probability_completion_stats(
        original,
        completed,
        strong_threshold=strong_threshold,
        weak_threshold=weak_threshold,
        hysteresis_added=hysteresis_added,
        hysteresis_guide_pixels=guide_pixels,
        preserve_added_pixels=preserve_added,
        endpoints=len(endpoints),
        candidates=len(candidates),
        searched=astar_searches,
        accepted=accepted,
        rejected_low_probability=rejected_low_probability,
        rejected_crossing=rejected_crossing,
        rejected_no_path=rejected_no_path,
        max_path_distance=max_path_distance,
        thickness_px=thickness_px,
    )


def _normalize_probability_map(probability_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    probability = np.asarray(probability_map)
    if probability.ndim == 3 and probability.shape[2] == 1:
        probability = probability[:, :, 0]
    elif probability.ndim == 3:
        probability = np.mean(probability.astype(np.float32), axis=2)
    if probability.ndim != 2 or probability.shape != shape:
        raise ValueError(
            f"Probability map shape {probability.shape} does not match boundary mask shape {shape}."
        )
    if np.issubdtype(probability.dtype, np.integer):
        max_value = float(np.iinfo(probability.dtype).max)
        probability = probability.astype(np.float32) / max(1.0, max_value)
    else:
        probability = probability.astype(np.float32, copy=True)
        finite = probability[np.isfinite(probability)]
        if finite.size and float(np.max(finite)) > 1.0:
            probability /= 255.0
    return np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _hysteresis_boundaries(
    probability: np.ndarray,
    original: np.ndarray,
    strong_threshold: float,
    weak_threshold: float,
) -> np.ndarray:
    strong = (probability >= strong_threshold) | (original > 0)
    weak = (probability >= weak_threshold) | strong
    if not np.any(weak):
        return original.copy()
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    if count <= 1:
        return original.copy()
    keep_ids = np.unique(labels[strong])
    keep_ids = keep_ids[keep_ids > 0]
    if keep_ids.size == 0:
        return original.copy()
    keep_lookup = np.zeros(count, dtype=bool)
    keep_lookup[keep_ids] = True
    supported = np.where(keep_lookup[labels], 255, 0).astype(np.uint8)
    return np.maximum(original, supported)


def _generate_candidates(
    skeleton: np.ndarray,
    endpoints: list[tuple[int, int]],
    directions: list[np.ndarray],
    *,
    max_distance: int,
    min_alignment: float,
    allow_endpoint_to_segment: bool,
    max_per_endpoint: int,
) -> list[_Candidate]:
    if not endpoints:
        return []
    per_endpoint: list[list[_Candidate]] = [[] for _ in endpoints]
    max_distance_sq = float(max_distance * max_distance)

    endpoint_array = np.asarray(endpoints, dtype=np.float32)
    for left_index, left in enumerate(endpoints):
        if left_index + 1 >= len(endpoints):
            break
        delta = endpoint_array[left_index + 1 :] - endpoint_array[left_index]
        distance_sq = np.sum(delta * delta, axis=1)
        valid_offsets = np.flatnonzero((distance_sq >= 4.0) & (distance_sq <= max_distance_sq))
        for offset in valid_offsets.tolist():
            right_index = left_index + 1 + int(offset)
            distance = float(distance_sq[offset] ** 0.5)
            unit = delta[offset] / distance
            left_alignment = float(np.dot(directions[left_index], unit))
            right_alignment = float(np.dot(directions[right_index], -unit))
            if min(left_alignment, right_alignment) < min_alignment:
                continue
            score = distance + 10.0 * ((1.0 - left_alignment) + (1.0 - right_alignment))
            candidate = _Candidate(
                kind="endpoint_endpoint",
                start_index=left_index,
                target_index=right_index,
                target=endpoints[right_index],
                distance=distance,
                geometric_score=score,
            )
            per_endpoint[left_index].append(candidate)
            per_endpoint[right_index].append(candidate)

    if allow_endpoint_to_segment:
        binary = (skeleton > 0).astype(np.uint8)
        neighbor_count = cv2.filter2D(binary, cv2.CV_16U, np.ones((3, 3), dtype=np.uint8))
        degree = neighbor_count - binary.astype(np.uint16)
        segment_mask = (binary > 0) & (degree >= 2)
        height, width = skeleton.shape
        segment_min_alignment = max(0.10, min_alignment)
        target_spacing_sq = 36.0
        for start_index, (y, x) in enumerate(endpoints):
            y0, y1 = max(0, y - max_distance), min(height, y + max_distance + 1)
            x0, x1 = max(0, x - max_distance), min(width, x + max_distance + 1)
            local_points = np.argwhere(segment_mask[y0:y1, x0:x1])
            if local_points.size == 0:
                continue
            local_points[:, 0] += y0
            local_points[:, 1] += x0
            delta = local_points.astype(np.float32) - np.array([y, x], dtype=np.float32)
            distance_sq = np.sum(delta * delta, axis=1)
            valid = (distance_sq >= 16.0) & (distance_sq <= max_distance_sq)
            if not np.any(valid):
                continue
            local_points = local_points[valid]
            delta = delta[valid]
            distances = np.sqrt(distance_sq[valid])
            units = delta / distances[:, None]
            alignments = units @ directions[start_index]
            valid_alignment = alignments >= segment_min_alignment
            local_points = local_points[valid_alignment]
            distances = distances[valid_alignment]
            alignments = alignments[valid_alignment]
            if local_points.size == 0:
                continue
            ordering = sorted(
                range(len(local_points)),
                key=lambda index: (
                    float(distances[index] + 10.0 * (1.0 - alignments[index])),
                    int(local_points[index, 0]),
                    int(local_points[index, 1]),
                ),
            )
            selected_targets: list[tuple[int, int]] = []
            for index in ordering:
                target = (int(local_points[index, 0]), int(local_points[index, 1]))
                if any(
                    float((target[0] - other[0]) ** 2 + (target[1] - other[1]) ** 2) < target_spacing_sq
                    for other in selected_targets
                ):
                    continue
                selected_targets.append(target)
                score = float(distances[index] + 10.0 * (1.0 - alignments[index]))
                per_endpoint[start_index].append(
                    _Candidate(
                        kind="endpoint_segment",
                        start_index=start_index,
                        target_index=None,
                        target=target,
                        distance=float(distances[index]),
                        geometric_score=score,
                    )
                )
                if len(selected_targets) >= max_per_endpoint:
                    break

    unique: dict[tuple, _Candidate] = {}
    for candidates in per_endpoint:
        for candidate in sorted(
            candidates,
            key=lambda item: (item.geometric_score, item.kind, item.start_index, item.target),
        )[:max_per_endpoint]:
            if candidate.kind == "endpoint_endpoint":
                key = (candidate.kind, min(candidate.start_index, int(candidate.target_index)), max(candidate.start_index, int(candidate.target_index)))
            else:
                key = (candidate.kind, candidate.start_index, candidate.target)
            unique[key] = candidate
    return list(unique.values())


def _corridor_response_upper_bound(
    probability: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    *,
    radius: int,
) -> float:
    """Optimistic mean response of the best pixel in each longitudinal bin."""
    dy = float(target[0] - start[0])
    dx = float(target[1] - start[1])
    distance = float(np.hypot(dy, dx))
    if distance < 1e-6:
        return float(probability[start])

    samples = max(2, int(np.ceil(distance)) + 1)
    y0 = max(0, min(start[0], target[0]) - radius)
    y1 = min(probability.shape[0], max(start[0], target[0]) + radius + 1)
    x0 = max(0, min(start[1], target[1]) - radius)
    x1 = min(probability.shape[1], max(start[1], target[1]) + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    relative_y = yy - start[0]
    relative_x = xx - start[1]
    projection = (relative_y * dy + relative_x * dx) / (distance * distance)
    perpendicular = np.abs(relative_y * dx - relative_x * dy) / distance
    valid = (projection >= 0.0) & (projection <= 1.0) & (perpendicular <= radius)
    bins = np.clip(
        np.rint(projection * (samples - 1)).astype(np.int32),
        0,
        samples - 1,
    )
    maxima = np.zeros(samples, dtype=np.float32)
    crop = probability[y0:y1, x0:x1]
    np.maximum.at(maxima, bins[valid], crop[valid])
    return float(np.mean(maxima))


def _topological_route_exists(
    boundary: np.ndarray,
    forbidden: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    *,
    distance: float,
    search_margin: int,
) -> bool:
    """Reject impossible candidates with one fast OpenCV connectivity pass."""
    height, width = boundary.shape
    margin = max(search_margin, int(round(distance * 0.20)))
    y0 = max(0, min(start[0], target[0]) - margin)
    y1 = min(height - 1, max(start[0], target[0]) + margin)
    x0 = max(0, min(start[1], target[1]) - margin)
    x1 = min(width - 1, max(start[1], target[1]) + margin)
    blocked = ((boundary[y0 : y1 + 1, x0 : x1 + 1] > 0) | forbidden[y0 : y1 + 1, x0 : x1 + 1]).astype(np.uint8)
    allowed = (1 - blocked).astype(np.uint8)
    local_start = (int(start[1] - x0), int(start[0] - y0))
    local_target = (int(target[1] - x0), int(target[0] - y0))
    cv2.circle(allowed, local_start, 2, 1, -1, cv2.LINE_8)
    cv2.circle(allowed, local_target, 2, 1, -1, cv2.LINE_8)
    count, labels = cv2.connectedComponents(allowed, 8)
    if count <= 1:
        return False
    start_label = int(labels[local_start[1], local_start[0]])
    target_label = int(labels[local_target[1], local_target[0]])
    return start_label > 0 and start_label == target_label


def _orientation_aware_astar(
    probability: np.ndarray,
    boundary: np.ndarray,
    forbidden: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    start_direction: np.ndarray,
    target_direction: np.ndarray | None,
    *,
    distance: float,
    probability_cost_weight: float,
    length_cost_weight: float,
    turn_penalty: float,
    max_path_stretch: float,
    search_margin: int,
    max_search_nodes: int,
) -> tuple[list[tuple[int, int]], float]:
    height, width = probability.shape
    margin = max(search_margin, int(round(distance * 0.20)))
    y0 = max(0, min(start[0], target[0]) - margin)
    y1 = min(height - 1, max(start[0], target[0]) + margin)
    x0 = max(0, min(start[1], target[1]) - margin)
    x1 = min(width - 1, max(start[1], target[1]) + margin)
    max_route_length = max(4.0, max_path_stretch * distance + 2.0)

    start_dir_index = _direction_index(start_direction)
    start_state = (start[0], start[1], start_dir_index)
    queue: list[tuple[float, float, int, int, int]] = []
    heapq.heappush(queue, (_distance(start, target) * length_cost_weight, 0.0, *start_state))
    best_cost: dict[tuple[int, int, int], float] = {start_state: 0.0}
    route_length: dict[tuple[int, int, int], float] = {start_state: 0.0}
    previous: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    expanded = 0

    while queue and expanded < max_search_nodes:
        _estimated, cost_so_far, y, x, direction_index = heapq.heappop(queue)
        state = (y, x, direction_index)
        if cost_so_far > best_cost.get(state, float("inf")) + 1e-9:
            continue
        expanded += 1
        if (y, x) == target:
            return _reconstruct_path(previous, state), float(cost_so_far)

        current_length = route_length[state]
        for next_direction, (dy, dx) in enumerate(_MOVES):
            ny, nx = y + dy, x + dx
            if ny < y0 or ny > y1 or nx < x0 or nx > x1:
                continue
            point = (ny, nx)
            at_target = point == target
            if boundary[ny, nx] > 0 and not at_target:
                continue
            if (
                forbidden[ny, nx]
                and not at_target
                and _chebyshev(point, start) > 2
                and _chebyshev(point, target) > 2
            ):
                continue

            step_length = _MOVE_LENGTHS[next_direction]
            next_route_length = current_length + step_length
            if next_route_length > max_route_length:
                continue
            direction_dot = _MOVE_DOTS[direction_index][next_direction]
            if direction_dot < -0.71:
                continue
            turn_cost = turn_penalty * (1.0 - direction_dot)
            response = float(probability[ny, nx])
            response_cost = probability_cost_weight * (1.0 - response)
            step_cost = step_length * (length_cost_weight + response_cost) + turn_cost
            if at_target and target_direction is not None:
                arrival = np.array([dy, dx], dtype=np.float32) / step_length
                desired_arrival = -target_direction
                arrival_alignment = float(np.dot(arrival, desired_arrival))
                step_cost += 1.5 * turn_penalty * (1.0 - arrival_alignment)

            next_state = (ny, nx, next_direction)
            new_cost = cost_so_far + step_cost
            if new_cost + 1e-9 >= best_cost.get(next_state, float("inf")):
                continue
            best_cost[next_state] = new_cost
            route_length[next_state] = next_route_length
            previous[next_state] = state
            heuristic = _distance(point, target) * length_cost_weight
            heapq.heappush(queue, (new_cost + heuristic, new_cost, ny, nx, next_direction))

    return [], float("inf")


def _reconstruct_path(
    previous: dict[tuple[int, int, int], tuple[int, int, int]],
    state: tuple[int, int, int],
) -> list[tuple[int, int]]:
    states = [state]
    while state in previous:
        state = previous[state]
        states.append(state)
    states.reverse()
    return [(y, x) for y, x, _direction in states]


def _find_endpoints(skeleton: np.ndarray) -> list[tuple[int, int]]:
    binary = (skeleton > 0).astype(np.uint8)
    neighbor_count = cv2.filter2D(binary, cv2.CV_16U, np.ones((3, 3), dtype=np.uint8))
    degree = neighbor_count - binary.astype(np.uint16)
    points = np.argwhere((binary > 0) & (degree == 1))
    return [(int(y), int(x)) for y, x in points]


def _endpoint_outward_direction(
    skeleton: np.ndarray,
    endpoint: tuple[int, int],
    trace_length: int,
) -> np.ndarray:
    height, width = skeleton.shape
    path = [endpoint]
    previous_point: tuple[int, int] | None = None
    current = endpoint
    for _ in range(max(2, trace_length)):
        neighbors = [
            point
            for point in _skeleton_neighbors(skeleton, current, height, width)
            if point != previous_point
        ]
        if not neighbors:
            break
        next_point = max(
            neighbors,
            key=lambda point: ((point[0] - endpoint[0]) ** 2 + (point[1] - endpoint[1]) ** 2, point),
        )
        previous_point, current = current, next_point
        path.append(current)
        if len(neighbors) > 1:
            break
    anchor = path[min(len(path) - 1, max(1, trace_length // 2))]
    vector = np.array([endpoint[0] - anchor[0], endpoint[1] - anchor[1]], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.zeros(2, dtype=np.float32)


def _skeleton_neighbors(
    skeleton: np.ndarray,
    point: tuple[int, int],
    height: int,
    width: int,
) -> list[tuple[int, int]]:
    y, x = point
    result: list[tuple[int, int]] = []
    for yy in range(max(0, y - 1), min(height, y + 2)):
        for xx in range(max(0, x - 1), min(width, x + 2)):
            if (yy, xx) != point and skeleton[yy, xx] > 0:
                result.append((int(yy), int(xx)))
    return result


def _direction_index(direction: np.ndarray) -> int:
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return 0
    unit = direction / norm
    scores = [float(np.dot(unit, np.array(move, dtype=np.float32) / length)) for move, length in zip(_MOVES, _MOVE_LENGTHS)]
    return int(np.argmax(scores))


def _move_dot(left_index: int, right_index: int) -> float:
    left = np.array(_MOVES[left_index], dtype=np.float32) / _MOVE_LENGTHS[left_index]
    right = np.array(_MOVES[right_index], dtype=np.float32) / _MOVE_LENGTHS[right_index]
    return float(np.dot(left, right))


def _rasterize_path(
    path: list[tuple[int, int]],
    shape: tuple[int, int],
    thickness_px: int,
) -> np.ndarray:
    result = np.zeros(shape, dtype=np.uint8)
    if not path:
        return result
    points = np.asarray([(x, y) for y, x in path], dtype=np.int32).reshape((-1, 1, 2))
    if len(path) == 1:
        y, x = path[0]
        result[y, x] = 255
    else:
        cv2.polylines(result, [points], False, 255, max(1, int(thickness_px)), cv2.LINE_8)
    return result


def _path_length(path: list[tuple[int, int]]) -> float:
    return float(
        sum(
            ((right[0] - left[0]) ** 2 + (right[1] - left[1]) ** 2) ** 0.5
            for left, right in zip(path, path[1:])
        )
    )


def _distance(left: tuple[int, int], right: tuple[int, int]) -> float:
    return float(((right[0] - left[0]) ** 2 + (right[1] - left[1]) ** 2) ** 0.5)


def _chebyshev(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(abs(left[0] - right[0]), abs(left[1] - right[1]))


def _binary_mask(mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        raise ValueError("Boundary mask is required.")
    source = np.asarray(mask)
    if source.ndim == 3:
        source = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    return np.where(source > 0, 255, 0).astype(np.uint8)


def _probability_completion_stats(
    original: np.ndarray,
    completed: np.ndarray,
    *,
    strong_threshold: float,
    weak_threshold: float,
    hysteresis_added: int,
    hysteresis_guide_pixels: int,
    preserve_added_pixels: int,
    endpoints: int,
    candidates: int,
    searched: int,
    accepted: list[_PathProposal],
    rejected_low_probability: int,
    rejected_crossing: int,
    rejected_no_path: int,
    max_path_distance: int,
    thickness_px: int,
) -> dict:
    endpoint_endpoint = sum(item.candidate.kind == "endpoint_endpoint" for item in accepted)
    endpoint_segment = sum(item.candidate.kind == "endpoint_segment" for item in accepted)
    total_added_pixels = int(np.count_nonzero((completed > 0) & (original == 0)))
    geodesic_added_pixels = max(
        0, total_added_pixels - int(hysteresis_added) - int(preserve_added_pixels)
    )
    return {
        "method": "probability_guided_geodesic",
        "boundary_pixels_before_completion": int(np.count_nonzero(original)),
        "boundary_pixels_after_completion": int(np.count_nonzero(completed)),
        "hysteresis_added_pixels": int(hysteresis_added),
        "hysteresis_guide_pixels": int(hysteresis_guide_pixels),
        "preserve_added_pixels": int(preserve_added_pixels),
        "endpoints_found": int(endpoints),
        "candidates_generated": int(candidates),
        "candidates_searched": int(searched),
        "paths_added": int(len(accepted)),
        "bridges_added": int(len(accepted)),
        "endpoint_endpoint_paths": int(endpoint_endpoint),
        "endpoint_segment_paths": int(endpoint_segment),
        "geodesic_added_pixels": int(geodesic_added_pixels),
        "added_pixels": int(geodesic_added_pixels),
        "total_added_pixels": int(total_added_pixels),
        "changed_existing_pixels": int(np.count_nonzero((original > 0) & (completed == 0))),
        "rejected_low_probability": int(rejected_low_probability),
        "rejected_crossing": int(rejected_crossing),
        "rejected_no_path": int(rejected_no_path),
        "mean_accepted_path_response": float(np.mean([item.mean_probability for item in accepted])) if accepted else 0.0,
        "accepted_path_length": float(sum(item.path_length for item in accepted)),
        "strong_threshold": float(strong_threshold),
        "weak_threshold": float(weak_threshold),
        "endpoint_bridge_distance": int(max_path_distance),
        "thickness_px": int(thickness_px),
    }
