from __future__ import annotations

import cv2
import numpy as np

from .image_ops import skeletonize


def build_quality_control(
    mask: np.ndarray,
    *,
    probability: np.ndarray | None = None,
    agreement: np.ndarray | None = None,
    roi_mask: np.ndarray | None = None,
    threshold: float | None = None,
    previous_mask: np.ndarray | None = None,
    operation: str = "",
    operation_stats: dict | None = None,
    grain_summary: dict | None = None,
    alignment: dict | None = None,
    microns_per_pixel: float | None = None,
) -> dict:
    """Return transparent, measurable diagnostics without a synthetic score."""
    binary = _binary(mask)
    roi = _roi(roi_mask, binary.shape)
    boundary = (binary > 0) & roi
    roi_pixels = int(np.count_nonzero(roi))
    boundary_pixels = int(np.count_nonzero(boundary))
    denominator = max(1, roi_pixels)
    stats = dict(operation_stats or {})
    has_grain_summary = grain_summary is not None
    summary = dict(grain_summary or {})
    alignment = dict(alignment or {})

    skeleton = skeletonize(boundary).astype(np.uint8)
    if np.any(skeleton):
        neighbors = cv2.filter2D(skeleton, cv2.CV_16U, np.ones((3, 3), np.uint8)) - skeleton
        endpoints = int(np.count_nonzero((skeleton > 0) & (neighbors == 1)))
        junctions = int(np.count_nonzero((skeleton > 0) & (neighbors >= 3)))
        component_count = int(max(0, cv2.connectedComponents(skeleton, 8)[0] - 1))
    else:
        endpoints = 0
        junctions = 0
        component_count = 0

    topology_method = str(stats.get("method", ""))
    if topology_method in {
        "cycle_edges_without_bridges",
        "closed_ecpn_cycles_legacy",
        "probability_rag_union_find",
        "one_click_strong_ecpn_closed_cycles",
    }:
        endpoints = 0
    closed_regions, edge_regions = _region_counts(boundary, roi)
    reported_closed_regions = summary.get("grains_before_filter")
    if reported_closed_regions is not None:
        # Calculated grain labels are the authoritative partition. Reusing
        # their count keeps QC exactly consistent with accepted + rejected.
        closed_regions = max(0, int(reported_closed_regions))
    roi_edge_band = cv2.dilate(
        _inner_perimeter(roi).astype(np.uint8),
        np.ones((9, 9), np.uint8),
        iterations=1,
    ).astype(bool)
    # The protected ROI outline is technical, not an ECPN prediction.
    ecpn_boundary = boundary & ~roi_edge_band
    probability_metrics = _probability_metrics(
        probability,
        agreement,
        ecpn_boundary,
        roi,
        threshold,
        alignment,
    )
    previous = _comparable(previous_mask, binary.shape)
    step_change = None
    if previous is not None:
        step_change = 100.0 * float(np.count_nonzero((binary > 0) != (previous > 0))) / denominator

    pixel_scale = float(microns_per_pixel or 0.0)
    roi_section = {
        "area_px": roi_pixels,
        "area_um2": round(roi_pixels * pixel_scale * pixel_scale, 3) if pixel_scale > 0 else None,
        "coverage_pct": _percent_or_none(alignment.get("analysis_roi_ratio"), fraction=True),
        "min_coverage_frames": _number_or_none(alignment.get("coverage_min_frames"), integer=True),
        "mean_coverage_frames": _number_or_none(alignment.get("coverage_mean_frames")),
        "coverage_at_least_7_pct": _percent_or_none(
            alignment.get("coverage_at_least_7_ratio"), fraction=True
        ),
        "holes": _roi_holes(roi),
        "excluded_edge_grains": int(
            summary.get("excluded_incomplete_edge_grains", summary.get("excluded_edge_grains", edge_regions)) or 0
        ),
        "included_edge_grains": int(summary.get("included_edge_grains", 0) or 0),
    }
    geometry = {
        "boundary_density_pct": round(100.0 * boundary_pixels / denominator, 3),
        "open_endpoints": endpoints,
        "connected_components": component_count,
        "junctions": junctions,
        "closed_regions": closed_regions,
        "accepted_grains": int(summary.get("grains", 0) or 0) if summary else None,
        "rejected_small_grains": int(summary.get("rejected_small_grains", 0) or 0) if summary else None,
        "min_grain_size_um": (
            float(summary.get("min_grain_size_um", 0.0) or 0.0) if summary else None
        ),
        "bridges_added": int(stats.get("bridges_added", stats.get("connections_added", 0)) or 0),
        "bridge_pixels_added": int(stats.get("bridge_pixels_added", stats.get("added_pixels", 0)) or 0),
        "removed_branch_pixels": int(
            stats.get("removed_skeleton_pixels", stats.get("removed_branch_pixels", 0)) or 0
        ),
        "step_change_pct": None if step_change is None else round(step_change, 3),
        "technical_regions": _number_or_none(stats.get("technical_regions"), integer=True),
        "merged_regions": _number_or_none(stats.get("final_regions"), integer=True),
        "rag_edges_merged": _number_or_none(stats.get("merged_edges"), integer=True),
    }
    manual = {
        "added_pixels": int(stats.get("manual_added_pixels", stats.get("added_pixels", 0)) or 0)
        if operation == "manual_edit"
        else 0,
        "removed_pixels": int(stats.get("manual_removed_pixels", stats.get("removed_pixels", 0)) or 0)
        if operation == "manual_edit"
        else 0,
        "split_operations": int(stats.get("split_operations", 0) or 0),
        "merge_operations": int(stats.get("merge_operations", 1 if operation == "manual_merge" else 0) or 0),
        "excluded_grains": int(stats.get("excluded_grains", 0) or 0),
        "changed_pct": round(step_change, 3) if operation in {"manual_edit", "manual_merge"} and step_change is not None else None,
    }

    issues: list[dict] = []
    if endpoints > 0:
        _issue(
            issues,
            "open_endpoints",
            "critical" if endpoints >= 50 else "warning",
            f"Обнаружены незамкнутые концы границ: {endpoints}.",
        )
    if closed_regions == 0 and roi_pixels > 0:
        _issue(issues, "no_closed_regions", "critical", "В рабочей области не найдено замкнутых зёрен.")
    weak_pct = probability_metrics["weak_boundary_pct"]
    if weak_pct is not None and weak_pct >= 20.0:
        _issue(
            issues,
            "weak_ecpn_boundaries",
            "critical" if weak_pct >= 40.0 else "warning",
            f"{weak_pct:.1f}% сохранённых границ имеют слабый ответ ECPN.",
        )
    coverage_pct = roi_section["coverage_pct"]
    if coverage_pct is not None and coverage_pct < 50.0:
        _issue(
            issues,
            "limited_roi_coverage",
            "critical",
            f"Надёжная область кадров покрывает {coverage_pct:.1f}% мозаики.",
        )
    elif coverage_pct is not None and coverage_pct < 80.0:
        excluded = int(roi_section.get("excluded_edge_grains", 0) or 0)
        included = int(roi_section.get("included_edge_grains", 0) or 0)
        if has_grain_summary and included:
            edge_note = f" Краевые зёрна включены в расчёт: {included}."
        elif has_grain_summary and excluded:
            edge_note = f" Неполные пограничные зёрна исключены: {excluded}."
        else:
            edge_note = ""
        _issue(
            issues,
            "limited_roi_coverage",
            "info",
            f"Надёжная область кадров покрывает {coverage_pct:.1f}% мозаики.{edge_note}",
        )
    if step_change is not None and step_change >= 18.0 and operation not in {"one_click", "grain_map"}:
        _issue(
            issues,
            "large_step_change",
            "warning",
            f"Текущий шаг изменил {step_change:.1f}% рабочей области.",
        )
    if probability is None:
        _issue(
            issues,
            "probability_unavailable",
            "warning",
            "Для этого анализа полная карта силы ответа ECPN недоступна.",
        )

    status = "critical" if any(item["level"] == "critical" for item in issues) else (
        "warning" if any(item["level"] == "warning" for item in issues) else "ok"
    )
    return {
        "version": 1,
        "status": status,
        "issues": issues,
        "ecpn": probability_metrics,
        "geometry": geometry,
        "roi": roi_section,
        "manual": manual,
    }


def unavailable_quality_control(message: str = "Показатели для старого анализа недоступны.") -> dict:
    return {
        "version": 1,
        "status": "unavailable",
        "issues": [{"code": "legacy_analysis", "level": "warning", "message": message}],
        "ecpn": _empty_ecpn_metrics(),
        "geometry": _empty_geometry_metrics(),
        "roi": _empty_roi_metrics(),
        "manual": _empty_manual_metrics(),
    }


def _probability_metrics(
    probability: np.ndarray | None,
    agreement: np.ndarray | None,
    boundary: np.ndarray,
    roi: np.ndarray,
    threshold: float | None,
    alignment: dict,
) -> dict:
    output = _empty_ecpn_metrics()
    parsed_threshold = float(threshold) if threshold is not None else None
    output["threshold"] = None if parsed_threshold is None else round(parsed_threshold, 4)
    output["batch_count"] = int(alignment.get("ecpn_group_count", 1) or 1)
    if probability is None:
        return output
    strength = _map(probability, boundary.shape)
    values = strength[boundary]
    if values.size:
        comparison = parsed_threshold if parsed_threshold is not None else 0.5
        output["mean_boundary_strength"] = round(float(np.mean(values)), 4)
        output["weak_boundary_pct"] = round(100.0 * float(np.mean(values < comparison)), 3)
        output["near_threshold_pct"] = round(100.0 * float(np.mean(np.abs(values - comparison) <= 0.08)), 3)
    if agreement is not None:
        support = _map(agreement, boundary.shape)
        support_values = support[boundary]
        if support_values.size:
            output["mean_batch_support_pct"] = round(100.0 * float(np.mean(support_values)), 3)
            group_count = max(1, int(output["batch_count"] or 1))
            multi_cutoff = min(1.0, (2.0 - 0.25) / group_count) if group_count > 1 else 1.0
            output["multi_batch_boundary_pct"] = round(
                100.0 * float(np.mean(support_values >= multi_cutoff)), 3
            )
    output["roi_mean_strength"] = round(float(np.mean(strength[roi])), 4) if np.any(roi) else None
    return output


def _region_counts(boundary: np.ndarray, roi: np.ndarray) -> tuple[int, int]:
    interior = roi & ~boundary
    count, labels = cv2.connectedComponents(interior.astype(np.uint8), 8)
    if count <= 1:
        return 0, 0
    perimeter = _inner_perimeter(roi)
    # The protected ROI outline is normally three pixels thick.  Reach past it
    # so the first real interior component is classified as edge-touching.
    contact_band = cv2.dilate(
        perimeter.astype(np.uint8),
        np.ones((9, 9), np.uint8),
        iterations=1,
    ).astype(bool) & interior
    edge_labels = set(int(value) for value in np.unique(labels[contact_band]) if value > 0)
    total = count - 1
    return max(0, total - len(edge_labels)), len(edge_labels)


def _inner_perimeter(roi: np.ndarray) -> np.ndarray:
    eroded = cv2.erode(
        roi.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        iterations=1,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return roi & ~eroded


def _roi_holes(roi: np.ndarray) -> int:
    outside = ~roi
    count, labels = cv2.connectedComponents(outside.astype(np.uint8), 8)
    if count <= 1:
        return 0
    border_labels = set(
        int(value)
        for value in np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        if value > 0
    )
    return max(0, count - 1 - len(border_labels))


def _binary(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask)
    if value.ndim == 3:
        value = cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)
    return np.where(value > 127, 255, 0).astype(np.uint8)


def _roi(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    value = np.asarray(mask)
    if value.ndim == 3:
        value = cv2.cvtColor(value, cv2.COLOR_BGR2GRAY)
    if value.shape != shape:
        value = cv2.resize(value.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return value > 0


def _map(value: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    output = np.asarray(value, dtype=np.float32)
    if output.ndim == 3:
        output = output[..., 0]
    if output.shape != shape:
        output = cv2.resize(output, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    if output.size and float(np.nanmax(output)) > 1.0:
        output = output / 255.0
    return np.clip(np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _comparable(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    value = _binary(mask)
    if value.shape != shape:
        value = cv2.resize(value, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return value


def _number_or_none(value, *, integer: bool = False):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return int(round(parsed)) if integer else round(parsed, 3)


def _percent_or_none(value, *, fraction: bool = False):
    parsed = _number_or_none(value)
    if parsed is None:
        return None
    return round(float(parsed) * (100.0 if fraction else 1.0), 3)


def _issue(items: list[dict], code: str, level: str, message: str) -> None:
    items.append({"code": code, "level": level, "message": message})


def _empty_ecpn_metrics() -> dict:
    return {
        "threshold": None,
        "mean_boundary_strength": None,
        "weak_boundary_pct": None,
        "near_threshold_pct": None,
        "mean_batch_support_pct": None,
        "multi_batch_boundary_pct": None,
        "batch_count": None,
        "roi_mean_strength": None,
    }


def _empty_geometry_metrics() -> dict:
    return {
        "boundary_density_pct": None,
        "open_endpoints": None,
        "connected_components": None,
        "junctions": None,
        "closed_regions": None,
        "accepted_grains": None,
        "rejected_small_grains": None,
        "min_grain_size_um": None,
        "bridges_added": None,
        "bridge_pixels_added": None,
        "removed_branch_pixels": None,
        "step_change_pct": None,
        "technical_regions": None,
        "merged_regions": None,
        "rag_edges_merged": None,
    }


def _empty_roi_metrics() -> dict:
    return {
        "area_px": None,
        "area_um2": None,
        "coverage_pct": None,
        "min_coverage_frames": None,
        "mean_coverage_frames": None,
        "coverage_at_least_7_pct": None,
        "holes": None,
        "excluded_edge_grains": None,
        "included_edge_grains": None,
    }


def _empty_manual_metrics() -> dict:
    return {
        "added_pixels": 0,
        "removed_pixels": 0,
        "split_operations": 0,
        "merge_operations": 0,
        "excluded_grains": 0,
        "changed_pct": None,
    }
