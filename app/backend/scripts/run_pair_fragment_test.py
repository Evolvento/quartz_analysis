from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from backend.app.ecpn import ECPNSegmenter
from backend.app.grain_metrics import calculate_grain_regions
from backend.app.image_io import imread_unicode, imwrite_unicode
from backend.app.postprocess import complete_boundary_lines, prune_dangling_branches


@dataclass(frozen=True)
class Tile:
    tile_id: str
    index: int
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/workspace/app/storage/outputs/ecpn_pair_fragment_test_20260604"))
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--scale-bar-um", type=float, default=100.0)
    parser.add_argument("--small-region-area-px", type=int, default=64)
    parser.add_argument("--min-grain-size-um", type=float, default=0.0)
    parser.add_argument("--object-iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-tiles", type=int, default=0)
    args = parser.parse_args()

    root = args.root
    ensure_dirs(root)

    diagnostics, images, true_mask = prepare_inputs(
        root=root,
        scale_bar_um=args.scale_bar_um,
        small_region_area_px=args.small_region_area_px,
    )
    write_json(root / "08_reports" / "input_diagnostics.json", diagnostics)

    tiles = write_fragments(
        root=root,
        images=images,
        true_mask=true_mask,
        tile_size=args.tile_size,
        overlap=args.overlap,
    )
    if args.max_tiles > 0:
        tiles = tiles[: args.max_tiles]

    if args.prepare_only:
        write_summary_markdown(
            root=root,
            diagnostics=diagnostics,
            tiles=tiles,
            segmentation_summary=None,
            calculation_summary=None,
            outliers=[],
            prepare_only=True,
        )
        print(f"Prepared mask and {len(tiles)} fragment(s). Root: {root}")
        return

    run_pipeline(
        root=root,
        tiles=tiles,
        microns_per_pixel=float(diagnostics["calibration"]["microns_per_pixel"]),
        min_grain_size_um=args.min_grain_size_um,
        object_iou_threshold=args.object_iou_threshold,
        device=args.device,
        diagnostics=diagnostics,
    )


def ensure_dirs(root: Path) -> None:
    for name in (
        "00_inputs",
        "01_mask_preparation",
        "02_fragments",
        "03_ecpn",
        "04_completion",
        "05_prune_1",
        "06_prune_2",
        "07_calculation",
        "08_reports",
        "08_reports/diff_maps",
        "09_debug_outliers",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)


def prepare_inputs(root: Path, scale_bar_um: float, small_region_area_px: int) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray]:
    input_dir = root / "00_inputs"
    image_1 = imread_unicode(input_dir / "image_1.jpg", cv2.IMREAD_COLOR)
    image_2_original = imread_unicode(input_dir / "image_2.jpg", cv2.IMREAD_COLOR)
    mask_original = imread_unicode(input_dir / "mask_original.jpg", cv2.IMREAD_GRAYSCALE)

    reference_h, reference_w = image_1.shape[:2]
    image_2 = resize_to_shape(image_2_original, (reference_h, reference_w), is_mask=False)
    mask_gray = resize_to_shape(mask_original, (reference_h, reference_w), is_mask=False)

    boundary_raw, boundary_kind = mask_to_boundary(mask_gray)
    boundary_without_scale, scale_bar = remove_scale_bar(boundary_raw)
    boundary_closed = cv2.morphologyEx(boundary_without_scale, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    boundary_denoised, removed_tiny = remove_small_foreground_components(boundary_closed, min_area=3)
    boundary_clean, filled_regions = fill_small_background_regions(boundary_denoised, max_area=small_region_area_px)

    black_line_view = 255 - boundary_clean
    prep_dir = root / "01_mask_preparation"
    imwrite_unicode(prep_dir / "mask_resized_gray.png", mask_gray)
    imwrite_unicode(prep_dir / "mask_binary_black_lines.png", black_line_view)
    imwrite_unicode(prep_dir / "mask_boundary_white_raw.png", boundary_raw)
    imwrite_unicode(prep_dir / "mask_boundary_white_clean.png", boundary_clean)
    imwrite_unicode(prep_dir / "mask_removed_scale_bar.png", boundary_without_scale)
    imwrite_unicode(prep_dir / "mask_preparation_contact_sheet.png", make_mask_contact_sheet(mask_gray, boundary_raw, boundary_without_scale, boundary_clean))

    scale_bar_px = float(scale_bar.get("width_px") or 0.0)
    if scale_bar_px > 0:
        microns_per_pixel = float(scale_bar_um / scale_bar_px)
        calibration_note = f"scale bar detected, assumed {scale_bar_um:g} um"
    else:
        microns_per_pixel = 1.0
        calibration_note = "scale bar was not detected, fallback 1.0 um/px"

    diagnostics: dict[str, Any] = {
        "inputs": {
            "image_1": image_stats(image_1),
            "image_2_original": image_stats(image_2_original),
            "image_2_used": image_stats(image_2),
            "mask_original": image_stats(mask_original),
            "mask_used_gray": image_stats(mask_gray),
        },
        "mask_preparation": {
            "threshold_rule": "nearest black/white at gray=128; minority tone is treated as boundary",
            "boundary_kind": boundary_kind,
            "raw_boundary_pixels": int(np.count_nonzero(boundary_raw)),
            "clean_boundary_pixels": int(np.count_nonzero(boundary_clean)),
            "removed_tiny_foreground_components": removed_tiny,
            "filled_small_background_regions": filled_regions,
            "small_region_area_px": int(small_region_area_px),
            "scale_bar": scale_bar,
        },
        "calibration": {
            "scale_bar_um_assumed": float(scale_bar_um),
            "scale_bar_px_detected": scale_bar_px,
            "microns_per_pixel": microns_per_pixel,
            "note": calibration_note,
        },
    }
    write_json(prep_dir / "mask_preparation.json", diagnostics["mask_preparation"])
    return diagnostics, [image_1, image_2], boundary_clean


def resize_to_shape(image: np.ndarray, shape_hw: tuple[int, int], is_mask: bool) -> np.ndarray:
    height, width = shape_hw
    if image.shape[:2] == (height, width):
        return image.copy()
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(image, (width, height), interpolation=interpolation)


def mask_to_boundary(gray: np.ndarray) -> tuple[np.ndarray, str]:
    dark = gray < 128
    bright = gray >= 128
    if np.count_nonzero(dark) <= np.count_nonzero(bright):
        boundary = dark
        kind = "dark_lines_on_light_background"
    else:
        boundary = bright
        kind = "light_lines_on_dark_background"
    return (boundary.astype(np.uint8) * 255), kind


def remove_scale_bar(boundary: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats((boundary > 0).astype(np.uint8), 8)
    height, width = boundary.shape
    candidates: list[dict[str, Any]] = []
    for label_id in range(1, labels_count):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if h <= 0 or w <= 0:
            continue
        aspect = w / max(1, h)
        fill = area / max(1, w * h)
        if w >= max(40, int(width * 0.05)) and aspect >= 6.0 and fill >= 0.45 and y > int(height * 0.35):
            candidates.append(
                {
                    "label_id": int(label_id),
                    "x": x,
                    "y": y,
                    "width_px": w,
                    "height_px": h,
                    "area_px": area,
                    "aspect": float(aspect),
                    "fill_ratio": float(fill),
                    "score": float(w * fill * aspect),
                }
            )

    if not candidates:
        return boundary.copy(), {"detected": False}

    best = max(candidates, key=lambda item: item["score"])
    cleaned = boundary.copy()
    cleaned[labels == best["label_id"]] = 0
    best_out = dict(best)
    best_out["detected"] = True
    best_out.pop("label_id", None)
    return cleaned, best_out


def remove_small_foreground_components(boundary: np.ndarray, min_area: int) -> tuple[np.ndarray, dict[str, int]]:
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats((boundary > 0).astype(np.uint8), 8)
    cleaned = boundary.copy()
    removed_components = 0
    removed_pixels = 0
    for label_id in range(1, labels_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            cleaned[labels == label_id] = 0
            removed_components += 1
            removed_pixels += area
    return cleaned, {"components": removed_components, "pixels": removed_pixels, "min_area": int(min_area)}


def fill_small_background_regions(boundary: np.ndarray, max_area: int) -> tuple[np.ndarray, dict[str, int]]:
    background = (boundary == 0).astype(np.uint8)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(background, 8)
    height, width = boundary.shape
    filled = boundary.copy()
    filled_components = 0
    filled_pixels = 0

    for label_id in range(1, labels_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        touches_border = x == 0 or y == 0 or x + w >= width or y + h >= height
        if touches_border:
            continue
        if area <= max_area:
            filled[labels == label_id] = 255
            filled_components += 1
            filled_pixels += area

    return filled, {"components": filled_components, "pixels": filled_pixels, "max_area": int(max_area)}


def write_fragments(root: Path, images: list[np.ndarray], true_mask: np.ndarray, tile_size: int, overlap: int) -> list[Tile]:
    height, width = true_mask.shape
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than tile size")
    x_positions = tile_positions(width, tile_size, stride)
    y_positions = tile_positions(height, tile_size, stride)

    tiles: list[Tile] = []
    rows: list[dict[str, Any]] = []
    index = 0
    for row, y in enumerate(y_positions):
        for col, x in enumerate(x_positions):
            tile = Tile(
                tile_id=f"tile_{index:03d}_r{row:02d}_c{col:02d}_x{x:04d}_y{y:04d}",
                index=index,
                row=row,
                col=col,
                x=x,
                y=y,
                width=tile_size,
                height=tile_size,
            )
            tile_dir = root / "02_fragments" / tile.tile_id
            tile_dir.mkdir(parents=True, exist_ok=True)
            imwrite_unicode(tile_dir / "image_1.png", crop(images[0], tile))
            imwrite_unicode(tile_dir / "image_2.png", crop(images[1], tile))
            mask_fragment = crop(true_mask, tile)
            imwrite_unicode(tile_dir / "mask_true_boundary.png", mask_fragment)
            rows.append(
                {
                    "tile_id": tile.tile_id,
                    "index": tile.index,
                    "row": tile.row,
                    "col": tile.col,
                    "x": tile.x,
                    "y": tile.y,
                    "width": tile.width,
                    "height": tile.height,
                    "true_boundary_pixels": int(np.count_nonzero(mask_fragment)),
                    "true_boundary_share": float(np.mean(mask_fragment > 0)),
                }
            )
            tiles.append(tile)
            index += 1

    write_csv(root / "08_reports" / "fragments.csv", rows)
    return tiles


def tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def crop(image: np.ndarray, tile: Tile) -> np.ndarray:
    return image[tile.y : tile.y + tile.height, tile.x : tile.x + tile.width].copy()


def run_pipeline(
    root: Path,
    tiles: list[Tile],
    microns_per_pixel: float,
    min_grain_size_um: float,
    object_iou_threshold: float,
    device: str,
    diagnostics: dict[str, Any],
) -> None:
    segmenter = ECPNSegmenter(device=device)
    segmentation_rows: list[dict[str, Any]] = []
    calculation_rows: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []
    raw_confusions: list[dict[str, int]] = []
    final_confusions: list[dict[str, int]] = []

    for tile_number, tile in enumerate(tiles, start=1):
        tile_dir = root / "02_fragments" / tile.tile_id
        image_1 = imread_unicode(tile_dir / "image_1.png", cv2.IMREAD_COLOR)
        image_2 = imread_unicode(tile_dir / "image_2.png", cv2.IMREAD_COLOR)
        true_mask = imread_unicode(tile_dir / "mask_true_boundary.png", cv2.IMREAD_GRAYSCALE)

        raw_mask, segmentation_source = segmenter.segment_images([image_1, image_2])
        completed_mask, completion_stats = complete_boundary_lines(raw_mask, "combined")
        prune_1_mask, prune_1_stats = prune_dangling_branches(completed_mask)
        prune_2_mask, prune_2_stats = prune_dangling_branches(prune_1_mask)

        save_stage(root / "03_ecpn", tile.tile_id, raw_mask, image_1)
        save_stage(root / "04_completion", tile.tile_id, completed_mask, image_1)
        save_stage(root / "05_prune_1", tile.tile_id, prune_1_mask, image_1)
        save_stage(root / "06_prune_2", tile.tile_id, prune_2_mask, image_1)
        imwrite_unicode(root / "08_reports" / "diff_maps" / f"{tile.tile_id}_final_diff.png", diff_map(true_mask, prune_2_mask))

        raw_metrics = segmentation_metrics(true_mask, raw_mask, object_iou_threshold)
        final_metrics = segmentation_metrics(true_mask, prune_2_mask, object_iou_threshold)
        raw_confusions.append(raw_metrics["confusion"])
        final_confusions.append(final_metrics["confusion"])

        true_calc = calculation_metrics(true_mask, microns_per_pixel, min_grain_size_um)
        pred_calc = calculation_metrics(prune_2_mask, microns_per_pixel, min_grain_size_um)
        calc_error = calculation_errors(true_calc, pred_calc)
        write_calculation_artifacts(
            root=root,
            tile=tile,
            true_mask=true_mask,
            pred_mask=prune_2_mask,
            microns_per_pixel=microns_per_pixel,
            min_grain_size_um=min_grain_size_um,
            true_calc=true_calc,
            pred_calc=pred_calc,
            calc_error=calc_error,
        )

        segmentation_row = {
            **tile_to_row(tile),
            "segmentation_source": segmentation_source,
            **prefixed("raw", raw_metrics["values"]),
            **prefixed("final", final_metrics["values"]),
            "raw_boundary_pixels": int(np.count_nonzero(raw_mask)),
            "final_boundary_pixels": int(np.count_nonzero(prune_2_mask)),
            "completion_added_pixels": int(completion_stats.get("boundary_pixels_after_completion", 0))
            - int(completion_stats.get("boundary_pixels_before_completion", 0)),
            "prune_1_removed_skeleton_pixels": int(prune_1_stats.get("removed_skeleton_pixels", 0)),
            "prune_2_removed_skeleton_pixels": int(prune_2_stats.get("removed_skeleton_pixels", 0)),
        }
        calculation_row = {
            **tile_to_row(tile),
            **prefixed("true", true_calc),
            **prefixed("pred", pred_calc),
            **calc_error,
        }
        segmentation_rows.append(segmentation_row)
        calculation_rows.append(calculation_row)

        outlier = detect_outlier(tile, segmentation_source, final_metrics["values"], calc_error)
        if outlier:
            outliers.append(outlier)
            write_outlier_montage(root, tile, image_1, image_2, true_mask, raw_mask, prune_2_mask, outlier)

        print(
            f"[{tile_number}/{len(tiles)}] {tile.tile_id} "
            f"source={segmentation_source} final_f1={final_metrics['values']['f1']:.4f} "
            f"grain_error={calc_error['grains_error_pct']:.1f}%"
        )

    write_csv(root / "08_reports" / "segmentation_by_fragment.csv", segmentation_rows)
    write_csv(root / "08_reports" / "calculation_by_fragment.csv", calculation_rows)
    write_csv(root / "08_reports" / "outliers.csv", outliers)

    segmentation_summary = summarize_segmentation(segmentation_rows, raw_confusions, final_confusions)
    calculation_summary = summarize_calculation(calculation_rows)
    write_csv(root / "08_reports" / "segmentation_table_like_presentation.csv", segmentation_summary["raw_presentation_rows"])
    write_csv(root / "08_reports" / "segmentation_table_ecpn_like_presentation.csv", segmentation_summary["raw_presentation_rows"])
    write_csv(root / "08_reports" / "segmentation_table_final_like_presentation.csv", segmentation_summary["final_presentation_rows"])
    write_csv(root / "08_reports" / "segmentation_summary_detailed.csv", segmentation_summary["detailed_rows"])
    write_csv(root / "08_reports" / "calculation_table_like_presentation.csv", calculation_summary["presentation_rows"])
    write_json(root / "08_reports" / "segmentation_summary.json", segmentation_summary)
    write_json(root / "08_reports" / "calculation_summary.json", calculation_summary)
    write_xlsx(root / "08_reports" / "test_report.xlsx", segmentation_summary, calculation_summary, segmentation_rows, calculation_rows, outliers)
    write_summary_markdown(root, diagnostics, tiles, segmentation_summary, calculation_summary, outliers, prepare_only=False)


def save_stage(stage_dir: Path, tile_id: str, mask: np.ndarray, image_bgr: np.ndarray) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(stage_dir / f"{tile_id}_mask.png", mask)
    imwrite_unicode(stage_dir / f"{tile_id}_overlay.png", overlay_mask(image_bgr, mask))


def segmentation_metrics(true_mask: np.ndarray, pred_mask: np.ndarray, object_iou_threshold: float) -> dict[str, Any]:
    true_bin = binarize(true_mask)
    pred_bin = binarize(pred_mask)
    if pred_bin.shape != true_bin.shape:
        pred_bin = cv2.resize(pred_bin, (true_bin.shape[1], true_bin.shape[0]), interpolation=cv2.INTER_NEAREST)

    tp = int(np.count_nonzero((true_bin > 0) & (pred_bin > 0)))
    fp = int(np.count_nonzero((true_bin == 0) & (pred_bin > 0)))
    fn = int(np.count_nonzero((true_bin > 0) & (pred_bin == 0)))
    tn = int(np.count_nonzero((true_bin == 0) & (pred_bin == 0)))
    values = metrics_from_confusion(tp, fp, fn)
    values["object_f1"] = object_f1_from_grain_regions(true_bin, pred_bin, threshold=object_iou_threshold)
    return {"values": values, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def metrics_from_confusion(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = safe_div(tp, tp + fp, empty_value=1.0)
    recall = safe_div(tp, tp + fn, empty_value=1.0)
    f1 = safe_div(2 * precision * recall, precision + recall, empty_value=1.0)
    iou = safe_div(tp, tp + fp + fn, empty_value=1.0)
    return {"f1": f1, "iou": iou, "precision": precision, "recall": recall}


def object_f1_from_grain_regions(true_boundary: np.ndarray, pred_boundary: np.ndarray, threshold: float) -> float:
    true_labels, true_count = grain_region_labels(true_boundary)
    pred_labels, pred_count = grain_region_labels(pred_boundary)
    if true_count == 0 and pred_count == 0:
        return 1.0
    if true_count == 0 or pred_count == 0:
        return 0.0

    pairs: list[tuple[float, int, int]] = []
    for pred_id in range(1, pred_count + 1):
        pred_region = pred_labels == pred_id
        pred_area = int(np.count_nonzero(pred_region))
        if pred_area == 0:
            continue
        overlapping_true_ids = [int(v) for v in np.unique(true_labels[pred_region]) if int(v) > 0]
        for true_id in overlapping_true_ids:
            true_region = true_labels == true_id
            intersection = int(np.count_nonzero(pred_region & true_region))
            union = pred_area + int(np.count_nonzero(true_region)) - intersection
            iou = safe_div(intersection, union)
            if iou >= threshold:
                pairs.append((iou, pred_id, true_id))

    pairs.sort(reverse=True)
    used_pred: set[int] = set()
    used_true: set[int] = set()
    matches = 0
    for _iou, pred_id, true_id in pairs:
        if pred_id in used_pred or true_id in used_true:
            continue
        used_pred.add(pred_id)
        used_true.add(true_id)
        matches += 1

    precision = safe_div(matches, pred_count)
    recall = safe_div(matches, true_count)
    return safe_div(2 * precision * recall, precision + recall)


def grain_region_labels(boundary: np.ndarray, min_area: int = 10) -> tuple[np.ndarray, int]:
    boundary = binarize(boundary)
    region_boundaries = boundary
    if np.mean(region_boundaries > 0) < 0.08:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        region_boundaries = cv2.dilate(region_boundaries, kernel, iterations=1)
        region_boundaries = cv2.morphologyEx(region_boundaries, cv2.MORPH_CLOSE, kernel, iterations=1)
    interiors = np.where(region_boundaries > 0, 0, 255).astype(np.uint8)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(interiors, 8)
    output = np.zeros_like(labels, dtype=np.int32)
    next_id = 0
    for label_id in range(1, labels_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        next_id += 1
        output[labels == label_id] = next_id
    return output, next_id


def calculation_metrics(mask: np.ndarray, microns_per_pixel: float, min_grain_size_um: float) -> dict[str, float]:
    grains, _labels, _map, _summary = calculate_grain_regions(mask, microns_per_pixel, min_grain_size_um)
    return {
        "grains": float(len(grains)),
        "mean_equivalent_diameter_um": mean_of(grains, "equivalent_diameter_um"),
        "mean_area_um2": mean_of(grains, "area_um2"),
        "mean_perimeter_um": mean_of(grains, "perimeter_um"),
    }


def calculation_errors(true_calc: dict[str, float], pred_calc: dict[str, float]) -> dict[str, float]:
    return {
        "grains_error_pct": percent_error(pred_calc["grains"], true_calc["grains"]),
        "mean_equivalent_diameter_error_pct": percent_error(
            pred_calc["mean_equivalent_diameter_um"],
            true_calc["mean_equivalent_diameter_um"],
        ),
        "mean_area_error_pct": percent_error(pred_calc["mean_area_um2"], true_calc["mean_area_um2"]),
        "mean_perimeter_error_pct": percent_error(pred_calc["mean_perimeter_um"], true_calc["mean_perimeter_um"]),
    }


def write_calculation_artifacts(
    root: Path,
    tile: Tile,
    true_mask: np.ndarray,
    pred_mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float,
    true_calc: dict[str, float],
    pred_calc: dict[str, float],
    calc_error: dict[str, float],
) -> None:
    calc_dir = root / "07_calculation"
    calc_dir.mkdir(parents=True, exist_ok=True)
    true_grains, true_labels, true_map, true_summary = calculate_grain_regions(true_mask, microns_per_pixel, min_grain_size_um)
    pred_grains, pred_labels, pred_map, pred_summary = calculate_grain_regions(pred_mask, microns_per_pixel, min_grain_size_um)

    imwrite_unicode(calc_dir / f"{tile.tile_id}_true_grain_labels.png", true_labels)
    imwrite_unicode(calc_dir / f"{tile.tile_id}_true_grain_map.png", true_map)
    imwrite_unicode(calc_dir / f"{tile.tile_id}_pred_grain_labels.png", pred_labels)
    imwrite_unicode(calc_dir / f"{tile.tile_id}_pred_grain_map.png", pred_map)
    write_json(
        calc_dir / f"{tile.tile_id}_calculation.json",
        {
            "tile": tile_to_row(tile),
            "true": true_calc,
            "pred": pred_calc,
            "error_pct": calc_error,
            "true_summary": true_summary,
            "pred_summary": pred_summary,
            "true_grain_count": len(true_grains),
            "pred_grain_count": len(pred_grains),
        },
    )


def detect_outlier(
    tile: Tile,
    segmentation_source: str,
    final_metrics: dict[str, float],
    calc_error: dict[str, float],
) -> dict[str, Any] | None:
    reasons: list[str] = []
    if final_metrics["f1"] < 0.60:
        reasons.append(f"low final F1={final_metrics['f1']:.3f}")
    if final_metrics["iou"] < 0.45:
        reasons.append(f"low final IoU={final_metrics['iou']:.3f}")
    for key, value in calc_error.items():
        if abs(float(value)) > 50.0:
            reasons.append(f"large {key}={value:.1f}%")
    if not reasons:
        return None

    explanation = explain_outlier(final_metrics, calc_error)
    return {
        **tile_to_row(tile),
        "reasons": "; ".join(reasons),
        "possible_reason": explanation,
    }


def explain_outlier(final_metrics: dict[str, float], calc_error: dict[str, float]) -> str:
    if final_metrics["recall"] < 0.55:
        return "Many true boundaries are missing; likely low contrast, tile-edge truncation, or overly aggressive branch removal."
    if final_metrics["precision"] < 0.55:
        return "Many extra boundaries are present; likely cracks/noise were segmented as grain boundaries."
    if abs(calc_error.get("grains_error_pct", 0.0)) > 50.0:
        return "Grain topology changed strongly; incomplete or over-completed boundaries split/merged multiple grains."
    return "The pixel metrics are acceptable but grain-level calculation drifted; inspect closure of boundaries and edge grains."


def summarize_segmentation(
    rows: list[dict[str, Any]],
    raw_confusions: list[dict[str, int]],
    final_confusions: list[dict[str, int]],
) -> dict[str, Any]:
    raw_global = global_metrics(raw_confusions)
    final_global = global_metrics(final_confusions)
    raw_macro = macro_metrics(rows, "raw")
    final_macro = macro_metrics(rows, "final")
    raw_presentation_rows = [
        {"metric": "F1-score", "value": percent(raw_macro["f1"])},
        {"metric": "IoU", "value": percent(raw_macro["iou"])},
        {"metric": "Precision", "value": percent(raw_macro["precision"])},
        {"metric": "Recall", "value": percent(raw_macro["recall"])},
        {"metric": "Object F1", "value": percent(raw_macro["object_f1"])},
    ]
    final_presentation_rows = [
        {"metric": "F1-score", "value": percent(final_macro["f1"])},
        {"metric": "IoU", "value": percent(final_macro["iou"])},
        {"metric": "Precision", "value": percent(final_macro["precision"])},
        {"metric": "Recall", "value": percent(final_macro["recall"])},
        {"metric": "Object F1", "value": percent(final_macro["object_f1"])},
    ]
    detailed_rows = []
    for metric in ("f1", "iou", "precision", "recall", "object_f1"):
        detailed_rows.append(
            {
                "metric": metric,
                "raw_macro": raw_macro[metric],
                "final_macro": final_macro[metric],
                "raw_global": raw_global.get(metric, ""),
                "final_global": final_global.get(metric, ""),
            }
        )
    return {
        "presentation_rows": raw_presentation_rows,
        "raw_presentation_rows": raw_presentation_rows,
        "final_presentation_rows": final_presentation_rows,
        "detailed_rows": detailed_rows,
        "raw_macro": raw_macro,
        "final_macro": final_macro,
        "raw_global": raw_global,
        "final_global": final_global,
    }


def summarize_calculation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_grains = sum(float(row["true_grains"]) for row in rows)
    pred_grains = sum(float(row["pred_grains"]) for row in rows)
    true_diameter = weighted_mean(rows, "true_mean_equivalent_diameter_um", "true_grains")
    pred_diameter = weighted_mean(rows, "pred_mean_equivalent_diameter_um", "pred_grains")
    true_area = weighted_mean(rows, "true_mean_area_um2", "true_grains")
    pred_area = weighted_mean(rows, "pred_mean_area_um2", "pred_grains")
    true_perimeter = weighted_mean(rows, "true_mean_perimeter_um", "true_grains")
    pred_perimeter = weighted_mean(rows, "pred_mean_perimeter_um", "pred_grains")
    presentation_rows = [
        {
            "metric": "Количество зерен",
            "reference": fmt_int(true_grains),
            "calculated": fmt_int(pred_grains),
            "error": signed_percent_error(pred_grains, true_grains),
        },
        {
            "metric": "Средний экв. диаметр",
            "reference": f"{true_diameter:.1f} мкм",
            "calculated": f"{pred_diameter:.1f} мкм",
            "error": signed_percent_error(pred_diameter, true_diameter),
        },
        {
            "metric": "Средняя площадь",
            "reference": f"{true_area:.1f} мкм2",
            "calculated": f"{pred_area:.1f} мкм2",
            "error": signed_percent_error(pred_area, true_area),
        },
        {
            "metric": "Средний периметр",
            "reference": f"{true_perimeter:.1f} мкм",
            "calculated": f"{pred_perimeter:.1f} мкм",
            "error": signed_percent_error(pred_perimeter, true_perimeter),
        },
    ]
    return {
        "presentation_rows": presentation_rows,
        "numeric": {
            "true_grains": true_grains,
            "pred_grains": pred_grains,
            "true_mean_equivalent_diameter_um": true_diameter,
            "pred_mean_equivalent_diameter_um": pred_diameter,
            "true_mean_area_um2": true_area,
            "pred_mean_area_um2": pred_area,
            "true_mean_perimeter_um": true_perimeter,
            "pred_mean_perimeter_um": pred_perimeter,
        },
    }


def write_xlsx(
    path: Path,
    segmentation_summary: dict[str, Any],
    calculation_summary: dict[str, Any],
    segmentation_rows: list[dict[str, Any]],
    calculation_rows: list[dict[str, Any]],
    outliers: list[dict[str, Any]],
) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Segmentation"
    append_table(ws, segmentation_summary["raw_presentation_rows"])
    ws2 = wb.create_sheet("Calculation")
    append_table(ws2, calculation_summary["presentation_rows"])
    ws3 = wb.create_sheet("Segmentation final")
    append_table(ws3, segmentation_summary["final_presentation_rows"])
    ws4 = wb.create_sheet("Segmentation detail")
    append_table(ws4, segmentation_rows)
    ws5 = wb.create_sheet("Calculation detail")
    append_table(ws5, calculation_rows)
    ws6 = wb.create_sheet("Outliers")
    append_table(ws6, outliers)
    for sheet in wb.worksheets:
        style_sheet(sheet)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def append_table(ws, rows: list[dict[str, Any]]) -> None:
    if not rows:
        ws.append(["No rows"])
        return
    headers = list(rows[0].keys())
    ws.append(headers)
    for row in rows:
        ws.append([row.get(header, "") for header in headers])


def style_sheet(ws) -> None:
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for column_cells in ws.columns:
        max_len = 0
        column = column_cells[0].column
        for cell in column_cells:
            max_len = max(max_len, len(str(cell.value or "")))
        ws.column_dimensions[get_column_letter(column)].width = min(max(12, max_len + 2), 48)


def write_summary_markdown(
    root: Path,
    diagnostics: dict[str, Any],
    tiles: list[Tile],
    segmentation_summary: dict[str, Any] | None,
    calculation_summary: dict[str, Any] | None,
    outliers: list[dict[str, Any]],
    prepare_only: bool,
) -> None:
    lines: list[str] = []
    lines.append("# ECPN pair fragment test")
    lines.append("")
    lines.append(f"Root: `{root}`")
    lines.append(f"Fragments: {len(tiles)}")
    lines.append(f"Mask preparation preview: `01_mask_preparation/mask_preparation_contact_sheet.png`")
    lines.append(f"Calibration: {diagnostics['calibration']['note']}")
    lines.append(f"Microns per pixel: {diagnostics['calibration']['microns_per_pixel']:.6f}")
    lines.append("")
    lines.append("## Mask preparation")
    mp = diagnostics["mask_preparation"]
    lines.append(f"- Boundary kind: {mp['boundary_kind']}")
    lines.append(f"- Raw boundary pixels: {mp['raw_boundary_pixels']}")
    lines.append(f"- Clean boundary pixels: {mp['clean_boundary_pixels']}")
    lines.append(f"- Scale bar: {mp['scale_bar']}")
    lines.append(f"- Filled small non-grain regions: {mp['filled_small_background_regions']}")
    if prepare_only:
        lines.append("")
        lines.append("Prepare-only run: ECPN was not executed.")
        (root / "08_reports" / "summary.md").write_text("\n".join(lines), encoding="utf-8-sig")
        return

    lines.append("")
    lines.append("## Segmentation table: raw ECPN")
    for row in segmentation_summary["raw_presentation_rows"]:
        lines.append(f"- {row['metric']}: {row['value']}")
    lines.append("")
    lines.append("## Final mask after completion and two prune steps")
    for row in segmentation_summary["final_presentation_rows"]:
        lines.append(f"- {row['metric']}: {row['value']}")
    lines.append("")
    lines.append("## Calculation table")
    for row in calculation_summary["presentation_rows"]:
        lines.append(f"- {row['metric']}: эталон {row['reference']}, расчёт {row['calculated']}, ошибка {row['error']}")
    lines.append("")
    lines.append(f"## Outliers: {len(outliers)}")
    for row in outliers[:20]:
        lines.append(f"- {row['tile_id']}: {row['reasons']} ({row['possible_reason']})")
    (root / "08_reports" / "summary.md").write_text("\n".join(lines), encoding="utf-8-sig")


def write_outlier_montage(
    root: Path,
    tile: Tile,
    image_1: np.ndarray,
    image_2: np.ndarray,
    true_mask: np.ndarray,
    raw_mask: np.ndarray,
    final_mask: np.ndarray,
    outlier: dict[str, Any],
) -> None:
    panels = [
        add_label(image_1, "image_1"),
        add_label(image_2, "image_2"),
        add_label(gray_to_bgr(true_mask), "true"),
        add_label(gray_to_bgr(raw_mask), "raw"),
        add_label(gray_to_bgr(final_mask), "final"),
        add_label(diff_map(true_mask, final_mask), "diff"),
    ]
    montage = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    imwrite_unicode(root / "09_debug_outliers" / f"{tile.tile_id}_montage.png", montage)
    write_json(root / "09_debug_outliers" / f"{tile.tile_id}_outlier.json", outlier)


def image_stats(image: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return {
        "shape": [int(value) for value in image.shape],
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        "min": int(gray.min()),
        "max": int(gray.max()),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "dark_px_lt_64": int(np.count_nonzero(gray < 64)),
        "bright_px_gt_191": int(np.count_nonzero(gray > 191)),
    }


def make_mask_contact_sheet(gray: np.ndarray, raw: np.ndarray, no_scale: np.ndarray, clean: np.ndarray) -> np.ndarray:
    panels = [
        add_label(gray_to_bgr(gray), "original gray"),
        add_label(gray_to_bgr(raw), "boundary raw"),
        add_label(gray_to_bgr(no_scale), "scale removed"),
        add_label(gray_to_bgr(clean), "clean boundary"),
    ]
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask_bin = cv2.dilate((binarize(mask) > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    overlay = image_bgr.copy()
    overlay[mask_bin] = (0, 255, 255)
    return cv2.addWeighted(image_bgr, 0.55, overlay, 0.45, 0)


def diff_map(true_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    true_bin = binarize(true_mask) > 0
    pred_bin = binarize(pred_mask) > 0
    if pred_bin.shape != true_bin.shape:
        pred_bin = cv2.resize(pred_bin.astype(np.uint8), (true_bin.shape[1], true_bin.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    view = np.zeros((*true_bin.shape, 3), dtype=np.uint8)
    view[true_bin & pred_bin] = (255, 255, 255)
    view[(~true_bin) & pred_bin] = (0, 0, 255)
    view[true_bin & (~pred_bin)] = (255, 0, 0)
    return view


def add_label(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    if out.ndim == 2:
        out = gray_to_bgr(out)
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def gray_to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def binarize(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return np.where(mask >= 128, 255, 0).astype(np.uint8)


def global_metrics(confusions: list[dict[str, int]]) -> dict[str, float]:
    tp = sum(item["tp"] for item in confusions)
    fp = sum(item["fp"] for item in confusions)
    fn = sum(item["fn"] for item in confusions)
    return metrics_from_confusion(tp, fp, fn)


def macro_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    return {
        metric: float(np.mean([float(row[f"{prefix}_{metric}"]) for row in rows])) if rows else 0.0
        for metric in ("f1", "iou", "precision", "recall", "object_f1")
    }


def weighted_mean(rows: list[dict[str, Any]], value_key: str, weight_key: str) -> float:
    total_weight = sum(float(row[weight_key]) for row in rows)
    if total_weight <= 0:
        return 0.0
    return sum(float(row[value_key]) * float(row[weight_key]) for row in rows) / total_weight


def mean_of(items: list[dict[str, Any]], key: str) -> float:
    values = [float(item.get(key, 0.0) or 0.0) for item in items]
    return float(np.mean(values)) if values else 0.0


def percent_error(calculated: float, reference: float) -> float:
    if abs(reference) < 1e-12:
        return 0.0 if abs(calculated) < 1e-12 else math.inf
    return float((calculated - reference) / reference * 100.0)


def signed_percent_error(calculated: float, reference: float) -> str:
    error = percent_error(calculated, reference)
    if math.isinf(error):
        return "inf"
    return f"{error:+.1f}%"


def safe_div(numerator: float, denominator: float, empty_value: float = 0.0) -> float:
    if abs(denominator) < 1e-12:
        return empty_value
    return float(numerator / denominator)


def percent(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def fmt_int(value: float) -> str:
    return str(int(round(value)))


def tile_to_row(tile: Tile) -> dict[str, Any]:
    return {
        "tile_id": tile.tile_id,
        "index": tile.index,
        "row": tile.row,
        "col": tile.col,
        "x": tile.x,
        "y": tile.y,
        "width": tile.width,
        "height": tile.height,
    }


def prefixed(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
