from __future__ import annotations

import json
import shutil
import uuid
import hashlib
from datetime import datetime, timezone
from io import BytesIO
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sqlalchemy import func, select

from .config import FRONTEND_DIR, FRONTEND_ORIGINS, OUTPUT_DIR, SAMPLE_IMAGE, SAMPLE_MASK, ensure_runtime_dirs
from .data_preparation import load_image_paths, prepare_images, prepare_video
from .database import Analysis, Deposit, ModelVersion, TrainingJob, SessionLocal, clear_database, get_or_create_deposit, init_db, replace_grains, upsert_analysis
from .ecpn import ECPNInferenceError, get_segmenter
from .grain_graph import build_probability_rag_boundaries
from .grain_metrics import SIZE_CLASS_BUCKETS, _roi_inner_perimeter, calculate_grain_parameters, calculate_grain_regions, fill_small_grains_on_mask
from .image_io import imread_unicode, imwrite_unicode, try_imread_unicode
from .image_ops import skeletonize
from .probability_io import (
    agreement_statistics,
    coverage_statistics,
    effective_response_map,
    load_response_map,
    save_response_map,
)
from .quality_control import build_quality_control, unavailable_quality_control
from .model_registry import (
    activate_model_version,
    create_training_job,
    ensure_default_model_versions,
    serialize_model_version,
    serialize_training_job,
)
from .minimum_size_filter import merge_regions_below_diameter
from .one_click_pipeline import build_one_click_grain_map
from .postprocess import (
    complete_boundary_lines,
    complete_boundary_lines_probability,
    get_completion_methods,
    prune_dangling_branches,
    remove_cracks,
    thin_continuous_boundaries,
)
from .tasks import enqueue_fine_tune_job, mark_job_queue_error

app = FastAPI(title="ECPN Grain Size Analysis")

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def ensure_dirs_middleware(request, call_next):
    ensure_runtime_dirs()
    return await call_next(request)


app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.on_event("startup")
def startup() -> None:
    ensure_runtime_dirs()
    init_db()
    with SessionLocal() as session:
        ensure_default_model_versions(session)


@app.get("/health")
def health():
    ensure_runtime_dirs()
    diagnostics = get_segmenter().model_diagnostics()
    return {
        "ok": True,
        "sample_image": SAMPLE_IMAGE.exists(),
        "sample_mask": SAMPLE_MASK.exists(),
        "sample_ready": SAMPLE_IMAGE.exists() and SAMPLE_MASK.exists(),
        "model_ready": diagnostics["model_ready"],
        "ecpn_device": diagnostics["device"],
        "ecpn_runtime": diagnostics.get("runtime_kind", "unknown"),
        "last_model_error": diagnostics["last_error"],
    }


@app.post("/process")
def process_image(
    calibration: str = Form(...),
    image: UploadFile | None = File(None),
    images: list[UploadFile] | None = File(None),
    video: UploadFile | None = File(None),
):
    ensure_runtime_dirs()
    run_id = uuid.uuid4().hex

    try:
        calibration_data = json.loads(calibration)
        data_mode = str(calibration_data.get("mode", "single"))
        deposit_name = str(calibration_data.get("depositName", "")).strip()
        line = calibration_data["line"]
        line_um = float(calibration_data["microns"])
        has_sample_rotation = bool(calibration_data.get("hasSampleRotation", False))
        angle_step_deg = float(calibration_data.get("angleStepDeg", 0.0) or 0.0)
        video_frame_count = int(calibration_data.get("videoFrameCount", 7) or 7)
        alignment_strategy = _normalize_alignment_strategy(calibration_data.get("alignmentStrategy"))
        segmentation_strategy = _normalize_segmentation_strategy(calibration_data.get("segmentationStrategy"))
        segmentation_threshold = _ecpn_threshold_from_control(
            calibration_data,
            "segmentationSensitivity",
            "segmentationThreshold",
        )
        quality_options = _normalize_quality_options(calibration_data.get("qualityOptions"))
        line_px = float(np.hypot(line["x2"] - line["x1"], line["y2"] - line["y1"]))
        if not isfinite(line_px) or line_px <= 0:
            raise ValueError
        microns_per_pixel, min_grain_size_um = _grain_scale(line_um / line_px, calibration_data)
        if (
            not isfinite(angle_step_deg)
            or video_frame_count <= 0
            or video_frame_count > 360
            or not 1 <= len(deposit_name) <= 255
        ):
            raise ValueError
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Проверьте калибровку, месторождение, чувствительность ECPN и количество видеокадров (от 1 до 360).") from exc

    source_hash = _source_hash(data_mode, image, images, video)
    try:
        prepared, source_file_urls = _prepare_uploaded_data(
            run_id=run_id,
            data_mode=data_mode,
            image=image,
            images=images,
            video=video,
            has_sample_rotation=has_sample_rotation,
            angle_step_deg=angle_step_deg,
            video_frame_count=video_frame_count,
            alignment_strategy=alignment_strategy,
        )
    except HTTPException:
        _discard_failed_run(run_id)
        raise
    except Exception as exc:
        _discard_failed_run(run_id)
        if data_mode == "video":
            detail = f"Не удалось подготовить и совместить видео. {str(exc).strip()}"
        else:
            detail = "Не удалось прочитать и подготовить загруженные изображения."
        raise HTTPException(status_code=400, detail=detail) from exc
    image_bgr = prepared.analysis_image
    prepared_image_urls = _save_prepared_images(run_id, prepared)
    reliable_roi = _reliable_analysis_roi(prepared.valid_masks, image_bgr.shape[:2])
    reliable_roi_path = _run_output_dir(run_id) / "analysis_roi_mask.png"
    reliable_roi_perimeter = _roi_inner_perimeter(reliable_roi, thickness_px=3)
    reliable_roi_perimeter_path = _run_output_dir(run_id) / "analysis_roi_perimeter.png"
    imwrite_unicode(reliable_roi_path, reliable_roi)
    imwrite_unicode(reliable_roi_perimeter_path, reliable_roi_perimeter)
    prepared.stats["analysis_roi_url"] = _output_url(reliable_roi_path)
    prepared.stats["analysis_roi_perimeter_url"] = _output_url(reliable_roi_perimeter_path)
    prepared.stats["analysis_roi_ratio"] = round(float(np.count_nonzero(reliable_roi)) / float(reliable_roi.size), 6)
    prepared.stats.update(coverage_statistics(prepared.valid_masks, image_bgr.shape[:2]))
    try:
        segmentation = _segment_prepared_images(
            prepared,
            segmentation_strategy,
            threshold=segmentation_threshold,
        )
    except ECPNInferenceError as exc:
        _discard_failed_run(run_id)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ecpn_inference_failed",
                "message": "Нейросетевая модель ECPN не смогла обработать изображения. Проверьте целостность модели и повторите запуск.",
                "technical_details": str(exc),
            },
        ) from exc
    if data_mode == "video":
        prepared.stats["video_frame_exports"] = _save_video_frame_exports(run_id, prepared)
    raw_mask = segmentation.binary
    segmentation_source = segmentation.source
    probability_map = segmentation.probability
    agreement_map = segmentation.agreement

    raw_mask = raw_mask.copy()
    raw_mask[reliable_roi == 0] = 0
    raw_mask[reliable_roi_perimeter > 0] = 255
    run_dir = _run_output_dir(run_id)
    raw_path = run_dir / "raw_mask.png"
    prepared_image_path = run_dir / "analysis_image.png"
    probability_path = run_dir / "ecpn_probability.png"
    agreement_path = run_dir / "ecpn_agreement.png"
    imwrite_unicode(raw_path, raw_mask)
    imwrite_unicode(prepared_image_path, image_bgr)
    save_response_map(probability_path, probability_map, reliable_roi)
    probability_url = _output_url(probability_path)
    agreement_url = None
    if agreement_map is not None:
        save_response_map(agreement_path, agreement_map, reliable_roi)
        agreement_url = _output_url(agreement_path)
    prepared.stats["ecpn_group_count"] = int(segmentation.group_count)
    prepared.stats["ecpn_threshold"] = float(segmentation.threshold)
    prepared.stats["agreement_stats"] = agreement_statistics(
        agreement_map,
        probability_map,
        threshold=segmentation.threshold,
        group_count=segmentation.group_count,
    )

    initial = _write_step_result(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask_path=raw_path,
        mask=raw_mask,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        operation="ecpn",
        label="ECPN",
        alignment=prepared.stats,
        segmentation_source=segmentation_source,
        calculate=False,
        quality_options=quality_options,
        probability_map=probability_map,
        agreement_map=agreement_map,
        ecpn_threshold=segmentation.threshold,
    )
    source_name = _source_name(data_mode, image, images, video)
    initial["applied_settings"] = {
        "segmentation_strategy": segmentation_strategy,
        "segmentation_threshold": float(segmentation.threshold),
        "segmentation_sensitivity": round(1.0 - float(segmentation.threshold), 6),
        "video_frame_count": int(video_frame_count),
        "alignment_strategy": alignment_strategy,
        "min_grain_size_um": float(min_grain_size_um),
    }
    initial["input_mask_url"] = None
    initial_step = _analysis_step_entry(
        initial,
        sequence=1,
        input_mask_url=None,
        parent_step_id=None,
    )
    with SessionLocal() as session:
        deposit = get_or_create_deposit(session, deposit_name)
        upsert_analysis(
            session,
            run_id,
            deposit_id=deposit.id,
            source_name=source_name,
            source_hash=source_hash,
            segmentation_source=segmentation_source,
            prepared_image_url=_output_url(prepared_image_path),
            raw_mask_url=_output_url(raw_path),
            current_mask_url=initial.get("mask_url") or "",
            source_file_urls=source_file_urls,
            prepared_image_urls=prepared_image_urls,
            artifact_urls=_artifact_urls_from_result(initial),
            calibration={
                "line": line,
                "microns": line_um,
                "line_px": line_px,
                "microns_per_pixel": microns_per_pixel,
                "min_grain_size_um": min_grain_size_um,
                "data_mode": data_mode,
                "has_sample_rotation": has_sample_rotation,
                "angle_step_deg": angle_step_deg,
                "video_frame_count": video_frame_count,
                "alignment_strategy": alignment_strategy,
                "segmentation_strategy": segmentation_strategy,
                "segmentation_threshold": segmentation_threshold,
            },
            postprocess_settings={
                "steps": [initial_step],
                "alignment": prepared.stats,
                "ecpn_threshold": float(segmentation.threshold),
                "completion_options": _normalize_completion_options(calibration_data.get("completionOptions")),
                "prune_options": _normalize_prune_options(calibration_data.get("pruneOptions")),
                "crack_options": _normalize_crack_options(calibration_data.get("crackOptions")),
                "quality_options": quality_options,
                "remove_cracks": bool(calibration_data.get("removeCracks", True)),
            },
            microns_per_pixel=microns_per_pixel,
            min_grain_size_um=min_grain_size_um,
            status="ecpn",
            metrics=initial["metrics"],
            grain_summary=initial["grain_summary"],
            classification=[],
        )
        session.commit()

    return {
        "id": run_id,
        "deposit_name": deposit_name,
        "source_hash": source_hash,
        "segmentation_source": segmentation_source,
        "prepared_image_url": _output_url(prepared_image_path),
        "raw_mask_url": _output_url(raw_path),
        "source_file_urls": source_file_urls,
        "prepared_image_urls": prepared_image_urls,
        "alignment": prepared.stats,
        "probability_url": probability_url,
        "agreement_url": agreement_url,
        "agreement_stats": prepared.stats["agreement_stats"],
        "ecpn_threshold": float(segmentation.threshold),
        "operation_history": [initial_step],
        **initial,
    }


@app.post("/process-sample")
def process_sample(calibration: dict):
    missing = [str(path) for path in (SAMPLE_IMAGE, SAMPLE_MASK) if not path.exists()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"code": "sample_data_unavailable", "missing": missing},
        )
    try:
        line = calibration["line"]
        line_um = float(calibration["microns"])
        remove_cracks_enabled = bool(calibration.get("removeCracks", True))
        completion_options = _normalize_completion_options(calibration.get("completionOptions"))
        crack_options = _normalize_crack_options(calibration.get("crackOptions"))
        quality_options = _normalize_quality_options(calibration.get("qualityOptions"))
        segmentation_threshold = _ecpn_threshold_from_control(
            calibration,
            "segmentationSensitivity",
            "segmentationThreshold",
        )
        line_px = float(np.hypot(line["x2"] - line["x1"], line["y2"] - line["y1"]))
        if not isfinite(line_px) or line_px <= 0:
            raise ValueError
        microns_per_pixel, min_grain_size_um = _grain_scale(line_um / line_px, calibration)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail="Calibration line and microns must be positive") from exc

    run_id = "sample"
    image_bgr = try_imread_unicode(SAMPLE_IMAGE, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=503, detail={"code": "sample_data_unavailable", "unreadable": [str(SAMPLE_IMAGE)]})
    try:
        raw_mask, segmentation_source = get_segmenter().segment(
            SAMPLE_IMAGE,
            threshold=segmentation_threshold,
        )
    except ECPNInferenceError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ecpn_inference_failed",
                "message": "Нейросетевая модель ECPN не смогла обработать контрольный образец. Проверьте целостность модели и повторите запуск.",
                "technical_details": str(exc),
            },
        ) from exc
    run_dir = _run_output_dir(run_id)
    raw_path = run_dir / "raw_mask.png"
    prepared_image_path = run_dir / "analysis_image.png"
    imwrite_unicode(raw_path, raw_mask)
    imwrite_unicode(prepared_image_path, image_bgr)
    variants = _process_mask_variants(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask=raw_mask,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        remove_cracks_enabled=remove_cracks_enabled,
        completion_options=completion_options,
        crack_options=crack_options,
        quality_options=quality_options,
    )
    default_variant = variants[0]

    return {
        "id": run_id,
        "segmentation_source": segmentation_source,
        "completion_methods": get_completion_methods(),
        "default_variant_id": default_variant["variant_id"],
        "alignment": {
            "input_images": 1,
            "has_sample_rotation": False,
            "prepared_size": {"width": int(image_bgr.shape[1]), "height": int(image_bgr.shape[0])},
        },
        "variants": variants,
        **_top_level_variant_fields(default_variant),
    }


@app.post("/reprocess")
def reprocess_masks(settings: dict):
    try:
        run_id = str(settings["id"])
        microns_per_pixel, min_grain_size_um = _grain_scale(settings["micronsPerPixel"], settings)
        remove_cracks_enabled = bool(settings.get("removeCracks", True))
        completion_options = _normalize_completion_options(settings.get("completionOptions"))
        crack_options = _normalize_crack_options(settings.get("crackOptions"))
        quality_options = _normalize_quality_options(settings.get("qualityOptions"))
        if not run_id:
            raise ValueError
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid reprocess settings") from exc

    run_dir = _run_output_dir(run_id)
    raw_path = run_dir / "raw_mask.png"
    prepared_image_path = run_dir / "analysis_image.png"
    if not raw_path.exists() or not prepared_image_path.exists():
        raise HTTPException(status_code=404, detail="Saved run files were not found")

    raw_mask = try_imread_unicode(raw_path, cv2.IMREAD_GRAYSCALE)
    image_bgr = try_imread_unicode(prepared_image_path, cv2.IMREAD_COLOR)
    if raw_mask is None or image_bgr is None:
        raise HTTPException(status_code=404, detail="Saved run files could not be opened")

    variants = _process_mask_variants(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask=raw_mask,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        remove_cracks_enabled=remove_cracks_enabled,
        completion_options=completion_options,
        crack_options=crack_options,
        quality_options=quality_options,
    )
    default_variant = variants[0]

    return {
        "id": run_id,
        "completion_methods": get_completion_methods(),
        "default_variant_id": default_variant["variant_id"],
        "alignment": {
            "prepared_size": {"width": int(image_bgr.shape[1]), "height": int(image_bgr.shape[0])},
        },
        "variants": variants,
        **_top_level_variant_fields(default_variant),
    }


@app.post("/pipeline-step")
def pipeline_step(settings: dict):
    try:
        run_id = str(settings["id"])
        operation = str(settings["operation"])
        current_mask_url = str(settings["currentMaskUrl"])
        microns_per_pixel, min_grain_size_um = _grain_scale(settings["micronsPerPixel"], settings)
        completion_options = _normalize_completion_options(settings.get("completionOptions"))
        crack_options = _normalize_crack_options(settings.get("crackOptions"))
        prune_options = _normalize_prune_options(settings.get("pruneOptions"))
        thinning_options = _normalize_thinning_options(settings.get("thinningOptions"))
        quality_options = _normalize_quality_options(settings.get("qualityOptions"))
        probability_options = _normalize_probability_completion_options(
            settings.get("probabilityOptions") or settings.get("completionOptions")
        )
        grain_graph_options = _normalize_grain_graph_options(
            settings.get("grainGraphOptions") or settings.get("probabilityOptions")
        )
        probability_threshold = _ecpn_threshold_from_control(
            settings,
            "probabilitySensitivity",
            "probabilityThreshold",
        )
        if not run_id:
            raise ValueError
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid pipeline step settings") from exc

    run_dir = _run_output_dir(run_id)
    image_path = run_dir / "analysis_image.png"
    raw_mask_path = run_dir / "raw_mask.png"
    current_mask_path = _owned_output_path(run_dir, current_mask_url)
    if not image_path.exists() or not raw_mask_path.exists() or not current_mask_path.exists():
        raise HTTPException(status_code=404, detail="Saved pipeline files were not found")

    image_bgr = try_imread_unicode(image_path, cv2.IMREAD_COLOR)
    current_mask = _read_boundary_mask_from_url(current_mask_url)
    raw_mask = try_imread_unicode(raw_mask_path, cv2.IMREAD_GRAYSCALE)
    if image_bgr is None or current_mask is None or raw_mask is None:
        raise HTTPException(status_code=404, detail="Saved pipeline files could not be opened")

    roi_path = run_dir / "analysis_roi_mask.png"
    perimeter_path = run_dir / "analysis_roi_perimeter.png"
    probability_path = run_dir / "ecpn_probability.png"
    agreement_path = run_dir / "ecpn_agreement.png"
    roi_mask = try_imread_unicode(roi_path, cv2.IMREAD_GRAYSCALE)
    roi_perimeter = try_imread_unicode(perimeter_path, cv2.IMREAD_GRAYSCALE)
    probability_map = load_response_map(probability_path, current_mask.shape[:2])
    agreement_map = load_response_map(agreement_path, current_mask.shape[:2])
    saved_alignment, saved_threshold = _saved_probability_context(run_id)
    if "probabilitySensitivity" not in settings and "probabilityThreshold" not in settings:
        probability_threshold = saved_threshold

    stats: dict = {}
    calculate = False
    label = operation
    if operation == "threshold_ecpn":
        if probability_map is None:
            raise HTTPException(status_code=409, detail="Для этого анализа карта силы ответа ECPN недоступна")
        next_mask = np.where(probability_map >= probability_threshold, 255, 0).astype(np.uint8)
        if roi_mask is not None:
            next_mask[roi_mask == 0] = 0
        if roi_perimeter is not None:
            next_mask[roi_perimeter > 0] = 255
        stats = {
            "method": "ecpn_probability_threshold",
            "threshold": round(probability_threshold, 4),
            "sensitivity": round(1.0 - probability_threshold, 4),
        }
        label = "Чувствительность ECPN"
    elif operation == "fill_small":
        next_mask, stats, _ = merge_regions_below_diameter(
            current_mask,
            microns_per_pixel,
            min_grain_size_um,
            roi_mask=roi_mask,
            probability_map=probability_map,
            boundary_thickness_px=prune_options["thickness_px"],
        )
        label = "Объединение мелких зёрен"
    elif operation == "thin":
        next_mask, stats = thin_continuous_boundaries(current_mask, **thinning_options)
        label = "Утоньшение"
    elif operation == "prune":
        pruned_mask, stats = prune_dangling_branches(
            current_mask,
            max_branch_length=prune_options["max_branch_length"],
            thickness_px=prune_options["thickness_px"],
            skeleton_method=thinning_options["skeleton_method"],
        )
        next_mask, size_stats, _ = merge_regions_below_diameter(
            pruned_mask,
            microns_per_pixel,
            min_grain_size_um,
            roi_mask=roi_mask,
            probability_map=probability_map,
            boundary_thickness_px=prune_options["thickness_px"],
        )
        size_filter_method = size_stats.pop("method", "")
        stats.update(size_stats)
        stats["size_filter_method"] = size_filter_method
        label = "Обрезка ветвей и мелких зёрен"
    elif operation == "remove_cracks":
        next_mask, stats = remove_cracks(
            image_bgr,
            current_mask,
            color_threshold=crack_options["color_threshold"],
            majority=crack_options["majority"],
        )
        label = "Удаление трещин"
    elif operation == "complete":
        if probability_map is not None and raw_mask is not None:
            effective_probability = effective_response_map(probability_map, raw_mask, current_mask)
            next_mask, stats = complete_boundary_lines_probability(
                current_mask,
                effective_probability,
                preserve_mask=roi_perimeter,
                thickness_px=completion_options["thickness_px"],
                directional_length=completion_options["directional_length"],
                **probability_options,
            )
            stats["method"] = "ecpn_probability_geodesic"
            label = "Геодезическое достраивание ECPN (A*)"
        else:
            next_mask, stats = complete_boundary_lines(
                current_mask,
                "combined",
                **completion_options,
            )
            stats["method"] = "straight_fallback_for_legacy_analysis"
            label = "Достраивание старого анализа"
    elif operation == "one_click":
        if probability_map is None or roi_mask is None:
            raise HTTPException(
                status_code=409,
                detail="Для этого анализа полная карта силы ECPN или надёжная рабочая область недоступна",
            )
        next_mask, stats = build_one_click_grain_map(
            probability_map,
            roi_mask,
            roi_perimeter,
            microns_per_pixel=microns_per_pixel,
            min_grain_size_um=min_grain_size_um,
        )
        calculate = False
        label = "Автоматическая подготовка границ"
    elif operation == "grain_map":
        if probability_map is not None and raw_mask is not None and roi_mask is not None:
            effective_probability = effective_response_map(probability_map, raw_mask, current_mask)
            next_mask, _region_labels, stats = build_probability_rag_boundaries(
                effective_probability,
                roi_mask,
                **grain_graph_options,
            )
            stats["roi_perimeter_protected"] = roi_perimeter is not None
        else:
            cycle_mask, cycle_stats = prune_dangling_branches(
                current_mask,
                max_branch_length=prune_options["max_branch_length"],
                thickness_px=prune_options["thickness_px"],
                skeleton_method=thinning_options["skeleton_method"],
            )
            next_mask = cycle_mask
            stats = {
                **cycle_stats,
                "method": "closed_ecpn_cycles_legacy",
                "roi_perimeter_protected": roi_perimeter is not None,
            }
        if roi_mask is not None:
            next_mask[roi_mask == 0] = 0
        if roi_perimeter is not None:
            next_mask[roi_perimeter > 0] = 255
        calculate = True
        label = "Карта зёрен по замкнутым границам"
    elif operation == "calculate":
        next_mask = current_mask
        calculate = True
        stats = {"enabled": True}
        label = "Расчёт"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported operation: {operation}")

    result = _write_step_result(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask_path=raw_mask_path,
        mask=next_mask,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        operation=operation,
        label=label,
        calculate=calculate,
        step_stats=stats,
        previous_mask=current_mask,
        quality_options=quality_options,
        alignment=saved_alignment,
        probability_map=probability_map,
        agreement_map=agreement_map,
        ecpn_threshold=probability_threshold,
    )
    result["applied_settings"] = {
        "completion_options": completion_options if operation == "complete" else None,
        "crack_options": crack_options if operation == "remove_cracks" else None,
        "prune_options": prune_options if operation == "prune" else None,
        "probability_options": probability_options if operation == "complete" else None,
        "grain_graph_options": grain_graph_options if operation == "grain_map" else None,
        "one_click_options": {
            "strong_threshold": stats.get("strong_threshold"),
            "weak_threshold": stats.get("weak_threshold"),
            "output_line_width_px": stats.get("output_line_width_px"),
        } if operation == "one_click" else None,
        "probability_threshold": probability_threshold if operation == "threshold_ecpn" else None,
        "probability_sensitivity": round(1.0 - probability_threshold, 6) if operation == "threshold_ecpn" else None,
        "quality_options": quality_options,
        "min_grain_size_um": min_grain_size_um,
    }
    result["input_mask_url"] = current_mask_url
    result["operation_history"] = _save_analysis_step(run_id, result, status="manual" if operation == "manual_merge" else operation)

    response = {
        "id": run_id,
        "prepared_image_url": _output_url(image_path),
        "raw_mask_url": _output_url(raw_mask_path),
        **result,
    }
    return response


@app.get("/deposits")
def list_deposits():
    with SessionLocal() as session:
        deposits = session.scalars(select(Deposit).order_by(Deposit.name)).all()
        return [{"id": item.id, "name": item.name} for item in deposits]


@app.get("/analyses")
def list_analyses():
    with SessionLocal() as session:
        analyses = session.scalars(select(Analysis).order_by(Analysis.updated_at.desc())).all()
        return [_analysis_summary(item) for item in analyses]


@app.get("/analyses/{run_id}")
def get_analysis(run_id: str):
    with SessionLocal() as session:
        analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
        if analysis is None:
            raise HTTPException(status_code=404, detail="Analysis was not found")
        missing_artifacts = _analysis_missing_artifacts(analysis)
        if missing_artifacts:
            raise HTTPException(
                status_code=410,
                detail=(
                    "Файлы этого анализа отсутствуют на диске. Запись сохранена в истории, "
                    "но открыть изображения и продолжить обработку невозможно."
                ),
            )
        return _analysis_payload(analysis)


@app.post("/manual-mask-edit")
def manual_mask_edit(settings: dict):
    try:
        run_id = str(settings["id"])
        current_mask_url = str(settings["currentMaskUrl"])
        microns_per_pixel, min_grain_size_um = _grain_scale(settings["micronsPerPixel"], settings)
        strokes = settings.get("strokes")
        quality_options = _normalize_quality_options(settings.get("qualityOptions"))
        if not run_id or not isinstance(strokes, list) or not 1 <= len(strokes) <= 500:
            raise ValueError
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Некорректные данные ручного редактирования маски") from exc

    run_dir = _run_output_dir(run_id)
    current_mask_path = _owned_output_path(run_dir, current_mask_url)
    image_path = run_dir / "analysis_image.png"
    raw_mask_path = run_dir / "raw_mask.png"
    image_bgr = try_imread_unicode(image_path, cv2.IMREAD_COLOR)
    current_mask = _read_boundary_mask_from_url(current_mask_url)
    if image_bgr is None or current_mask is None or not raw_mask_path.exists():
        raise HTTPException(status_code=404, detail="Файлы выбранного этапа не найдены")

    edited, stats = _apply_manual_mask_strokes(current_mask, strokes)
    result = _write_step_result(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask_path=raw_mask_path,
        mask=edited,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        operation="manual_edit",
        label="Ручная правка маски",
        calculate=False,
        step_stats=stats,
        previous_mask=current_mask,
        quality_options=quality_options,
    )
    result["applied_settings"] = {"stroke_count": len(strokes), "quality_options": quality_options}
    result["input_mask_url"] = current_mask_url
    result["operation_history"] = _save_analysis_step(run_id, result, status="manual")
    return {"id": run_id, "prepared_image_url": _output_url(image_path), "raw_mask_url": _output_url(raw_mask_path), **result}


@app.post("/manual-merge")
def manual_merge(settings: dict):
    try:
        run_id = str(settings["id"])
        selected_ids = [int(value) for value in settings.get("grainIds", [])]
        current_mask_url = str(settings["currentMaskUrl"])
        microns_per_pixel, min_grain_size_um = _grain_scale(settings["micronsPerPixel"], settings)
        quality_options = _normalize_quality_options(settings.get("qualityOptions"))
        if not run_id or len(selected_ids) < 2:
            raise ValueError
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid manual merge settings") from exc

    run_dir = _run_output_dir(run_id)
    image_path = run_dir / "analysis_image.png"
    raw_mask_path = run_dir / "raw_mask.png"
    current_mask_path = _owned_output_path(run_dir, current_mask_url)
    current_mask = _read_boundary_mask_from_url(current_mask_url)
    image_bgr = try_imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None and current_mask is not None:
        image_bgr = np.zeros((*current_mask.shape, 3), dtype=np.uint8)
    if image_bgr is None or current_mask is None:
        raise HTTPException(status_code=404, detail="Manual edit files could not be opened")

    labels_path = _grain_labels_path_for_mask(current_mask_path)
    labels_bgr = try_imread_unicode(labels_path, cv2.IMREAD_COLOR)
    if labels_bgr is None:
        roi_path = run_dir / "analysis_roi_mask.png"
        roi_mask = try_imread_unicode(roi_path, cv2.IMREAD_GRAYSCALE)
        _grains, labels_bgr, _grain_map, _summary = calculate_grain_regions(
            current_mask,
            microns_per_pixel,
            min_grain_size_um,
            roi_mask=roi_mask,
        )
    merged_mask, stats = _merge_adjacent_grains(current_mask, labels_bgr, selected_ids)
    result = _write_step_result(
        run_id=run_id,
        image_bgr=image_bgr,
        raw_mask_path=raw_mask_path,
        mask=merged_mask,
        microns_per_pixel=microns_per_pixel,
        min_grain_size_um=min_grain_size_um,
        operation="manual_merge",
        label="Ручная обработка",
        calculate=True,
        step_stats=stats,
        previous_mask=current_mask,
        quality_options=quality_options,
    )
    result["applied_settings"] = {
        "manual_merge_grain_ids": selected_ids,
        "quality_options": quality_options,
        "min_grain_size_um": min_grain_size_um,
    }
    result["input_mask_url"] = current_mask_url
    result["operation_history"] = _save_analysis_step(run_id, result, status="manual")
    return {"id": run_id, "prepared_image_url": _output_url(image_path), "raw_mask_url": _output_url(raw_mask_path), **result}


@app.get("/export/{run_id}.xlsx")
def export_analysis(run_id: str):
    with SessionLocal() as session:
        analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
        if analysis is None:
            raise HTTPException(status_code=404, detail="Analysis was not found")
        grains = [record.data for record in sorted(analysis.grains, key=lambda item: item.grain_id)]
        deposit_name = analysis.deposit.name

    wb = _build_characteristics_workbook(analysis, grains, deposit_name)
    buffer = BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_characteristics.xlsx"'},
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Grains"
    ws.append([
        "Месторождение",
        "Run ID",
        "ID зерна",
        "Класс",
        "Диапазон",
        "Экв. диаметр, мкм",
        "Экв. диаметр, мм",
        "Площадь, мкм2",
        "Периметр, мкм",
        "Aspect ratio",
        "Circularity",
        "Краевое зерно",
    ])
    for grain in grains:
        size_class = grain.get("size_class", {})
        ws.append([
            deposit_name,
            run_id,
            grain.get("id"),
            size_class.get("label"),
            size_class.get("range"),
            grain.get("equivalent_diameter_um"),
            size_class.get("diameter_mm"),
            grain.get("area_um2"),
            grain.get("perimeter_um"),
            grain.get("aspect_ratio"),
            grain.get("circularity"),
            "да" if grain.get("touches_roi_edge") else "нет",
        ])

    ws2 = wb.create_sheet("Summary")
    ws2.append(["Показатель", "Значение"])
    for key, value in (analysis.metrics or {}).items():
        ws2.append([key, value])
    ws2.append([])
    ws2.append(["Класс", "Диапазон", "Количество", "Доля"])
    for row in analysis.classification or []:
        ws2.append([row["label"], row["range"], row["count"], row["share"]])

    buffer = BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_grains.xlsx"'},
    )


CHARACTERISTICS_HEADERS = [
    "Object",
    "Area",
    "191-2 диаметр",
    "Perimeter",
    "191-2 полиг",
    "Major Axis Length",
    "Major Axis Angle",
    "Minor Axis Length",
    "Minor Axis Angle",
    "изометричн",
    "Elongation",
    "Roundness",
    "Feret Diameter",
    "Compactness",
    "Centroid",
    "Gray Centroid",
    "Int. Dens.",
    "Min Level",
    "Mean Level",
    "Median Level",
    "Mode Level",
    "Max Level",
    "Std. Dev.",
]


def _build_characteristics_workbook(analysis: Analysis, grains: list[dict], deposit_name: str) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = "Лист1"
    ws.append(CHARACTERISTICS_HEADERS)
    _style_characteristics_sheet(ws)

    intensity_by_grain = _grain_intensity_stats(analysis)
    for row_index, grain in enumerate(grains, start=2):
        centroid = grain.get("centroid") or {}
        stats = intensity_by_grain.get(int(grain.get("id", 0) or 0), {})
        area_mm2 = _round_or_none(_to_float(grain.get("area_um2")) / 1_000_000.0)
        perimeter_mm = _round_or_none(_to_float(grain.get("perimeter_um")) / 1000.0)
        major_axis_mm = _round_or_none(_to_float(grain.get("major_axis_um")) / 1000.0)
        minor_axis_mm = _round_or_none(_to_float(grain.get("minor_axis_um")) / 1000.0)
        aspect_ratio = _round_or_none(_to_float(grain.get("aspect_ratio")))
        circularity = _round_or_none(_to_float(grain.get("circularity")))

        ws.append([
            f"#{grain.get('id', row_index - 1)}",
            area_mm2,
            f"=+SQRT(4*B{row_index}/3)",
            perimeter_mm,
            f"=+D{row_index}/C{row_index}",
            major_axis_mm,
            None,
            minor_axis_mm,
            None,
            f"=+F{row_index}/H{row_index}",
            aspect_ratio,
            circularity,
            major_axis_mm,
            circularity,
            _round_or_none(_to_float(centroid.get("x")), 3),
            _round_or_none(_to_float(centroid.get("y")), 3),
            stats.get("int_density"),
            stats.get("min"),
            stats.get("mean"),
            stats.get("median"),
            stats.get("mode"),
            stats.get("max"),
            stats.get("std"),
        ])

    _format_characteristics_rows(ws, max_row=max(2, len(grains) + 1))
    wb.create_sheet("Лист2")
    wb.create_sheet("Лист3")
    return wb


def _style_characteristics_sheet(ws) -> None:
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(bold=True)
    for column_index in range(1, len(CHARACTERISTICS_HEADERS) + 1):
        column_letter = get_column_letter(column_index)
        ws.column_dimensions[column_letter].width = 13
        cell = ws.cell(1, column_index)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.column_dimensions["C"].width = 11
    ws.column_dimensions["E"].width = 11
    ws.column_dimensions["J"].width = 10


def _format_characteristics_rows(ws, max_row: int) -> None:
    for row in ws.iter_rows(min_row=2, max_row=max_row, max_col=len(CHARACTERISTICS_HEADERS)):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
    for column in ("B", "C", "D", "E", "F", "H", "J", "K", "L", "M", "N", "O", "P", "S", "T", "W"):
        for cell in ws[f"{column}2:{column}{max_row}"]:
            cell[0].number_format = "0.00"
    for column in ("Q", "R", "U", "V"):
        for cell in ws[f"{column}2:{column}{max_row}"]:
            cell[0].number_format = "0"


def _grain_intensity_stats(analysis: Analysis) -> dict[int, dict]:
    if not analysis.prepared_image_url or not analysis.grain_labels_url:
        return {}
    try:
        image = imread_unicode(_output_path_from_url(analysis.prepared_image_url), cv2.IMREAD_COLOR)
        labels_bgr = imread_unicode(_output_path_from_url(analysis.grain_labels_url), cv2.IMREAD_COLOR)
    except (HTTPException, ValueError, FileNotFoundError):
        return {}

    if image.shape[:2] != labels_bgr.shape[:2]:
        image = cv2.resize(image, (labels_bgr.shape[1], labels_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    label_ids = (
        (labels_bgr[..., 0].astype(np.int32) << 16)
        | (labels_bgr[..., 1].astype(np.int32) << 8)
        | labels_bgr[..., 2].astype(np.int32)
    )

    stats: dict[int, dict] = {}
    for grain_id in np.unique(label_ids):
        grain_id = int(grain_id)
        if grain_id <= 0:
            continue
        values = gray[label_ids == grain_id].astype(np.uint8)
        if values.size == 0:
            continue
        counts = np.bincount(values, minlength=256)
        stats[grain_id] = {
            "int_density": int(values.sum()),
            "min": int(values.min()),
            "mean": _round_or_none(float(values.mean()), 2),
            "median": _round_or_none(float(np.median(values)), 2),
            "mode": int(counts.argmax()),
            "max": int(values.max()),
            "std": _round_or_none(float(values.std()), 2),
        }
    return stats


def _to_float(value) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _round_or_none(value: float, digits: int = 6):
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


@app.get("/dashboard")
def dashboard():
    with SessionLocal() as session:
        analyses = session.scalars(select(Analysis).order_by(Analysis.created_at.desc())).all()
        deposits = session.scalars(select(Deposit).order_by(Deposit.name)).all()
        unique_latest: dict[tuple[int, str], Analysis] = {}
        for item in analyses:
            key = (item.deposit_id, item.source_hash or item.run_id)
            current = unique_latest.get(key)
            if current is None or item.updated_at > current.updated_at:
                unique_latest[key] = item
        analytic_analyses = list(unique_latest.values())

        class_counts: dict[str, int] = {
            f"{label} {range_label}": 0 for label, range_label, _order in SIZE_CLASS_BUCKETS
        }
        deposit_rows = []
        for deposit in deposits:
            items = [item for item in analytic_analyses if item.deposit_id == deposit.id]
            grain_count = sum(int((item.grain_summary or {}).get("grains", 0) or 0) for item in items)
            mean_values = [float((item.metrics or {}).get("mean_um", 0.0) or 0.0) for item in items if (item.metrics or {}).get("mean_um")]
            deposit_class_counts = _sum_classification_counts(items)
            dominant = _dominant_class_from_counts(deposit_class_counts)
            deposit_rows.append(
                {
                    "id": deposit.id,
                    "name": deposit.name,
                    "analyses": len(items),
                    "grains": grain_count,
                    "mean_um": float(np.mean(mean_values)) if mean_values else 0.0,
                    "dominant_class": dominant,
                    "classes": _classification_rows_from_counts(deposit_class_counts),
                }
            )
            for item in items:
                for row in item.classification or []:
                    key = f"{row['label']} {row['range']}"
                    class_counts[key] = class_counts.get(key, 0) + int(row["count"])

        recent = [
            {
                "run_id": item.run_id,
                "deposit": item.deposit.name,
                "source_name": item.source_name,
                "status": item.status,
                "created_at": item.created_at.isoformat(),
                "grains": int((item.grain_summary or {}).get("grains", 0) or 0),
                "mean_um": float((item.metrics or {}).get("mean_um", 0.0) or 0.0),
                "dominant_class": _dominant_class_from_counts(_sum_classification_counts([item])),
                "files_available": not _analysis_missing_artifacts(item),
            }
            for item in analyses[:12]
        ]
        samples = [
            {
                "run_id": item.run_id,
                "deposit": item.deposit.name,
                "source_name": item.source_name,
                "grains": int((item.grain_summary or {}).get("grains", 0) or 0),
                "mean_um": float((item.metrics or {}).get("mean_um", 0.0) or 0.0),
                "dominant_class": _dominant_class_from_counts(_sum_classification_counts([item])),
                "files_available": not _analysis_missing_artifacts(item),
            }
            for item in sorted(analytic_analyses, key=lambda value: value.updated_at, reverse=True)
        ]

    return {
        "deposits": deposit_rows,
        "classes": _classification_rows_from_counts(class_counts),
        "recent": recent,
        "samples": samples,
    }


@app.get("/models")
def list_models():
    with SessionLocal() as session:
        ensure_default_model_versions(session)
        models = session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
        jobs = session.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(20)).all()
        return {
            "queue": {
                "backend": "celery",
                "broker": "redis",
                "status": "configured",
            },
            "diagnostics": get_segmenter().model_diagnostics(),
            "models": [serialize_model_version(model) for model in models],
            "training_jobs": [serialize_training_job(job) for job in jobs],
        }


@app.post("/models/{model_id}/activate")
def activate_model(model_id: int):
    with SessionLocal() as session:
        try:
            model = activate_model_version(session, model_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return serialize_model_version(model)


@app.get("/training/jobs")
def list_training_jobs():
    with SessionLocal() as session:
        jobs = session.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(100)).all()
        return [serialize_training_job(job) for job in jobs]


@app.post("/training/jobs")
def start_training_job(payload: dict):
    with SessionLocal() as session:
        job = create_training_job(session, payload)
        job_id = job.id

    try:
        task_id = enqueue_fine_tune_job(job_id)
        with SessionLocal() as session:
            job = session.get(TrainingJob, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Training job was not found after enqueue")
            job.celery_task_id = task_id
            session.commit()
            session.refresh(job)
            return serialize_training_job(job)
    except Exception as exc:
        mark_job_queue_error(job_id, str(exc))
        with SessionLocal() as session:
            job = session.get(TrainingJob, job_id)
            if job is None:
                raise HTTPException(status_code=500, detail="Training job could not be created") from exc
            return serialize_training_job(job)


@app.get("/training/jobs/{job_id}")
def get_training_job(job_id: str):
    with SessionLocal() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Training job was not found")
        return serialize_training_job(job)


@app.post("/admin/clear-db")
def clear_db():
    with SessionLocal() as session:
        return clear_database(session)


def _sum_classification_counts(items: list[Analysis]) -> dict[str, int]:
    counts = {f"{label} {range_label}": 0 for label, range_label, _order in SIZE_CLASS_BUCKETS}
    for item in items:
        for row in item.classification or []:
            key = f"{row['label']} {row['range']}"
            counts[key] = counts.get(key, 0) + int(row.get("count", 0) or 0)
    return counts


def _classification_rows_from_counts(counts: dict[str, int]) -> list[dict]:
    return [
        {"name": f"{label} {range_label}", "count": int(counts.get(f"{label} {range_label}", 0) or 0)}
        for label, range_label, _order in SIZE_CLASS_BUCKETS
    ]


def _analysis_summary(item: Analysis) -> dict:
    artifact_urls = item.artifact_urls or {}
    quality_control = _latest_saved_quality_control(item)
    missing_artifacts = _analysis_missing_artifacts(item)
    return {
        "run_id": item.run_id,
        "deposit": item.deposit.name if item.deposit else "",
        "source_name": item.source_name,
        "status": item.status,
        "created_at": item.created_at.isoformat(),
        "updated_at": item.updated_at.isoformat() if item.updated_at else item.created_at.isoformat(),
        "grains": int((item.grain_summary or {}).get("grains", 0) or 0),
        "mean_um": float((item.metrics or {}).get("mean_um", 0.0) or 0.0),
        "grain_map_url": item.grain_map_url,
        "prepared_image_url": item.prepared_image_url,
        "raw_mask_url": item.raw_mask_url,
        "current_mask_url": item.current_mask_url or artifact_urls.get("latest_mask_url"),
        "calculated": bool(item.grain_map_url),
        "quality_status": quality_control.get("status", "unavailable"),
        "quality_issue_count": len(quality_control.get("issues") or []),
        "files_available": not missing_artifacts,
        "missing_artifacts": missing_artifacts,
    }


def _analysis_missing_artifacts(item: Analysis) -> list[str]:
    candidates = {
        "подготовленное изображение": item.prepared_image_url,
        "первичная маска": item.raw_mask_url,
        "текущая маска": item.current_mask_url or (item.artifact_urls or {}).get("latest_mask_url"),
        "карта зёрен": item.grain_map_url,
        "метки зёрен": item.grain_labels_url,
    }
    missing: list[str] = []
    for label, url in candidates.items():
        if not url:
            if label in {"подготовленное изображение", "первичная маска", "текущая маска"}:
                missing.append(label)
            continue
        try:
            if not _output_path_from_url(str(url)).is_file():
                missing.append(label)
        except (HTTPException, OSError, ValueError):
            missing.append(label)
    return missing


def _analysis_payload(item: Analysis) -> dict:
    grains = [record.data for record in sorted(item.grains, key=lambda value: value.grain_id)]
    artifact_urls = item.artifact_urls or {}
    settings = item.postprocess_settings or {}
    alignment = settings.get("alignment") or {"prepared_size": _image_size_from_url(item.prepared_image_url)}
    quality_control = _refreshed_saved_quality_control(item)
    operation_history = list(settings.get("steps") or [])
    if operation_history and str(operation_history[-1].get("operation", "")) == "one_click":
        operation_history[-1] = dict(operation_history[-1])
        operation_history[-1]["quality_control"] = quality_control
    return {
        "id": item.run_id,
        "run_id": item.run_id,
        "deposit_name": item.deposit.name if item.deposit else "",
        "source_name": item.source_name,
        "source_hash": item.source_hash,
        "segmentation_source": item.segmentation_source,
        "prepared_image_url": item.prepared_image_url,
        "raw_mask_url": item.raw_mask_url,
        "mask_url": item.current_mask_url or artifact_urls.get("latest_mask_url") or item.grain_map_url,
        "current_mask_url": item.current_mask_url,
        "grain_map_url": item.grain_map_url,
        "grain_labels_url": item.grain_labels_url,
        "probability_url": artifact_urls.get("probability_url"),
        "agreement_url": artifact_urls.get("agreement_url"),
        "agreement_stats": alignment.get("agreement_stats") or {},
        "ecpn_threshold": _analysis_ecpn_threshold(item),
        "source_file_urls": item.source_file_urls or [],
        "prepared_image_urls": item.prepared_image_urls or [],
        "artifact_urls": artifact_urls,
        "calibration": item.calibration or {},
        "postprocess_settings": item.postprocess_settings or {},
        "operation_history": operation_history,
        "min_grain_size_um": float(item.min_grain_size_um),
        "metrics": item.metrics or _empty_metrics(item.microns_per_pixel, item.min_grain_size_um),
        "grain_summary": item.grain_summary or _empty_grain_summary(item.min_grain_size_um),
        "classification": item.classification or [],
        "grains": grains,
        "status": item.status,
        "operation": item.status,
        "operation_label": "Сохраненный анализ",
        "variant_id": "saved",
        "variant_label": "Сохраненный анализ",
        "alignment": alignment,
        "cracks": _skipped_crack_stats(np.zeros((1, 1), dtype=np.uint8)),
        "quality_control": quality_control,
        "confidence": {},
        "calculated": bool(item.grain_map_url),
        "variants": [],
    }


def _latest_saved_confidence(item: Analysis) -> dict:
    settings = item.postprocess_settings or {}
    steps = settings.get("steps") or []
    for step in reversed(steps):
        confidence = step.get("confidence") if isinstance(step, dict) else None
        if isinstance(confidence, dict) and confidence:
            return confidence
    return {}


def _latest_saved_quality_control(item: Analysis) -> dict:
    settings = item.postprocess_settings or {}
    steps = settings.get("steps") or []
    for step in reversed(steps):
        quality_control = step.get("quality_control") if isinstance(step, dict) else None
        if isinstance(quality_control, dict) and quality_control:
            return quality_control
    return unavailable_quality_control()

def _refreshed_saved_quality_control(item: Analysis) -> dict:
    """Recalculate one-click diagnostics from artifacts without mutating history."""
    saved = _latest_saved_quality_control(item)
    settings = item.postprocess_settings or {}
    steps = list(settings.get("steps") or [])
    if not steps or str(steps[-1].get("operation", "")) != "one_click":
        return saved
    try:
        latest = steps[-1]
        mask_url = item.current_mask_url or (item.artifact_urls or {}).get("latest_mask_url")
        if not mask_url:
            return saved
        mask_path = _output_path_from_url(str(mask_url))
        mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return saved
        run_dir = mask_path.parent
        roi_path = run_dir / "analysis_roi_mask.png"
        roi_mask = imread_unicode(roi_path, cv2.IMREAD_GRAYSCALE) if roi_path.exists() else None
        artifacts = item.artifact_urls or {}
        probability_url = artifacts.get("probability_url")
        agreement_url = artifacts.get("agreement_url")
        probability_path = (
            _output_path_from_url(str(probability_url))
            if probability_url
            else run_dir / "ecpn_probability.png"
        )
        agreement_path = (
            _output_path_from_url(str(agreement_url))
            if agreement_url
            else run_dir / "ecpn_agreement.png"
        )
        probability = load_response_map(probability_path, mask.shape)
        agreement = load_response_map(agreement_path, mask.shape)
        previous_mask = None
        previous_url = latest.get("input_mask_url")
        if previous_url:
            previous_path = _output_path_from_url(str(previous_url))
            if previous_path.exists():
                previous_mask = imread_unicode(previous_path, cv2.IMREAD_GRAYSCALE)
        quality = build_quality_control(
            mask,
            probability=probability,
            agreement=agreement,
            roi_mask=roi_mask,
            threshold=_analysis_ecpn_threshold(item),
            previous_mask=previous_mask,
            operation="one_click",
            operation_stats=latest.get("stats") or {},
            grain_summary=item.grain_summary or {},
            alignment=settings.get("alignment") or {},
            microns_per_pixel=float(item.microns_per_pixel),
        )
        saved_manual = saved.get("manual") if isinstance(saved, dict) else None
        if isinstance(saved_manual, dict):
            quality["manual"] = saved_manual
        return quality
    except (HTTPException, OSError, TypeError, ValueError):
        return saved


def _saved_probability_context(run_id: str) -> tuple[dict, float]:
    try:
        with SessionLocal() as session:
            analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
            if analysis is None:
                return {}, 0.5
            settings = analysis.postprocess_settings or {}
            alignment = dict(settings.get("alignment") or {})
            return alignment, _analysis_ecpn_threshold(analysis)
    except Exception:
        return {}, 0.5


def _analysis_ecpn_threshold(item: Analysis) -> float:
    settings = item.postprocess_settings or {}
    alignment = settings.get("alignment") or {}
    calibration = item.calibration or {}
    return _clamp_float(
        settings.get(
            "ecpn_threshold",
            calibration.get("segmentation_threshold", alignment.get("ecpn_threshold", 0.5)),
        ),
        0.05,
        0.95,
    )


def _manual_quality_totals(run_id: str, operation: str, current_stats: dict, roi_pixels: int) -> dict:
    totals = {
        "added_pixels": 0,
        "removed_pixels": 0,
        "split_operations": 0,
        "merge_operations": 0,
        "excluded_grains": 0,
        "changed_pct": None,
    }
    saved_steps: list[dict] = []
    try:
        with SessionLocal() as session:
            analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
            if analysis is not None:
                saved_steps = list((analysis.postprocess_settings or {}).get("steps") or [])
    except Exception:
        saved_steps = []

    entries = []
    for step in saved_steps:
        if isinstance(step, dict):
            entries.append((str(step.get("operation") or ""), step.get("stats") or {}))
    entries.append((operation, current_stats or {}))
    for step_operation, stats in entries:
        if step_operation == "manual_edit":
            totals["added_pixels"] += int(stats.get("added_pixels", 0) or 0)
            totals["removed_pixels"] += int(stats.get("removed_pixels", 0) or 0)
        elif step_operation == "manual_merge":
            totals["merge_operations"] += int(stats.get("merged_pairs", 1) or 0)
            totals["removed_pixels"] += int(stats.get("removed_boundary_pixels", 0) or 0)
        totals["split_operations"] += int(stats.get("split_operations", 0) or 0)
        totals["excluded_grains"] += int(stats.get("excluded_grains", 0) or 0)

    if roi_pixels > 0:
        totals["changed_pct"] = round(
            100.0 * (totals["added_pixels"] + totals["removed_pixels"]) / roi_pixels,
            4,
        )
    return totals


def _image_size_from_url(url: str | None) -> dict:
    if not url:
        return {"width": 0, "height": 0}
    try:
        image = try_imread_unicode(_output_path_from_url(url), cv2.IMREAD_COLOR)
    except HTTPException:
        image = None
    if image is None:
        return {"width": 0, "height": 0}
    return {"width": int(image.shape[1]), "height": int(image.shape[0])}


def _dominant_class_from_counts(counts: dict[str, int]) -> dict:
    total = sum(counts.values())
    if total <= 0:
        return {"name": "нет данных", "count": 0, "share": 0.0, "text": "Нет рассчитанных зерен"}
    name, count = max(counts.items(), key=lambda item: item[1])
    share = count / total
    return {
        "name": name,
        "count": int(count),
        "share": float(share),
        "text": f"Преобладает {name}: {share * 100:.1f}%",
    }


def _process_mask_variants(
    run_id: str,
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float,
    remove_cracks_enabled: bool,
    completion_options: dict | None = None,
    crack_options: dict | None = None,
    quality_options: dict | None = None,
) -> list[dict]:
    completion_options = _normalize_completion_options(completion_options)
    crack_options = _normalize_crack_options(crack_options)
    quality_options = _normalize_quality_options(quality_options)
    variants: list[dict] = []
    small_filled_raw_mask, small_grain_stats, _filled_small_grain_mask = fill_small_grains_on_mask(
        raw_mask,
        microns_per_pixel,
        min_grain_size_um,
    )
    thinned_mask, thinning_stats = thin_continuous_boundaries(
        small_filled_raw_mask,
        thickness_px=2,
    )
    if remove_cracks_enabled:
        crack_cleaned_mask, crack_stats = remove_cracks(
            image_bgr,
            thinned_mask,
            color_threshold=crack_options["color_threshold"],
            majority=crack_options["majority"],
        )
    else:
        crack_cleaned_mask = thinned_mask
        crack_stats = _skipped_crack_stats(thinned_mask)

    for method in get_completion_methods():
        variant_id = method["id"]
        completed_mask, completion_stats = complete_boundary_lines(
            crack_cleaned_mask,
            variant_id,
            **completion_options,
        )
        metrics = calculate_grain_parameters(completed_mask, microns_per_pixel, min_grain_size_um)
        grains, grain_labels, grain_map, grain_summary = calculate_grain_regions(
            completed_mask,
            microns_per_pixel,
            min_grain_size_um,
        )
        grain_summary.update(small_grain_stats)
        quality_control = build_quality_control(
            completed_mask,
            previous_mask=crack_cleaned_mask,
            operation="calculate",
            operation_stats={
                **completion_stats,
                "removed_crack_pixels": crack_stats.get("removed_crack_pixels", 0),
                "small_grains_filled": small_grain_stats.get("small_grains_filled", 0),
            },
            grain_summary=grain_summary,
            microns_per_pixel=microns_per_pixel,
        )

        variant_dir = _run_output_dir(run_id) / "variants" / variant_id
        variant_dir.mkdir(parents=True, exist_ok=True)
        clean_path = variant_dir / "mask.png"
        filled_raw_path = variant_dir / "small_filled_raw_mask.png"
        grain_labels_path = variant_dir / "grain_labels.png"
        grain_map_path = variant_dir / "grain_map.png"
        overlay_path = variant_dir / "overlay.png"
        imwrite_unicode(clean_path, completed_mask)
        imwrite_unicode(filled_raw_path, small_filled_raw_mask)
        imwrite_unicode(grain_labels_path, grain_labels)
        imwrite_unicode(grain_map_path, grain_map)
        _write_bright_overlay(image_bgr, completed_mask, overlay_path)

        variants.append(
            {
                "variant_id": variant_id,
                "variant_label": method["label"],
                "variant_description": method["description"],
                "mask_url": _output_url(clean_path),
                "small_filled_raw_mask_url": _output_url(filled_raw_path),
                "grain_labels_url": _output_url(grain_labels_path),
                "grain_map_url": _output_url(grain_map_path),
                "overlay_url": _output_url(overlay_path),
                "cracks": crack_stats,
                "remove_cracks_enabled": remove_cracks_enabled,
                "completion_options": completion_options,
                "crack_options": crack_options,
                "thinning": completion_stats,
                "pre_thinning": thinning_stats,
                "small_grains": small_grain_stats,
                "metrics": metrics,
                "grain_summary": grain_summary,
                "grains": grains,
                "quality_control": quality_control,
                "confidence": {},
            }
        )

    return variants


def _top_level_variant_fields(variant: dict) -> dict:
    keys = (
        "variant_id",
        "variant_label",
        "variant_description",
        "mask_url",
        "grain_labels_url",
        "grain_map_url",
        "overlay_url",
        "cracks",
        "thinning",
        "metrics",
        "grain_summary",
        "grains",
        "confidence",
        "quality_control",
    )
    return {key: variant[key] for key in keys}


def _write_step_result(
    run_id: str,
    image_bgr: np.ndarray,
    raw_mask_path: Path,
    mask: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float,
    operation: str,
    label: str,
    alignment: dict | None = None,
    segmentation_source: str | None = None,
    calculate: bool = False,
    step_stats: dict | None = None,
    previous_mask: np.ndarray | None = None,
    quality_options: dict | None = None,
    probability_map: np.ndarray | None = None,
    agreement_map: np.ndarray | None = None,
    ecpn_threshold: float | None = None,
) -> dict:
    step_id = uuid.uuid4().hex[:10]
    run_dir = _run_output_dir(run_id)
    saved_alignment, saved_threshold = _saved_probability_context(run_id)
    alignment_data = dict(alignment or saved_alignment or {})
    if not alignment_data:
        alignment_data = {"prepared_size": {"width": int(image_bgr.shape[1]), "height": int(image_bgr.shape[0])}}
    threshold_value = _clamp_float(
        ecpn_threshold if ecpn_threshold is not None else saved_threshold,
        0.05,
        0.95,
    )
    roi_path = run_dir / "analysis_roi_mask.png"
    roi_mask = try_imread_unicode(roi_path, cv2.IMREAD_GRAYSCALE)
    probability_path = run_dir / "ecpn_probability.png"
    agreement_path = run_dir / "ecpn_agreement.png"
    if probability_map is None:
        probability_map = load_response_map(probability_path, mask.shape[:2])
    if agreement_map is None:
        agreement_map = load_response_map(agreement_path, mask.shape[:2])
    artifact_name = _step_artifact_name(step_id, operation)
    mask_path = run_dir / f"{artifact_name}_mask.png"
    overlay_path = run_dir / f"{artifact_name}_overlay.png"
    if not calculate:
        imwrite_unicode(mask_path, mask)
        _write_bright_overlay(image_bgr, mask, overlay_path)
    highlight_url = None
    if not calculate and operation == "complete" and previous_mask is not None:
        highlight_path = run_dir / f"{artifact_name}_completion_highlight.png"
        _write_completion_highlight(previous_mask, mask, highlight_path)
        highlight_url = _output_url(highlight_path)

    metrics = _empty_metrics(microns_per_pixel, min_grain_size_um)
    grain_summary = _empty_grain_summary(min_grain_size_um)
    grains: list[dict] = []
    grain_labels_url = None
    grain_map_url = None
    if calculate:
        imwrite_unicode(mask_path, mask)
        metrics = calculate_grain_parameters(mask, microns_per_pixel, min_grain_size_um, roi_mask=roi_mask)
        grains, grain_labels, grain_map, grain_summary = calculate_grain_regions(
            mask,
            microns_per_pixel,
            min_grain_size_um,
            roi_mask=roi_mask,
        )
        grain_labels_path = run_dir / f"{artifact_name}_grain_labels.png"
        grain_map_path = run_dir / f"{artifact_name}_grain_map.png"
        imwrite_unicode(grain_labels_path, grain_labels)
        imwrite_unicode(grain_map_path, grain_map)
        grain_labels_url = _output_url(grain_labels_path)
        grain_map_url = _output_url(grain_map_path)
    classification = grain_summary.get("classification", [])
    mask_url = _output_url(mask_path)
    raw_mask_url = _output_url(raw_mask_path)
    overlay_url = None if calculate else _output_url(overlay_path)
    raw_mask = try_imread_unicode(raw_mask_path, cv2.IMREAD_GRAYSCALE)
    quality_control = build_quality_control(
        mask,
        probability=probability_map,
        agreement=agreement_map,
        roi_mask=roi_mask,
        threshold=threshold_value,
        previous_mask=previous_mask,
        operation=operation,
        operation_stats=step_stats or {},
        grain_summary=grain_summary if calculate else None,
        alignment=alignment_data,
        microns_per_pixel=microns_per_pixel,
    )
    roi_pixels = int(np.count_nonzero(roi_mask)) if roi_mask is not None else int(mask.size)
    quality_control["manual"] = _manual_quality_totals(
        run_id, operation, step_stats or {}, roi_pixels
    )
    probability_url = _output_url(probability_path) if probability_path.exists() else None
    agreement_url = _output_url(agreement_path) if agreement_path.exists() else None
    agreement_stats = alignment_data.get("agreement_stats") or agreement_statistics(
        agreement_map, probability_map if probability_map is not None else np.zeros(mask.shape[:2], np.float32),
        threshold=threshold_value, group_count=int(alignment_data.get("ecpn_group_count", 1) or 1),
    )

    return {
        "step_id": step_id,
        "operation": operation,
        "operation_label": label,
        "segmentation_source": segmentation_source,
        "alignment": alignment_data,
        "variant_id": operation,
        "variant_label": label,
        "variant_description": label,
        "mask_url": mask_url,
        "raw_mask_url": raw_mask_url,
        "overlay_url": overlay_url,
        "highlight_url": highlight_url,
        "grain_labels_url": grain_labels_url,
        "grain_map_url": grain_map_url,
        "small_filled_raw_mask_url": None,
        "probability_url": probability_url,
        "agreement_url": agreement_url,
        "agreement_stats": agreement_stats,
        "ecpn_threshold": threshold_value,
        "metrics": metrics,
        "grain_summary": grain_summary,
        "classification": classification,
        "grains": grains,
        "cracks": step_stats if operation == "remove_cracks" else _skipped_crack_stats(mask),
        "calculated": calculate,
        "step_stats": step_stats or {},
        "quality_control": quality_control,
        "confidence": {},
        "variants": [],
    }



def _apply_manual_mask_strokes(mask: np.ndarray, strokes: list[dict]) -> tuple[np.ndarray, dict]:
    edited = _white_foreground_mask(mask).copy()
    before = edited.copy()
    accepted = 0
    for stroke in strokes:
        if not isinstance(stroke, dict):
            raise HTTPException(status_code=400, detail="Некорректный штрих")
        tool = str(stroke.get("tool", ""))
        if tool not in {"draw", "erase"}:
            raise HTTPException(status_code=400, detail="Неизвестный инструмент")
        try:
            width = max(1, min(100, int(stroke.get("widthPx", 1) or 1)))
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail="Некорректная ширина штриха") from exc
        points = stroke.get("points")
        if not isinstance(points, list) or not points or len(points) > 10000:
            raise HTTPException(status_code=400, detail="Некорректная линия")
        normalized: list[tuple[int, int]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise HTTPException(status_code=400, detail="Некорректная координата")
            try:
                x, y = float(point[0]), float(point[1])
                if not isfinite(x) or not isfinite(y):
                    raise ValueError
            except (TypeError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=400, detail="Некорректная координата") from exc
            normalized.append((round(np.clip(x, 0, edited.shape[1] - 1)), round(np.clip(y, 0, edited.shape[0] - 1))))
        color = 255 if tool == "draw" else 0
        if len(normalized) == 1:
            cv2.circle(edited, normalized[0], max(1, width // 2), color, -1, cv2.LINE_8)
        else:
            for left, right in zip(normalized, normalized[1:]):
                cv2.line(edited, left, right, color, width, cv2.LINE_8)
        accepted += 1
    added = int(np.count_nonzero((edited > 0) & (before == 0)))
    removed = int(np.count_nonzero((edited == 0) & (before > 0)))
    return edited, {"strokes": accepted, "added_pixels": added, "removed_pixels": removed, "changed_pixels": added + removed}


def _output_path_from_url(url: str) -> Path:
    path_part = url.split("?", 1)[0]
    if path_part.startswith("/outputs/"):
        path_part = path_part[len("/outputs/") :]
    relative = Path(path_part)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise HTTPException(status_code=400, detail="Invalid output URL")
    return OUTPUT_DIR / relative


def _owned_output_path(run_dir: Path, url: str) -> Path:
    path = _output_path_from_url(url).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Маска не принадлежит выбранному анализу") from exc
    return path


def _grain_labels_path_for_mask(mask_path: Path) -> Path:
    stem = mask_path.stem
    if stem.endswith("_mask"):
        stem = stem[:-5]
    return mask_path.with_name(f"{stem}_grain_labels.png")


def _run_output_dir(run_id: str) -> Path:
    safe_run_id = "".join(char for char in run_id if char.isalnum() or char in ("-", "_"))[:80]
    if not safe_run_id:
        raise HTTPException(status_code=400, detail="Invalid run id")
    path = OUTPUT_DIR / safe_run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _discard_failed_run(run_id: str) -> None:
    # Only called for the new UUID generated by /process, before it is saved.
    root = OUTPUT_DIR.resolve()
    run_dir = root / run_id
    if run_dir.parent == root and run_dir.resolve() == run_dir:
        shutil.rmtree(run_dir, ignore_errors=True)


def _output_url(path: Path) -> str:
    relative = path.relative_to(OUTPUT_DIR)
    return "/" + str(Path("outputs") / relative).replace("\\", "/")


def _save_prepared_images(run_id: str, prepared) -> list[str]:
    prepared_dir = _run_output_dir(run_id) / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    urls: list[str] = []
    for index, image in enumerate(prepared.source_images, start=1):
        path = prepared_dir / f"source_resized_{index:03d}.png"
        imwrite_unicode(path, image)
        urls.append(_output_url(path))
    for index, image in enumerate(prepared.images, start=1):
        path = prepared_dir / f"aligned_common_{index:03d}.png"
        imwrite_unicode(path, image)
        urls.append(_output_url(path))
    for index, mask in enumerate(prepared.valid_masks or [], start=1):
        path = prepared_dir / f"valid_mask_{index:03d}.png"
        imwrite_unicode(path, mask)
        urls.append(_output_url(path))
    return urls


def _artifact_urls_from_result(result: dict) -> dict:
    return {
        key: result.get(key)
        for key in (
            "mask_url",
            "raw_mask_url",
            "overlay_url",
            "highlight_url",
            "grain_labels_url",
            "grain_map_url",
            "small_filled_raw_mask_url",
            "probability_url",
            "agreement_url",
        )
        if result.get(key)
    }


def _merge_artifact_urls(existing: dict | None, result: dict) -> dict:
    merged = dict(existing or {})
    operation = result.get("operation") or result.get("variant_id") or "step"
    step_key = f"{operation}_{result.get('step_id') or len(merged)}"
    merged[step_key] = _artifact_urls_from_result(result)
    if result.get("grain_map_url"):
        merged["latest_grain_map_url"] = result.get("grain_map_url")
    if result.get("mask_url"):
        merged["latest_mask_url"] = result.get("mask_url")
    if result.get("raw_mask_url"):
        merged["raw_mask_url"] = result.get("raw_mask_url")
    if result.get("probability_url"):
        merged["probability_url"] = result.get("probability_url")
    if result.get("agreement_url"):
        merged["agreement_url"] = result.get("agreement_url")
    return merged


def _step_artifact_name(step_id: str, operation: str) -> str:
    safe_operation = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in operation)
    return f"{step_id}_{safe_operation[:40]}"


def _read_boundary_mask_from_url(url: str) -> np.ndarray | None:
    path = _output_path_from_url(url)
    image = try_imread_unicode(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    white = np.all(image >= 240, axis=2)
    if np.count_nonzero(white) > 0:
        return (white.astype(np.uint8) * 255)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return _white_foreground_mask(gray)


def _cleanup_run_artifacts(run_id: str, keep_paths: list[Path]) -> None:
    run_dir = _run_output_dir(run_id)
    keep = {path.resolve() for path in keep_paths}
    for path in sorted(run_dir.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        try:
            if path.is_file() and path.resolve() not in keep:
                path.unlink()
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        except OSError:
            pass


def _analysis_step_entry(
    result: dict,
    *,
    sequence: int,
    input_mask_url: str | None,
    parent_step_id: str | None,
) -> dict:
    settings = dict(result.get("applied_settings") or {})
    return {
        "sequence": int(sequence),
        "recorded_at": result.get("recorded_at") or datetime.now(timezone.utc).isoformat(),
        "operation": result.get("operation"),
        "label": result.get("operation_label"),
        "step_id": result.get("step_id"),
        "parent_step_id": parent_step_id,
        "input_mask_url": input_mask_url,
        "output_mask_url": result.get("mask_url"),
        "calculated": bool(result.get("calculated")),
        "min_grain_size_um": settings.get("min_grain_size_um"),
        "settings": settings,
        "stats": result.get("step_stats") or {},
        "confidence": result.get("confidence") or {},
        "quality_control": result.get("quality_control") or {},
        "artifact_urls": _artifact_urls_from_result(result),
    }


def _save_analysis_step(run_id: str, result: dict, status: str) -> list[dict]:
    with SessionLocal() as session:
        analysis = session.scalar(select(Analysis).where(Analysis.run_id == run_id))
        if analysis is None:
            return []
        if result.get("calculated") and result.get("grain_map_url"):
            analysis.current_mask_url = result.get("mask_url") or analysis.current_mask_url
            analysis.grain_map_url = result.get("grain_map_url")
            analysis.grain_labels_url = result.get("grain_labels_url")
        elif result.get("mask_url"):
            analysis.current_mask_url = result.get("mask_url")
            analysis.grain_map_url = None
            analysis.grain_labels_url = None
            analysis.metrics = result.get("metrics") or {}
            analysis.grain_summary = result.get("grain_summary") or {}
            analysis.classification = result.get("classification") or []
            replace_grains(session, analysis, [])
        if result.get("raw_mask_url"):
            analysis.raw_mask_url = result.get("raw_mask_url")
        analysis.artifact_urls = _merge_artifact_urls(analysis.artifact_urls, result)
        applied_settings = result.get("applied_settings") or {}
        if applied_settings.get("min_grain_size_um") is not None:
            analysis.min_grain_size_um = max(0.0, float(applied_settings["min_grain_size_um"]))
        settings = dict(analysis.postprocess_settings or {})
        if result.get("ecpn_threshold") is not None:
            settings["ecpn_threshold"] = _clamp_float(result.get("ecpn_threshold"), 0.05, 0.95)
        steps = list(settings.get("steps") or [])
        input_mask_url = result.get("input_mask_url")
        parent_step_id = steps[-1].get("step_id") if steps else None
        if input_mask_url:
            parent_step_id = next(
                (
                    step.get("step_id")
                    for step in reversed(steps)
                    if step.get("output_mask_url") == input_mask_url
                ),
                parent_step_id,
            )
        steps.append(
            _analysis_step_entry(
                result,
                sequence=len(steps) + 1,
                input_mask_url=input_mask_url,
                parent_step_id=parent_step_id,
            )
        )
        settings["steps"] = steps
        analysis.postprocess_settings = settings
        if "metrics" in result:
            analysis.metrics = result.get("metrics") or {}
        if "grain_summary" in result:
            analysis.grain_summary = result.get("grain_summary") or {}
        if "classification" in result:
            analysis.classification = result.get("classification") or []
        analysis.status = status
        if result.get("calculated"):
            replace_grains(session, analysis, result.get("grains") or [])
        session.commit()
        return steps


def _source_name(
    data_mode: str,
    image: UploadFile | None,
    images: list[UploadFile] | None,
    video: UploadFile | None,
) -> str:
    if data_mode == "single" and image is not None:
        return image.filename or "image"
    if data_mode == "multi" and images:
        return ", ".join(file.filename or f"image_{idx + 1}" for idx, file in enumerate(images[:5]))
    if data_mode == "video" and video is not None:
        return video.filename or "video"
    return data_mode


def _source_hash(
    data_mode: str,
    image: UploadFile | None,
    images: list[UploadFile] | None,
    video: UploadFile | None,
) -> str:
    digest = hashlib.sha256()
    digest.update(data_mode.encode("utf-8"))
    uploads: list[UploadFile] = []
    if data_mode == "single" and image is not None:
        uploads = [image]
    elif data_mode == "multi" and images:
        uploads = images if isinstance(images, list) else [images]
    elif data_mode == "video" and video is not None:
        uploads = [video]

    for upload in uploads:
        try:
            position = upload.file.tell()
        except Exception:
            position = None
        upload.file.seek(0)
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        upload.file.seek(position or 0)

    return digest.hexdigest()


def _merge_adjacent_grains(mask: np.ndarray, labels_bgr: np.ndarray, selected_ids: list[int]) -> tuple[np.ndarray, dict]:
    if labels_bgr.shape[:2] != mask.shape:
        labels_bgr = cv2.resize(labels_bgr, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)

    label_ids = _decode_label_ids(labels_bgr)
    selected = np.isin(label_ids, np.array(selected_ids, dtype=np.int32))
    if np.count_nonzero(selected) == 0:
        return mask, {"merged_pairs": 0, "removed_boundary_pixels": 0, "selected_grains": selected_ids}

    selected_labels = set(int(value) for value in np.unique(label_ids[selected]) if value > 0)
    boundary = _white_foreground_mask(mask)
    remove = np.zeros_like(boundary)
    merged_pairs: set[tuple[int, int]] = set()

    ys, xs = np.where(boundary > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nearby = label_ids[max(0, y - 5) : min(label_ids.shape[0], y + 6), max(0, x - 5) : min(label_ids.shape[1], x + 6)]
        ids = sorted(int(value) for value in np.unique(nearby) if int(value) in selected_labels)
        if len(ids) < 2:
            continue
        for left_idx in range(len(ids)):
            for right_idx in range(left_idx + 1, len(ids)):
                merged_pairs.add((ids[left_idx], ids[right_idx]))
        remove[y, x] = 255

    if np.count_nonzero(remove) > 0:
        remove = cv2.dilate(remove, np.ones((5, 5), np.uint8), iterations=1)
        remove = np.where((remove > 0) & (boundary > 0), 255, 0).astype(np.uint8)

    protected = _manual_merge_protected_boundaries(boundary, label_ids, selected_labels)
    protected_removed = int(np.count_nonzero((remove > 0) & (protected > 0)))
    remove[protected > 0] = 0

    cleaned = boundary.copy()
    cleaned[remove > 0] = 0
    return cleaned, {
        "merged_pairs": len(merged_pairs),
        "removed_boundary_pixels": int(np.count_nonzero(remove)),
        "protected_boundary_pixels": protected_removed,
        "selected_grains": selected_ids,
    }


def _manual_merge_protected_boundaries(boundary: np.ndarray, label_ids: np.ndarray, selected_labels: set[int]) -> np.ndarray:
    """Keep third-grain borders and junctions intact during manual merging."""
    if not selected_labels:
        return np.zeros_like(boundary)

    selected_arr = np.array(sorted(selected_labels), dtype=np.int32)
    unselected_regions = ((label_ids > 0) & ~np.isin(label_ids, selected_arr)).astype(np.uint8)
    protected = np.zeros_like(boundary)
    if np.count_nonzero(unselected_regions) > 0:
        contact_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        unselected_contact = cv2.dilate(unselected_regions, contact_kernel, iterations=1)
        protected = np.where((boundary > 0) & (unselected_contact > 0), 255, 0).astype(np.uint8)

    junction_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    selected_contact = np.zeros(boundary.shape, dtype=np.uint8)
    for label_id in selected_labels:
        selected_contact = np.maximum(
            selected_contact,
            cv2.dilate((label_ids == label_id).astype(np.uint8), junction_kernel, iterations=1),
        )
    junction_zone = np.where((protected > 0) & (selected_contact > 0), 255, 0).astype(np.uint8)
    if np.count_nonzero(junction_zone) > 0:
        junction_zone = cv2.dilate(junction_zone, np.ones((3, 3), np.uint8), iterations=1)
        protected = np.where(((protected > 0) | ((junction_zone > 0) & (boundary > 0))), 255, 0).astype(np.uint8)

    return protected


def _decode_label_ids(labels_bgr: np.ndarray) -> np.ndarray:
    b = labels_bgr[..., 0].astype(np.int32)
    g = labels_bgr[..., 1].astype(np.int32)
    r = labels_bgr[..., 2].astype(np.int32)
    return r + g * 256 + b * 65536


def _white_foreground_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary.astype(np.uint8)


def _empty_metrics(microns_per_pixel: float, min_grain_size_um: float) -> dict:
    return {
        "segments": 0,
        "segments_before_filter": 0,
        "mean_um": 0.0,
        "median_um": 0.0,
        "std_um": 0.0,
        "min_um": 0.0,
        "max_um": 0.0,
        "microns_per_pixel": float(microns_per_pixel),
        "min_grain_size_um": float(min_grain_size_um),
    }


def _empty_grain_summary(min_grain_size_um: float) -> dict:
    return {
        "grains": 0,
        "grains_before_filter": 0,
        "rejected_small_grains": 0,
        "excluded_incomplete_edge_grains": 0,
        "included_edge_grains": 0,
        "edge_regions_before_filter": 0,
        "filled_small_grains": 0,
        "min_grain_size_um": float(min_grain_size_um),
        "region_boundary_pixels": 0,
    }


def _step_confidence(
    operation: str,
    mask: np.ndarray,
    raw_mask: np.ndarray | None,
    image_bgr: np.ndarray,
    microns_per_pixel: float,
    min_grain_size_um: float,
    calculate: bool,
    step_stats: dict | None,
    previous_mask: np.ndarray | None,
    metrics: dict,
    grain_summary: dict,
    segmentation_source: str | None,
    quality_options: dict | None,
) -> dict:
    options = _normalize_quality_options(quality_options)
    stats = step_stats or {}
    mask_metrics = _mask_quality_metrics(mask, previous_mask=previous_mask, raw_mask=raw_mask)
    factors: list[str] = []
    scores: list[tuple[float, float]] = []

    density = mask_metrics["boundary_density"]
    density_score = _range_score(density, options["min_boundary_density"], options["max_boundary_density"])
    scores.append((density_score, 0.28))
    if density < options["min_boundary_density"]:
        factors.append(f"Границ мало: {density * 100:.2f}% площади.")
    elif density > options["max_boundary_density"]:
        factors.append(f"Границ слишком много: {density * 100:.2f}% площади.")

    endpoints_score = _upper_bound_score(mask_metrics["endpoints_per_mp"], options["max_endpoints_per_mp"])
    scores.append((endpoints_score, 0.18))
    if mask_metrics["endpoints_per_mp"] > options["max_endpoints_per_mp"]:
        factors.append(f"Много открытых концов: {mask_metrics['endpoints_per_mp']:.0f}/Мп.")

    components_score = _upper_bound_score(mask_metrics["components_per_mp"], 900.0)
    scores.append((components_score, 0.12))
    if mask_metrics["components_per_mp"] > 900.0:
        factors.append(f"Много отдельных фрагментов: {mask_metrics['components_per_mp']:.0f}/Мп.")

    if mask_metrics["change_ratio"] is not None:
        change_score = _upper_bound_score(mask_metrics["change_ratio"], options["max_step_change"])
        scores.append((change_score, 0.22))
        if mask_metrics["change_ratio"] > options["max_step_change"]:
            factors.append(f"Шаг изменил {mask_metrics['change_ratio'] * 100:.1f}% пикселей.")

    if operation == "complete":
        before = float(stats.get("boundary_pixels_before_completion", 0) or 0)
        after = float(stats.get("boundary_pixels_after_completion", 0) or 0)
        added_ratio = max(0.0, after - before) / max(1.0, float(mask_metrics["total_pixels"]))
        completion_score = _upper_bound_score(added_ratio, options["max_step_change"] * 0.75)
        scores.append((completion_score, 0.12))
        if added_ratio > options["max_step_change"] * 0.75:
            factors.append(f"Достраивание добавило {added_ratio * 100:.1f}% площади.")

    if operation == "prune":
        removed_ratio = float(stats.get("removed_skeleton_pixels", 0) or 0) / max(1.0, float(mask_metrics["total_pixels"]))
        prune_score = _upper_bound_score(removed_ratio, options["max_step_change"] * 0.35)
        scores.append((prune_score, 0.10))
        if removed_ratio > options["max_step_change"] * 0.35:
            factors.append(f"Обрезка удалила необычно много скелета: {removed_ratio * 100:.2f}%.")

    if operation == "remove_cracks":
        removed_ratio = float(stats.get("removed_crack_pixels", 0) or 0) / max(1.0, float(mask_metrics["total_pixels"]))
        crack_score = _upper_bound_score(removed_ratio, options["max_step_change"] * 0.5)
        scores.append((crack_score, 0.10))
        if stats.get("color_pairs_analyzed", 0) == 0:
            scores.append((70.0, 0.06))
            factors.append("Не найдено пар областей для цветовой проверки трещин.")
        if removed_ratio > options["max_step_change"] * 0.5:
            factors.append(f"Удаление трещин стерло {removed_ratio * 100:.1f}% площади.")

    if calculate:
        grain_count = int(grain_summary.get("grains", 0) or 0)
        min_grain_count = max(1, int(options["min_grain_count"]))
        grain_score = min(100.0, 100.0 * grain_count / min_grain_count)
        scores.append((grain_score, 0.25))
        if grain_count <= 0:
            factors.append("Зерна не выделены.")
        elif grain_count < min_grain_count:
            factors.append(f"Найдено мало зерен: {grain_count}.")

        before_filter = int(grain_summary.get("grains_before_filter", 0) or 0)
        if before_filter > 0:
            retained_ratio = grain_count / before_filter
            retained_score = _lower_bound_score(retained_ratio, 0.45)
            scores.append((retained_score, 0.08))
            if retained_ratio < 0.45:
                factors.append(f"После фильтра осталось {retained_ratio * 100:.1f}% зерен.")

        mean_um = float(metrics.get("mean_um", 0.0) or 0.0)
        std_um = float(metrics.get("std_um", 0.0) or 0.0)
        if mean_um > 0:
            cv = std_um / mean_um
            scores.append((_upper_bound_score(cv, 1.4), 0.06))
            if cv > 1.4:
                factors.append(f"Высокий разброс размеров: CV {cv:.2f}.")

    score = _weighted_score(scores)
    score = int(round(max(0.0, min(100.0, score))))
    level = "high" if score >= 80 else "medium" if score >= 55 else "low"
    labels = {
        "high": "высокая",
        "medium": "средняя",
        "low": "низкая",
    }
    if not factors:
        factors.append("Показатели в пределах заданных порогов.")

    return {
        "score": score,
        "level": level,
        "label": labels[level],
        "factors": factors[:5],
        "metrics": {
            "boundary_density_pct": round(mask_metrics["boundary_density"] * 100.0, 3),
            "change_pct": None if mask_metrics["change_ratio"] is None else round(mask_metrics["change_ratio"] * 100.0, 3),
            "raw_change_pct": None if mask_metrics["raw_change_ratio"] is None else round(mask_metrics["raw_change_ratio"] * 100.0, 3),
            "endpoints": int(mask_metrics["endpoints"]),
            "endpoints_per_mp": round(float(mask_metrics["endpoints_per_mp"]), 2),
            "components": int(mask_metrics["components"]),
            "components_per_mp": round(float(mask_metrics["components_per_mp"]), 2),
            "junctions": int(mask_metrics["junctions"]),
        },
        "options": options,
    }


def _mask_quality_metrics(
    mask: np.ndarray,
    previous_mask: np.ndarray | None = None,
    raw_mask: np.ndarray | None = None,
) -> dict:
    binary = _white_foreground_mask(mask)
    total_pixels = int(max(1, binary.size))
    boundary_pixels = int(np.count_nonzero(binary))
    area_mp = max(total_pixels / 1_000_000.0, 1e-6)
    labels_count, _labels = cv2.connectedComponents((binary > 0).astype(np.uint8), 8)

    skeleton = skeletonize(binary > 0).astype(np.uint8)
    if np.count_nonzero(skeleton) > 0:
        neighbor_count = cv2.filter2D(skeleton, -1, np.ones((3, 3), dtype=np.uint8))
        degree = np.maximum(neighbor_count - skeleton, 0)
        endpoints = int(np.count_nonzero((skeleton > 0) & (degree == 1)))
        junctions = int(np.count_nonzero((skeleton > 0) & (degree >= 3)))
    else:
        endpoints = 0
        junctions = 0

    previous_binary = _comparable_binary_mask(previous_mask, binary.shape) if previous_mask is not None else None
    raw_binary = _comparable_binary_mask(raw_mask, binary.shape) if raw_mask is not None else None
    return {
        "total_pixels": total_pixels,
        "boundary_pixels": boundary_pixels,
        "boundary_density": boundary_pixels / total_pixels,
        "components": int(max(0, labels_count - 1)),
        "components_per_mp": float(max(0, labels_count - 1) / area_mp),
        "endpoints": endpoints,
        "endpoints_per_mp": float(endpoints / area_mp),
        "junctions": junctions,
        "change_ratio": None if previous_binary is None else float(np.count_nonzero(binary != previous_binary) / total_pixels),
        "raw_change_ratio": None if raw_binary is None else float(np.count_nonzero(binary != raw_binary) / total_pixels),
    }


def _comparable_binary_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    binary = _white_foreground_mask(mask)
    if binary.shape != shape:
        binary = cv2.resize(binary, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return binary


def _range_score(value: float, min_value: float, max_value: float) -> float:
    if min_value <= value <= max_value:
        return 100.0
    if value < min_value:
        if min_value <= 0:
            return 100.0
        return max(0.0, min(100.0, 100.0 * value / min_value))
    return _upper_bound_score(value, max_value)


def _upper_bound_score(value: float, limit: float) -> float:
    if limit <= 0 or value <= limit:
        return 100.0
    return max(0.0, 100.0 - 100.0 * ((value - limit) / limit))


def _lower_bound_score(value: float, limit: float) -> float:
    if limit <= 0 or value >= limit:
        return 100.0
    return max(0.0, min(100.0, 100.0 * value / limit))


def _weighted_score(scores: list[tuple[float, float]]) -> float:
    total_weight = sum(weight for _score, weight in scores if weight > 0)
    if total_weight <= 0:
        return 50.0
    return sum(score * weight for score, weight in scores if weight > 0) / total_weight


def _short_text(value: str, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return f"{text[: max(0, limit - 1)]}…"


def _normalize_alignment_strategy(value) -> str:
    strategy = str(value or "common_crop").strip().lower().replace("-", "_")
    allowed = {"none", "common_crop", "union_canvas", "union_tiles_with_valid_masks"}
    return strategy if strategy in allowed else "common_crop"


def _normalize_segmentation_strategy(value) -> str:
    strategy = str(value or "auto").strip().lower().replace("-", "_")
    aliases = {
        "max": "max_merge",
        "pad_to_7": "padded_to_7",
        "padded_7": "padded_to_7",
        "best7": "best_7",
        "ensemble": "ensemble_of_7",
        "ensemble7": "ensemble_of_7",
    }
    strategy = aliases.get(strategy, strategy)
    allowed = {"auto", "single", "max_merge", "padded_to_7", "best_7", "ensemble_of_7"}
    return strategy if strategy in allowed else "auto"


def _normalize_completion_options(options: dict | None) -> dict:
    options = options or {}
    return {
        "thickness_px": _clamp_int(options.get("thicknessPx", options.get("thickness_px", 2)), 1, 6),
        "directional_length": _clamp_odd(options.get("directionalLength", options.get("directional_length", 13)), 5, 121),
        "endpoint_bridge_distance": _clamp_int(
            options.get("endpointBridgeDistance", options.get("endpoint_bridge_distance", 32)),
            0,
            140,
        ),
        "soft_close_max_size": _clamp_odd(
            options.get("softCloseMaxSize", options.get("soft_close_max_size", 17)),
            7,
            61,
        ),
    }


def _normalize_probability_completion_options(options: dict | None) -> dict:
    options = options or {}
    strong = _clamp_float(options.get("strongThreshold", options.get("strong_threshold", 0.70)), 0.05, 0.99)
    weak = _clamp_float(options.get("weakThreshold", options.get("weak_threshold", 0.30)), 0.01, strong)
    return {
        "strong_threshold": strong,
        "weak_threshold": weak,
        "max_path_distance": _clamp_int(
            options.get("maxPathDistance", options.get("maxGapDistance", options.get("max_path_distance", 64))),
            2,
            240,
        ),
        "min_endpoint_alignment": _clamp_float(
            options.get("minEndpointAlignment", options.get("min_endpoint_alignment", 0.0)), -1.0, 1.0
        ),
        "min_path_mean_probability": _clamp_float(
            options.get("minPathMeanProbability", options.get("min_path_mean_probability", 0.20)), 0.0, 1.0
        ),
        "probability_cost_weight": _clamp_float(
            options.get("probabilityCostWeight", options.get("probability_cost_weight", 1.0)), 0.0, 10.0
        ),
        "length_cost_weight": _clamp_float(
            options.get("lengthCostWeight", options.get("length_cost_weight", 0.08)), 0.0001, 2.0
        ),
        "turn_penalty": _clamp_float(options.get("turnPenalty", options.get("turn_penalty", 0.35)), 0.0, 5.0),
        "max_path_stretch": _clamp_float(
            options.get("maxPathStretch", options.get("max_path_stretch", 2.0)), 1.0, 5.0
        ),
        "search_margin": _clamp_int(options.get("searchMargin", options.get("search_margin", 16)), 2, 96),
        "allow_endpoint_to_segment": bool(
            options.get("allowEndpointToSegment", options.get("allow_endpoint_to_segment", True))
        ),
        "max_candidates_per_endpoint": _clamp_int(
            options.get("maxCandidatesPerEndpoint", options.get("max_candidates_per_endpoint", 4)), 1, 12
        ),
        "max_candidate_paths": _clamp_int(
            options.get("maxCandidatePaths", options.get("max_candidate_paths", 192)), 1, 1024
        ),
        "max_search_nodes": _clamp_int(
            options.get("maxSearchNodes", options.get("max_search_nodes", 20000)), 500, 100000
        ),
    }


def _normalize_grain_graph_options(options: dict | None) -> dict:
    options = options or {}
    return {
        "boundary_threshold": _clamp_float(
            options.get("boundaryThreshold", options.get("boundary_threshold", 0.50)), 0.05, 0.95
        ),
        "merge_threshold": _clamp_float(
            options.get("mergeThreshold", options.get("merge_threshold", 0.48)), 0.0, 1.0
        ),
        "seed_spacing_px": _clamp_int(
            options.get("seedSpacingPx", options.get("seed_spacing_px", 24)), 5, 96
        ),
        "smooth_sigma": _clamp_float(options.get("smoothSigma", options.get("smooth_sigma", 1.4)), 0.0, 8.0),
        "min_region_area_px": _clamp_int(
            options.get("minRegionAreaPx", options.get("min_region_area_px", 36)), 1, 100000
        ),
        "boundary_thickness_px": _clamp_int(
            options.get("boundaryThicknessPx", options.get("boundary_thickness_px", 2)), 1, 6
        ),
    }

def _normalize_crack_options(options: dict | None) -> dict:
    options = options or {}
    return {
        "color_threshold": _clamp_float(options.get("colorThreshold", options.get("color_threshold", 5.0)), 0.0, 40.0),
        "majority": _clamp_float(options.get("majority", 0.90), 0.0, 1.0),
    }


def _normalize_thinning_options(options: dict | None) -> dict:
    options = options or {}
    method = str(options.get("method", options.get("skeleton_method", "zhang_suen"))).strip().lower().replace("-", "_")
    if method not in {"zhang_suen", "guo_hall", "morphological"}:
        method = "zhang_suen"
    return {
        "skeleton_method": method,
        "thickness_px": _clamp_int(options.get("thicknessPx", options.get("thickness_px", 1)), 1, 6),
        "cleanup_min_area": _clamp_int(options.get("cleanupMinArea", options.get("cleanup_min_area", 12)), 0, 10000),
    }


def _normalize_prune_options(options: dict | None) -> dict:
    options = options or {}
    return {
        "max_branch_length": _clamp_int(options.get("maxBranchLength", options.get("max_branch_length", 10000)), 1, 10000),
        "thickness_px": _clamp_int(options.get("thicknessPx", options.get("thickness_px", 2)), 1, 6),
    }



def _reliable_analysis_roi(valid_masks, shape: tuple[int, int]) -> np.ndarray:
    if not valid_masks:
        return np.full(shape, 255, np.uint8)
    normalized = []
    for mask in valid_masks:
        current = mask
        if current.shape[:2] != shape:
            current = cv2.resize(current, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        normalized.append(current > 0)
    coverage = np.sum(np.stack(normalized, axis=0), axis=0)
    required = min(7, len(normalized))
    roi = np.where(coverage >= required, 255, 0).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, 8)
    if component_count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        roi = np.where(labels == largest, 255, 0).astype(np.uint8)
    return roi


def _normalize_quality_options(options: dict | None) -> dict:
    options = options or {}
    min_density = _clamp_float(
        options.get("minBoundaryDensityPct", options.get("min_boundary_density_pct", 0.15)),
        0.0,
        25.0,
    ) / 100.0
    max_density = _clamp_float(
        options.get("maxBoundaryDensityPct", options.get("max_boundary_density_pct", 24.0)),
        0.1,
        80.0,
    ) / 100.0
    if max_density < min_density:
        max_density = min_density
    return {
        "min_boundary_density": min_density,
        "max_boundary_density": max_density,
        "max_step_change": _clamp_float(
            options.get("maxStepChangePct", options.get("max_step_change_pct", 18.0)),
            0.0,
            100.0,
        ) / 100.0,
        "max_endpoints_per_mp": _clamp_float(
            options.get("maxEndpointsPerMp", options.get("max_endpoints_per_mp", 2500.0)),
            0.0,
            100000.0,
        ),
        "min_grain_count": _clamp_int(options.get("minGrainCount", options.get("min_grain_count", 5)), 1, 100000),
    }


def _clamp_int(value, min_value: int, max_value: int) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = min_value
    return max(min_value, min(max_value, parsed))


def _clamp_odd(value, min_value: int, max_value: int) -> int:
    parsed = _clamp_int(value, min_value, max_value)
    if parsed % 2 == 0:
        parsed += 1
    return min(parsed, max_value if max_value % 2 == 1 else max_value - 1)


def _clamp_float(value, min_value: float, max_value: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = min_value
    return max(min_value, min(max_value, parsed))


def _grain_scale(value, settings: dict) -> tuple[float, float]:
    microns_per_pixel = float(value)
    min_grain_size_um = float(settings.get("minGrainSizeUm", 0.0) or 0.0)
    if not isfinite(microns_per_pixel) or microns_per_pixel <= 0:
        raise ValueError("Microns per pixel must be finite and positive")
    if not isfinite(min_grain_size_um) or min_grain_size_um < 0:
        raise ValueError("Minimum grain size must be finite and non-negative")
    return microns_per_pixel, min_grain_size_um


def _ecpn_threshold_from_control(
    options: dict,
    sensitivity_key: str,
    threshold_key: str,
) -> float:
    """Convert intuitive sensitivity into the model's minimum response threshold."""
    if sensitivity_key in options:
        sensitivity = float(options[sensitivity_key])
        if not np.isfinite(sensitivity) or not 0.05 <= sensitivity <= 0.95:
            raise ValueError("ECPN sensitivity must be between 0.05 and 0.95")
        return round(1.0 - sensitivity, 6)

    threshold = float(options.get(threshold_key, 0.5) or 0.5)
    if not np.isfinite(threshold) or not 0.05 <= threshold <= 0.95:
        raise ValueError("ECPN threshold must be between 0.05 and 0.95")
    return threshold


def _skipped_crack_stats(mask: np.ndarray) -> dict:
    return {
        "enabled": False,
        "removed_crack_components": 0,
        "removed_crack_pixels": 0,
        "protected_junction_pixels": 0,
        "preserved_small_grain_pixels": 0,
        "crack_candidate_pixels": 0,
        "input_boundary_pixels": int(np.count_nonzero(mask)),
    }


def _write_bright_overlay(image_bgr: np.ndarray, mask: np.ndarray, path: Path) -> None:
    visible_mask = cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    overlay = image_bgr.copy()
    overlay[visible_mask] = (0, 255, 255)
    overlay = cv2.addWeighted(image_bgr, 0.45, overlay, 0.55, 0)
    overlay[visible_mask] = (0, 255, 255)
    imwrite_unicode(path, overlay)


def _write_completion_highlight(previous_mask: np.ndarray, completed_mask: np.ndarray, path: Path) -> None:
    previous = _white_foreground_mask(previous_mask)
    completed = _white_foreground_mask(completed_mask)
    if previous.shape != completed.shape:
        previous = cv2.resize(previous, (completed.shape[1], completed.shape[0]), interpolation=cv2.INTER_NEAREST)

    added = np.where((completed > 0) & (previous == 0), 255, 0).astype(np.uint8)
    view = np.zeros((*completed.shape, 3), dtype=np.uint8)
    view[completed > 0] = (255, 255, 255)
    view[added > 0] = (0, 255, 0)
    imwrite_unicode(path, view)


def _save_video_frame_exports(run_id: str, prepared) -> dict:
    root = OUTPUT_DIR / "video_frames" / run_id
    original_dir = root / "original_frames"
    aligned_dir = root / "aligned_common_fragment"
    original_fragment_dir = root / "original_orientation_common_fragment"
    valid_mask_dir = root / "valid_masks"

    for directory in (original_dir, aligned_dir, original_fragment_dir, valid_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    angles = prepared.stats.get("angles_deg") or [0.0 for _ in prepared.images]
    original_urls: list[str] = []
    aligned_urls: list[str] = []
    original_fragment_urls: list[str] = []
    valid_mask_urls: list[str] = []

    for index, (source_image, aligned_fragment) in enumerate(zip(prepared.source_images, prepared.images), start=1):
        angle = float(angles[index - 1]) if index - 1 < len(angles) else 0.0
        original_path = original_dir / f"frame_{index:03d}_original.png"
        aligned_path = aligned_dir / f"frame_{index:03d}_aligned_common.png"
        original_fragment_path = original_fragment_dir / f"frame_{index:03d}_original_orientation_common.png"

        imwrite_unicode(original_path, source_image)
        imwrite_unicode(aligned_path, aligned_fragment)
        imwrite_unicode(original_fragment_path, _rotate_fragment(aligned_fragment, angle))

        original_urls.append(f"/outputs/video_frames/{run_id}/original_frames/{original_path.name}")
        aligned_urls.append(f"/outputs/video_frames/{run_id}/aligned_common_fragment/{aligned_path.name}")
        original_fragment_urls.append(
            f"/outputs/video_frames/{run_id}/original_orientation_common_fragment/{original_fragment_path.name}"
        )
        if prepared.valid_masks and index - 1 < len(prepared.valid_masks):
            valid_mask_path = valid_mask_dir / f"frame_{index:03d}_valid_mask.png"
            imwrite_unicode(valid_mask_path, prepared.valid_masks[index - 1])
            valid_mask_urls.append(f"/outputs/video_frames/{run_id}/valid_masks/{valid_mask_path.name}")

    return {
        "root_dir": str(root),
        "root_url": f"/outputs/video_frames/{run_id}",
        "original_frames_dir": str(original_dir),
        "aligned_common_fragment_dir": str(aligned_dir),
        "original_orientation_common_fragment_dir": str(original_fragment_dir),
        "valid_mask_dir": str(valid_mask_dir),
        "original_frame_urls": original_urls,
        "aligned_common_fragment_urls": aligned_urls,
        "prepared_fragment_urls": aligned_urls,
        "original_orientation_common_fragment_urls": original_fragment_urls,
        "valid_mask_urls": valid_mask_urls,
    }


def _rotate_fragment(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return image_bgr.copy()

    height, width = image_bgr.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _segment_prepared_images(
    prepared,
    segmentation_strategy: str = "auto",
    threshold: float = 0.5,
):
    segmenter = get_segmenter()
    return segmenter.segment_images_detailed(
        prepared.images,
        threshold=threshold,
        strategy=segmentation_strategy,
        valid_masks=prepared.valid_masks,
    )


def _prepare_uploaded_data(
    run_id: str,
    data_mode: str,
    image: UploadFile | None,
    images: list[UploadFile] | None,
    video: UploadFile | None,
    has_sample_rotation: bool,
    angle_step_deg: float,
    video_frame_count: int,
    alignment_strategy: str,
):
    source_dir = _run_output_dir(run_id) / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    if data_mode == "single":
        if image is None:
            raise HTTPException(status_code=400, detail="Single image mode requires image")
        image_path = _save_upload(image, source_dir, "single", 0)
        return prepare_images(load_image_paths([image_path])), [_output_url(image_path)]

    if data_mode == "multi":
        if images is None:
            image_uploads = []
        elif isinstance(images, list):
            image_uploads = images
        else:
            image_uploads = [images]
        if not image_uploads:
            raise HTTPException(status_code=400, detail="Multi image mode requires images")
        image_paths = [_save_upload(upload, source_dir, "multi", index) for index, upload in enumerate(image_uploads)]
        return prepare_images(
            load_image_paths(image_paths),
            has_sample_rotation=has_sample_rotation,
            angle_step_deg=angle_step_deg,
            alignment_strategy=alignment_strategy,
        ), [_output_url(path) for path in image_paths]

    if data_mode == "video":
        if video is None:
            raise HTTPException(status_code=400, detail="Video mode requires video")
        video_path = _save_upload(video, source_dir, "video", 0)
        return prepare_video(
            video_path,
            frame_count=video_frame_count,
            alignment_strategy=alignment_strategy,
        ), [_output_url(video_path)]

    raise HTTPException(status_code=400, detail=f"Unsupported data mode: {data_mode}")


def _save_upload(upload: UploadFile, directory: Path, prefix: str, index: int) -> Path:
    suffix = Path(upload.filename or f"{prefix}.bin").suffix or ".bin"
    stem = Path(upload.filename or prefix).stem
    safe_stem = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in stem)[:80] or prefix
    path = directory / f"{index + 1:03d}_{prefix}_{safe_stem}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path

if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
