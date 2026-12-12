from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .image_io import imread_unicode


@dataclass
class PreparedData:
    images: list[np.ndarray]
    analysis_image: np.ndarray
    stats: dict
    source_images: list[np.ndarray]
    valid_masks: list[np.ndarray] | None = None


@dataclass
class FeatureSet:
    keypoints: tuple
    descriptors: np.ndarray | None


def load_image_paths(paths: list[Path]) -> list[np.ndarray]:
    images = [imread_unicode(path, cv2.IMREAD_COLOR) for path in paths]
    return [_ensure_bgr(image) for image in images]


def _sample_video_frames(video_path: Path, frame_count: int) -> tuple[list[np.ndarray], list[int]]:
    frame_count = int(np.clip(frame_count, 1, 360))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames: list[np.ndarray] = []
    selected_indices: list[int] = []
    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            for index in range(frame_count):
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(_ensure_bgr(frame))
                selected_indices.append(index)
        else:
            indices = np.linspace(0, total_frames - 1, min(frame_count, total_frames), dtype=int)
            for index in map(int, indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if ok:
                    frames.append(_ensure_bgr(frame))
                    selected_indices.append(index)
    finally:
        capture.release()

    if not frames:
        raise ValueError("Could not extract frames from video")
    return frames, selected_indices


def _tracked_video_frames(
    video_path: Path,
    frame_count: int,
) -> tuple[list[np.ndarray], list[np.ndarray], dict, dict]:
    frame_count = int(np.clip(frame_count, 1, 360))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if total_frames <= 0:
        capture.release()
        raise ValueError(
            "Не удалось определить количество кадров и построить надёжную траекторию видео. "
            "Перекодируйте ролик в обычный MP4 (H.264) и повторите загрузку."
        )

    frame_count = min(frame_count, total_frames)

    if frame_count == 1:
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise ValueError("Could not extract a frame from video")
        identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        stats = _video_registration_stats([0], [identity], [])
        return [_ensure_bgr(frame)], [identity], stats, {
            "method": "single_video_frame",
            "selected_frame_indices": [0],
            "tracking_steps": 0,
        }

    duration_seconds = total_frames / fps if fps > 0 else 0.0
    requested_tracking_fps = frame_count / duration_seconds if duration_seconds > 0 else 10.0
    tracking_fps = min(fps, max(10.0, requested_tracking_fps)) if fps > 0 else 10.0
    stride = max(1, int(np.floor(fps / tracking_fps))) if fps > 0 else 1
    first_frame: np.ndarray | None = None
    last_frame: np.ndarray | None = None
    previous_gray: np.ndarray | None = None
    previous_index: int | None = None
    cumulative_small = np.eye(3, dtype=np.float64)
    tracking_steps: list[dict] = []
    trajectory: list[dict] = []
    resize_scale = 1.0

    for index in range(total_frames):
        ok, frame = capture.read()
        if not ok:
            break
        if index != 0 and index != total_frames - 1 and index % stride != 0:
            continue

        frame = _ensure_bgr(frame)
        if first_frame is None:
            first_frame = frame.copy()
        last_frame = frame.copy()
        height, width = frame.shape[:2]
        resize_scale = min(1.0, 480.0 / max(1, width))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if resize_scale < 1.0:
            gray = cv2.resize(gray, None, fx=resize_scale, fy=resize_scale, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        if previous_gray is not None and previous_index is not None:
            step_matrix, step_stats = _estimate_video_optical_flow_step(previous_gray, gray)
            if step_matrix is None:
                capture.release()
                raise ValueError(
                    f"Не удалось надёжно отследить движение видео между кадрами {previous_index} и {index}. "
                    "Попробуйте видео без резких рывков и сильного смаза."
                )
            cumulative_small = cumulative_small @ np.vstack([step_matrix, [0.0, 0.0, 1.0]])
            tracking_steps.append({"from": previous_index, "to": index, **step_stats})

        trajectory.append(
            {
                "index": index,
                "transform": _small_to_full_affine(cumulative_small[:2], resize_scale),
                "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
            }
        )

        previous_gray = gray
        previous_index = index

    capture.release()
    if first_frame is None or last_frame is None or len(trajectory) < frame_count:
        raise ValueError("Could not extract enough tracked frames from video")

    direct_matrix, direct_stats = _direct_video_loop_closure(first_frame, last_frame)
    loop_closure_applied = direct_matrix is not None
    if direct_matrix is not None:
        final_tracked = _small_to_full_affine(cumulative_small[:2], resize_scale)
        correction = _affine_to_homogeneous(direct_matrix) @ np.linalg.inv(_affine_to_homogeneous(final_tracked))
        for record in trajectory:
            record["transform"] = np.asarray(
                (
                    _fractional_similarity(correction, record["index"] / max(1, total_frames - 1))
                    @ _affine_to_homogeneous(record["transform"])
                )[:2],
                dtype=np.float32,
            )

    selected, angle_span_deg = _select_video_trajectory_records(trajectory, frame_count)
    selected_indices = [int(item["index"]) for item in selected]
    transforms = [np.asarray(item["transform"], dtype=np.float32) for item in selected]
    frames = _read_video_frames(video_path, selected_indices)

    registration_stats = _video_registration_stats(selected_indices, transforms, tracking_steps)
    tracking_summary = {
        "method": "dense_optical_flow_with_loop_closure",
        "total_video_frames": total_frames,
        "fps": fps,
        "tracking_stride": stride,
        "tracking_steps": len(tracking_steps),
        "minimum_inliers": min((int(item["inliers"]) for item in tracking_steps), default=0),
        "median_inliers": float(np.median([item["inliers"] for item in tracking_steps])) if tracking_steps else 0.0,
        "selected_frame_indices": selected_indices,
        "selected_frame_sharpness": [float(item["sharpness"]) for item in selected],
        "tracked_angle_span_deg": angle_span_deg,
        "selection_method": "uniform_rotation_with_sharpness",
        "loop_closure_applied": loop_closure_applied,
        "loop_closure": direct_stats,
    }
    registration_stats["tracking"] = tracking_summary
    return frames, transforms, registration_stats, tracking_summary


def _select_video_trajectory_records(
    trajectory: list[dict],
    frame_count: int,
) -> tuple[list[dict], float]:
    raw_angles = np.array(
        [np.arctan2(record["transform"][1, 0], record["transform"][0, 0]) for record in trajectory],
        dtype=np.float64,
    )
    unwrapped_angles = np.unwrap(raw_angles)
    angle_span = float(abs(unwrapped_angles[-1] - unwrapped_angles[0]))
    use_angles = angle_span >= np.radians(10.0)
    axis = unwrapped_angles if use_angles else np.array([record["index"] for record in trajectory], dtype=np.float64)
    targets = np.linspace(axis[0], axis[-1], frame_count)
    spacing = abs(float(targets[1] - targets[0])) if frame_count > 1 else 1.0
    window = max(spacing * 0.34, 1e-9)
    sharpness_values = np.array([float(record["sharpness"]) for record in trajectory], dtype=np.float64)
    sharpness_scale = max(float(np.median(sharpness_values)), 1e-6)
    selected_indices: list[int] = []

    for target in targets:
        distances = np.abs(axis - target)
        eligible = [
            index
            for index, distance in enumerate(distances)
            if distance <= window and index not in selected_indices
        ]
        if not eligible:
            eligible = [index for index in np.argsort(distances) if int(index) not in selected_indices][:1]
        best = max(
            eligible,
            key=lambda index: (
                sharpness_values[index] / sharpness_scale
                - 0.35 * float(distances[index] / max(spacing, 1e-9))
            ),
        )
        selected_indices.append(int(best))

    selected = sorted((trajectory[index] for index in selected_indices), key=lambda record: record["index"])
    return selected, float(np.degrees(angle_span))


def _read_video_frames(video_path: Path, indices: list[int]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not reopen video: {video_path}")
    frames: list[np.ndarray] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Could not extract tracked video frame {index}")
        frames.append(_ensure_bgr(frame))
    capture.release()
    return frames


def _estimate_video_optical_flow_step(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
) -> tuple[np.ndarray | None, dict]:
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=900,
        qualityLevel=0.006,
        minDistance=5,
        blockSize=7,
    )
    if points is None or len(points) < 20:
        return None, {"reason": "not_enough_tracking_features", "features": 0 if points is None else len(points)}

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.01),
    )
    if next_points is None or status is None:
        return None, {"reason": "optical_flow_failed", "features": len(points)}

    valid = status.reshape(-1) > 0
    previous_points = points.reshape(-1, 2)[valid]
    current_points = next_points.reshape(-1, 2)[valid]
    tracked = len(current_points)
    if tracked < 20:
        return None, {"reason": "not_enough_tracked_points", "features": len(points), "tracked": tracked}

    matrix, inliers = cv2.estimateAffinePartial2D(
        current_points,
        previous_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=3000,
        confidence=0.995,
        refineIters=20,
    )
    if matrix is None or inliers is None:
        return None, {"reason": "tracking_ransac_failed", "features": len(points), "tracked": tracked}

    matrix = np.asarray(matrix, dtype=np.float32)
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = float(inlier_count / max(1, tracked))
    scale = _affine_scale(matrix)
    rotation = _affine_rotation_deg(matrix)
    accepted = (
        inlier_count >= 15
        and inlier_ratio >= 0.18
        and 0.88 <= scale <= 1.12
        and abs(rotation) <= 20.0
        and _affine_determinant(matrix) > 0
    )
    stats = {
        "features": len(points),
        "tracked": tracked,
        "inliers": inlier_count,
        "inlier_ratio": inlier_ratio,
        "step_rotation_deg": rotation,
        "step_scale": scale,
    }
    if not accepted:
        stats["reason"] = "implausible_video_motion"
        return None, stats
    return matrix, stats


def _direct_video_loop_closure(
    first_frame: np.ndarray,
    last_frame: np.ndarray,
) -> tuple[np.ndarray | None, dict]:
    detector, norm_type, detector_name = _create_feature_detector()
    source = _compute_features(last_frame, detector)
    target = _compute_features(first_frame, detector)
    height, width = first_frame.shape[:2]
    matrix, stats = _estimate_affine_from_features(
        source,
        target,
        norm_type,
        source_index=-1,
        target_label="video_first_frame",
        image_size=(width, height),
    )
    return matrix, {"feature_detector": detector_name, **stats}


def _small_to_full_affine(matrix: np.ndarray, resize_scale: float) -> np.ndarray:
    full = np.asarray(matrix, dtype=np.float64).copy()
    full[:, 2] /= max(resize_scale, 1e-9)
    return np.asarray(full, dtype=np.float32)


def _affine_to_homogeneous(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])


def _fractional_similarity(matrix: np.ndarray, fraction: float) -> np.ndarray:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    angle = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    scale = max(1e-9, float(np.hypot(matrix[0, 0], matrix[1, 0])))
    partial_angle = angle * fraction
    partial_scale = float(np.exp(np.log(scale) * fraction))
    cosine = np.cos(partial_angle) * partial_scale
    sine = np.sin(partial_angle) * partial_scale
    return np.array(
        [
            [cosine, -sine, matrix[0, 2] * fraction],
            [sine, cosine, matrix[1, 2] * fraction],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _video_registration_stats(
    selected_indices: list[int],
    transforms: list[np.ndarray],
    tracking_steps: list[dict],
) -> dict:
    frames = []
    for output_index, (source_index, matrix) in enumerate(zip(selected_indices, transforms)):
        applied_rotation = _affine_rotation_deg(matrix)
        frames.append(
            {
                "frame_index": output_index,
                "source_frame_index": int(source_index),
                "method": "video_optical_flow_trajectory",
                "sample_angle_deg": float(-applied_rotation),
                "applied_rotation_deg": float(applied_rotation),
                "scale": float(_affine_scale(matrix)),
                "matrix": _matrix_to_list(matrix),
            }
        )
    return {
        "method": "video_optical_flow_trajectory",
        "feature_detector": "shi_tomasi_lk",
        "frames": frames,
        "feature_registered_frames": max(0, len(frames) - 1),
        "tracking_steps": len(tracking_steps),
    }


def prepare_video(
    video_path: Path,
    frame_count: int,
    alignment_strategy: str = "union_tiles_with_valid_masks",
) -> PreparedData:
    if _normalize_alignment_strategy(alignment_strategy) == "none":
        frames, selected_indices = _sample_video_frames(video_path, frame_count)
        prepared = prepare_images(frames, alignment_strategy="none")
        prepared.stats["video_tracking"] = {
            "method": "disabled_by_user",
            "selected_frame_indices": selected_indices,
            "tracking_steps": 0,
        }
        prepared.stats["selected_frame_indices"] = selected_indices
        return prepared

    frames, transforms, registration_stats, tracking_summary = _tracked_video_frames(
        video_path,
        frame_count,
    )
    prepared = prepare_images(
        frames,
        alignment_strategy=alignment_strategy,
        alignment_transforms=transforms,
        registration_stats=registration_stats,
    )
    prepared.stats["video_tracking"] = tracking_summary
    prepared.stats["selected_frame_indices"] = tracking_summary["selected_frame_indices"]
    return prepared


def prepare_images(
    images: list[np.ndarray],
    has_sample_rotation: bool = False,
    angle_step_deg: float = 0.0,
    alignment_strategy: str = "common_crop",
    alignment_transforms: list[np.ndarray] | None = None,
    registration_stats: dict | None = None,
) -> PreparedData:
    if not images:
        raise ValueError("No images provided")

    resized = _resize_to_reference([_ensure_bgr(image) for image in images])
    alignment_strategy = _normalize_alignment_strategy(alignment_strategy)
    alignment_stats: dict = {
        "input_images": len(images),
        "reference_size": {"width": int(resized[0].shape[1]), "height": int(resized[0].shape[0])},
        "has_sample_rotation": bool(has_sample_rotation),
        "angle_step_deg": float(angle_step_deg),
        "alignment_strategy": alignment_strategy,
    }
    valid_masks: list[np.ndarray] | None = None

    should_align = len(resized) > 1 and alignment_strategy != "none"
    alignment_stats["automatic_alignment"] = bool(should_align)

    if should_align:
        angle_hints = [float(index * angle_step_deg) for index in range(len(resized))]
        if alignment_transforms is not None and len(alignment_transforms) != len(resized):
            raise ValueError("The number of alignment transforms must match the number of images")
        if alignment_strategy == "common_crop":
            prepared, crop_stats = align_rotated_images_to_common_crop(
                resized,
                angle_hints,
                use_angle_hints=has_sample_rotation,
                transforms=alignment_transforms,
                registration_stats=registration_stats,
            )
        else:
            prepared, valid_masks, crop_stats = align_rotated_images_to_union_canvas(
                resized,
                angle_hints,
                fill_invalid=alignment_strategy == "union_tiles_with_valid_masks",
                use_angle_hints=has_sample_rotation,
                transforms=alignment_transforms,
                registration_stats=registration_stats,
            )
        alignment_stats.update(crop_stats)
        alignment_stats["angle_hints_deg"] = angle_hints
        alignment_stats["angles_deg"] = crop_stats.get("sample_angles_deg", angle_hints)
    else:
        prepared = resized
        alignment_stats["angles_deg"] = [0.0 for _ in resized]
        alignment_stats.update(
            {
                "common_crop": {
                    "x": 0,
                    "y": 0,
                    "width": int(resized[0].shape[1]),
                    "height": int(resized[0].shape[0]),
                }
            }
        )

    analysis_image = _analysis_image_from_prepared(prepared, valid_masks)
    alignment_stats["prepared_size"] = {
        "width": int(analysis_image.shape[1]),
        "height": int(analysis_image.shape[0]),
    }
    if valid_masks is not None:
        alignment_stats["valid_mask_count"] = len(valid_masks)
    return PreparedData(
        images=prepared,
        analysis_image=analysis_image,
        stats=alignment_stats,
        source_images=resized,
        valid_masks=valid_masks,
    )


def align_rotated_images_to_common_crop(
    images: list[np.ndarray],
    angles_deg: list[float],
    use_angle_hints: bool = False,
    transforms: list[np.ndarray] | None = None,
    registration_stats: dict | None = None,
) -> tuple[list[np.ndarray], dict]:
    reference_h, reference_w = images[0].shape[:2]
    aligned_images: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    if transforms is None:
        transforms, registration_stats = estimate_alignment_transforms(images, angles_deg, use_angle_hints)
    registration_stats = registration_stats or {"method": "precomputed", "frames": []}

    for image, matrix in zip(images, transforms):
        image = cv2.resize(image, (reference_w, reference_h), interpolation=cv2.INTER_AREA)
        aligned = cv2.warpAffine(
            image,
            matrix,
            (reference_w, reference_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        valid = cv2.warpAffine(
            np.full((reference_h, reference_w), 255, dtype=np.uint8),
            matrix,
            (reference_w, reference_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        aligned_images.append(aligned)
        valid_masks.append(valid > 0)

    common_mask = np.logical_and.reduce(valid_masks)
    x, y, width, height = largest_axis_aligned_rectangle(common_mask)
    if width <= 0 or height <= 0:
        ys, xs = np.nonzero(common_mask)
        if xs.size == 0 or ys.size == 0:
            raise ValueError("Could not find common region for rotated images")
        x, y, width, height = cv2.boundingRect(np.column_stack([xs, ys]).astype(np.int32))

    cropped = [image[y : y + height, x : x + width].copy() for image in aligned_images]
    stats = {
        "common_crop": {"x": int(x), "y": int(y), "width": int(width), "height": int(height)},
        "common_crop_area_ratio": float((width * height) / max(1, reference_w * reference_h)),
        "registration": registration_stats,
        "sample_angles_deg": [
            float(frame.get("sample_angle_deg", 0.0))
            for frame in registration_stats.get("frames", [])
        ],
        "applied_rotation_deg": [
            float(frame.get("applied_rotation_deg", 0.0))
            for frame in registration_stats.get("frames", [])
        ],
    }
    return cropped, stats


def align_rotated_images_to_union_canvas(
    images: list[np.ndarray],
    angles_deg: list[float],
    fill_invalid: bool = False,
    use_angle_hints: bool = False,
    transforms: list[np.ndarray] | None = None,
    registration_stats: dict | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    reference_h, reference_w = images[0].shape[:2]
    if transforms is None:
        transforms, registration_stats = estimate_alignment_transforms(images, angles_deg, use_angle_hints)
    registration_stats = registration_stats or {"method": "precomputed", "frames": []}
    canvas_w, canvas_h, offset_x, offset_y = _union_canvas_bounds(reference_w, reference_h, transforms)

    aligned_images: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    for image, matrix in zip(images, transforms):
        image = cv2.resize(image, (reference_w, reference_h), interpolation=cv2.INTER_AREA)
        canvas_matrix = np.asarray(matrix, dtype=np.float32).copy()
        canvas_matrix[0, 2] += offset_x
        canvas_matrix[1, 2] += offset_y
        aligned = cv2.warpAffine(
            image,
            canvas_matrix,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        valid = cv2.warpAffine(
            np.full((reference_h, reference_w), 255, dtype=np.uint8),
            canvas_matrix,
            (canvas_w, canvas_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        aligned_images.append(aligned)
        valid_masks.append(valid)

    common_mask = np.logical_and.reduce([mask > 0 for mask in valid_masks])
    union_mask = np.logical_or.reduce([mask > 0 for mask in valid_masks])
    common_x, common_y, common_w, common_h = largest_axis_aligned_rectangle(common_mask)
    if fill_invalid:
        composite = _composite_valid_pixels(aligned_images, valid_masks)
        aligned_images = [
            np.where((mask > 0)[..., None], image, composite).astype(np.uint8)
            for image, mask in zip(aligned_images, valid_masks)
        ]

    union_area = int(np.count_nonzero(union_mask))
    common_area = int(common_w * common_h)
    reference_area = max(1, reference_w * reference_h)
    stats = {
        "union_canvas": {
            "x": int(-offset_x),
            "y": int(-offset_y),
            "width": int(canvas_w),
            "height": int(canvas_h),
        },
        "common_crop": {
            "x": int(common_x),
            "y": int(common_y),
            "width": int(common_w),
            "height": int(common_h),
        },
        "common_crop_area_ratio": float(common_area / reference_area),
        "union_valid_area_ratio": float(union_area / reference_area),
        "union_canvas_area_ratio": float((canvas_w * canvas_h) / reference_area),
        "invalid_pixels_filled": bool(fill_invalid),
        "valid_pixel_ratio_per_frame": [
            float(np.count_nonzero(mask) / max(1, mask.size))
            for mask in valid_masks
        ],
        "registration": registration_stats,
        "sample_angles_deg": [
            float(frame.get("sample_angle_deg", 0.0))
            for frame in registration_stats.get("frames", [])
        ],
        "applied_rotation_deg": [
            float(frame.get("applied_rotation_deg", 0.0))
            for frame in registration_stats.get("frames", [])
        ],
        "comparison": {
            "baseline": "common_crop",
            "selected": "union_tiles_with_valid_masks" if fill_invalid else "union_canvas",
            "common_crop_pixels": int(common_area),
            "union_valid_pixels": int(union_area),
            "extra_valid_pixels_vs_common": int(max(0, union_area - common_area)),
        },
    }
    return aligned_images, valid_masks, stats


def estimate_alignment_transforms(
    images: list[np.ndarray],
    angle_hints_deg: list[float],
    use_angle_hints: bool = False,
) -> tuple[list[np.ndarray], dict]:
    height, width = images[0].shape[:2]
    identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    transforms: list[np.ndarray] = [identity.copy()]
    frame_stats: list[dict] = [
        {
            "frame_index": 0,
            "method": "reference",
            "sample_angle_deg": 0.0,
            "applied_rotation_deg": 0.0,
            "matrix": _matrix_to_list(identity),
        }
    ]

    detector, norm_type, detector_name = _create_feature_detector()
    features = [_compute_features(image, detector) for image in images]
    rotation_center: tuple[float, float] | None = None
    center_stats: dict | None = None

    for index, image in enumerate(images[1:], start=1):
        angle_hint = float(angle_hints_deg[index]) if index < len(angle_hints_deg) else 0.0
        matrix, stats = _estimate_affine_from_features(
            source=features[index],
            target=features[0],
            norm_type=norm_type,
            source_index=index,
            target_label="reference",
            image_size=(width, height),
        )

        if matrix is None and index > 1:
            step_matrix, step_stats = _estimate_affine_from_features(
                source=features[index],
                target=features[index - 1],
                norm_type=norm_type,
                source_index=index,
                target_label="previous",
                image_size=(width, height),
            )
            if step_matrix is not None:
                matrix = _compose_affine(transforms[index - 1], step_matrix)
                stats = {
                    "method": "feature_affine_previous_composed",
                    "target": "previous",
                    "current_to_previous": step_stats,
                }

        if matrix is None and use_angle_hints:
            if rotation_center is None:
                rotation_center, center_stats = estimate_rotation_center(images)
            matrix = np.asarray(cv2.getRotationMatrix2D(rotation_center, -angle_hint, 1.0), dtype=np.float32)
            stats = {
                "method": "angle_hint_fallback",
                "reason": stats.get("reason", "feature_registration_failed") if stats else "feature_registration_failed",
                "angle_hint_deg": angle_hint,
            }

        if matrix is None:
            matrix = identity.copy()
            stats = {
                "method": "identity_after_registration_failure",
                "reason": stats.get("reason", "feature_registration_failed") if stats else "feature_registration_failed",
            }

        applied_rotation = _affine_rotation_deg(matrix)
        scale = _affine_scale(matrix)
        frame_stats.append(
            {
                "frame_index": index,
                "method": stats.get("method", "unknown"),
                "target": stats.get("target", "reference"),
                "matches": int(stats.get("matches", 0) or 0),
                "inliers": int(stats.get("inliers", 0) or 0),
                "inlier_ratio": float(stats.get("inlier_ratio", 0.0) or 0.0),
                "angle_hint_deg": angle_hint,
                "sample_angle_deg": float(-applied_rotation),
                "applied_rotation_deg": float(applied_rotation),
                "scale": float(scale),
                "matrix": _matrix_to_list(matrix),
                "details": stats,
            }
        )
        transforms.append(np.asarray(matrix, dtype=np.float32))

    methods = [frame["method"] for frame in frame_stats[1:]]
    return transforms, {
        "method": "automatic_feature_affine",
        "feature_detector": detector_name,
        "frames": frame_stats,
        "feature_registered_frames": sum(1 for method in methods if method.startswith("feature_affine")),
        "fallback_frames": sum(1 for method in methods if method.endswith("fallback")),
        "rotation_center": (
            {"x": float(rotation_center[0]), "y": float(rotation_center[1])}
            if rotation_center is not None
            else None
        ),
        "rotation_center_estimation": center_stats,
    }


def estimate_rotation_center(images: list[np.ndarray]) -> tuple[tuple[float, float], dict]:
    height, width = images[0].shape[:2]
    fallback_center = ((width - 1) / 2.0, (height - 1) / 2.0)
    centers: list[tuple[float, float]] = []
    estimates: list[dict] = []

    reference = _feature_gray(images[0])
    detector = cv2.ORB_create(nfeatures=2500)
    ref_keypoints, ref_descriptors = detector.detectAndCompute(reference, None)
    if ref_descriptors is None or len(ref_keypoints) < 12:
        return fallback_center, {
            "method": "image_center_fallback",
            "reason": "not_enough_reference_features",
            "estimated_pairs": 0,
        }

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for index, image in enumerate(images[1:], start=1):
        current = _feature_gray(image)
        keypoints, descriptors = detector.detectAndCompute(current, None)
        if descriptors is None or len(keypoints) < 12:
            continue

        matches = matcher.match(descriptors, ref_descriptors)
        matches = sorted(matches, key=lambda match: match.distance)[:120]
        if len(matches) < 10:
            continue

        src = np.float32([keypoints[match.queryIdx].pt for match in matches]).reshape(-1, 1, 2)
        dst = np.float32([ref_keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 1, 2)
        matrix, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=3000,
            confidence=0.98,
        )
        if matrix is None or inliers is None:
            continue

        center = _center_from_affine(matrix)
        if center is None:
            continue

        cx, cy = center
        if not (-0.25 * width <= cx <= 1.25 * width and -0.25 * height <= cy <= 1.25 * height):
            continue

        inlier_count = int(np.count_nonzero(inliers))
        centers.append((float(cx), float(cy)))
        estimates.append({"frame_index": index, "x": float(cx), "y": float(cy), "inliers": inlier_count})

    if not centers:
        return fallback_center, {
            "method": "image_center_fallback",
            "reason": "could_not_estimate_from_features",
            "estimated_pairs": 0,
        }

    center_array = np.array(centers, dtype=np.float32)
    center = np.median(center_array, axis=0)
    return (float(center[0]), float(center[1])), {
        "method": "orb_affine_median",
        "estimated_pairs": len(centers),
        "per_frame": estimates,
        "fallback_center": {"x": float(fallback_center[0]), "y": float(fallback_center[1])},
    }


def _feature_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(_ensure_bgr(image), cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _create_feature_detector():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01), cv2.NORM_L2, "sift"
    return cv2.ORB_create(nfeatures=6000, fastThreshold=7), cv2.NORM_HAMMING, "orb"


def _compute_features(image: np.ndarray, detector) -> FeatureSet:
    keypoints, descriptors = detector.detectAndCompute(_feature_gray(image), None)
    return FeatureSet(tuple(keypoints or ()), descriptors)


def _estimate_affine_from_features(
    source: FeatureSet,
    target: FeatureSet,
    norm_type: int,
    source_index: int,
    target_label: str,
    image_size: tuple[int, int],
) -> tuple[np.ndarray | None, dict]:
    if source.descriptors is None or target.descriptors is None:
        return None, {
            "method": "feature_affine_failed",
            "target": target_label,
            "reason": "missing_descriptors",
            "source_keypoints": len(source.keypoints),
            "target_keypoints": len(target.keypoints),
        }
    if len(source.keypoints) < 12 or len(target.keypoints) < 12:
        return None, {
            "method": "feature_affine_failed",
            "target": target_label,
            "reason": "not_enough_keypoints",
            "source_keypoints": len(source.keypoints),
            "target_keypoints": len(target.keypoints),
        }

    matches = _match_descriptors(source.descriptors, target.descriptors, norm_type)
    if len(matches) < 10:
        return None, {
            "method": "feature_affine_failed",
            "target": target_label,
            "reason": "not_enough_matches",
            "matches": len(matches),
        }

    src = np.float32([source.keypoints[match.queryIdx].pt for match in matches]).reshape(-1, 1, 2)
    dst = np.float32([target.keypoints[match.trainIdx].pt for match in matches]).reshape(-1, 1, 2)
    matrix, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.5,
        maxIters=5000,
        confidence=0.995,
        refineIters=20,
    )
    if matrix is None or inliers is None:
        return None, {
            "method": "feature_affine_failed",
            "target": target_label,
            "reason": "ransac_failed",
            "matches": len(matches),
        }

    matrix = np.asarray(matrix, dtype=np.float32)
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = float(inlier_count / max(1, len(matches)))
    valid, reason = _is_valid_affine(matrix, image_size, inlier_count, inlier_ratio)
    if not valid:
        return None, {
            "method": "feature_affine_failed",
            "target": target_label,
            "reason": reason,
            "matches": len(matches),
            "inliers": inlier_count,
            "inlier_ratio": inlier_ratio,
            "matrix": _matrix_to_list(matrix),
        }

    return matrix, {
        "method": "feature_affine",
        "target": target_label,
        "source_frame_index": source_index,
        "matches": len(matches),
        "inliers": inlier_count,
        "inlier_ratio": inlier_ratio,
    }


def _match_descriptors(source: np.ndarray, target: np.ndarray, norm_type: int) -> list:
    matcher = cv2.BFMatcher(norm_type)
    try:
        raw_matches = matcher.knnMatch(source, target, k=2)
    except cv2.error:
        raw_matches = []

    matches = []
    for pair in raw_matches:
        if len(pair) == 1:
            matches.append(pair[0])
        elif len(pair) >= 2 and pair[0].distance < 0.76 * pair[1].distance:
            matches.append(pair[0])

    if len(matches) < 10:
        try:
            cross_matches = cv2.BFMatcher(norm_type, crossCheck=True).match(source, target)
            matches = sorted(cross_matches, key=lambda item: item.distance)
        except cv2.error:
            pass

    return sorted(matches, key=lambda item: item.distance)[:240]


def _is_valid_affine(
    matrix: np.ndarray,
    image_size: tuple[int, int],
    inlier_count: int,
    inlier_ratio: float,
) -> tuple[bool, str]:
    if not np.isfinite(matrix).all():
        return False, "non_finite_matrix"
    if inlier_count < 10:
        return False, "not_enough_inliers"
    if inlier_ratio < 0.12:
        return False, "low_inlier_ratio"
    scale = _affine_scale(matrix)
    if not 0.65 <= scale <= 1.45:
        return False, "implausible_scale"
    if _affine_determinant(matrix) <= 0:
        return False, "negative_determinant"
    if _affine_bbox_overlap_ratio(matrix, image_size) < 0.18:
        return False, "low_frame_overlap"
    return True, "ok"


def _affine_rotation_deg(matrix: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(float(matrix[1, 0]), float(matrix[0, 0]))))


def _affine_scale(matrix: np.ndarray) -> float:
    scale_x = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    scale_y = float(np.hypot(matrix[0, 1], matrix[1, 1]))
    return (scale_x + scale_y) / 2.0


def _affine_determinant(matrix: np.ndarray) -> float:
    return float(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0])


def _affine_bbox_overlap_ratio(matrix: np.ndarray, image_size: tuple[int, int]) -> float:
    width, height = image_size
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    transformed = cv2.transform(corners, matrix)[0]
    min_x, min_y = np.min(transformed, axis=0)
    max_x, max_y = np.max(transformed, axis=0)
    overlap_w = max(0.0, min(float(width), float(max_x)) - max(0.0, float(min_x)))
    overlap_h = max(0.0, min(float(height), float(max_y)) - max(0.0, float(min_y)))
    return float((overlap_w * overlap_h) / max(1, width * height))


def _compose_affine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_3 = np.vstack([first, [0, 0, 1]])
    second_3 = np.vstack([second, [0, 0, 1]])
    return np.asarray(first_3 @ second_3, dtype=np.float32)[:2]


def _matrix_to_list(matrix: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in np.asarray(matrix).tolist()]


def _center_from_affine(matrix: np.ndarray) -> tuple[float, float] | None:
    rotation = matrix[:, :2].astype(np.float64)
    translation = matrix[:, 2].astype(np.float64)
    system = np.eye(2, dtype=np.float64) - rotation
    if abs(float(np.linalg.det(system))) < 1e-6:
        return None
    center = np.linalg.solve(system, translation)
    return float(center[0]), float(center[1])


def largest_axis_aligned_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    binary = mask.astype(np.uint8)
    rows, cols = binary.shape
    heights = np.zeros(cols, dtype=np.int32)
    best_area = 0
    best = (0, 0, 0, 0)

    for row in range(rows):
        heights = (heights + 1) * binary[row]
        stack: list[int] = []
        for col in range(cols + 1):
            current = heights[col] if col < cols else 0
            while stack and current < heights[stack[-1]]:
                top = stack.pop()
                height = int(heights[top])
                left = stack[-1] + 1 if stack else 0
                width = col - left
                area = height * width
                if area > best_area:
                    best_area = area
                    best = (left, row - height + 1, width, height)
            stack.append(col)

    return best


def _resize_to_reference(images: list[np.ndarray]) -> list[np.ndarray]:
    ref_h, ref_w = images[0].shape[:2]
    resized = [images[0]]
    for image in images[1:]:
        if image.shape[:2] != (ref_h, ref_w):
            image = cv2.resize(image, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        resized.append(image)
    return resized


def _normalize_alignment_strategy(strategy: str | None) -> str:
    value = str(strategy or "common_crop").strip().lower().replace("-", "_")
    allowed = {"none", "common_crop", "union_canvas", "union_tiles_with_valid_masks"}
    return value if value in allowed else "common_crop"


def _union_canvas_bounds(
    width: int,
    height: int,
    transforms: list[np.ndarray],
) -> tuple[int, int, float, float]:
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    transformed_corners = []
    for matrix in transforms:
        transformed_corners.append(cv2.transform(corners, matrix)[0])
    all_points = np.vstack(transformed_corners)
    min_x, min_y = np.floor(np.min(all_points, axis=0)).astype(np.int32)
    max_x, max_y = np.ceil(np.max(all_points, axis=0)).astype(np.int32)
    canvas_w = int(max(1, max_x - min_x + 1))
    canvas_h = int(max(1, max_y - min_y + 1))

    max_area = max(width * height * 16, width * height + 1)
    if canvas_w * canvas_h > max_area:
        raise ValueError("Union canvas is too large for the estimated rotations")
    return canvas_w, canvas_h, float(-min_x), float(-min_y)


def _analysis_image_from_prepared(
    images: list[np.ndarray],
    valid_masks: list[np.ndarray] | None,
) -> np.ndarray:
    if not images:
        raise ValueError("No prepared images were produced")
    if valid_masks:
        return _composite_valid_pixels(images, valid_masks)
    return images[0].copy()


def _composite_valid_pixels(
    images: list[np.ndarray],
    valid_masks: list[np.ndarray],
) -> np.ndarray:
    height, width = images[0].shape[:2]
    best_scores = np.full((height, width), -1.0, dtype=np.float32)
    composite = np.zeros((height, width, 3), dtype=np.uint8)
    valid_any = np.zeros((height, width), dtype=bool)
    fallback_pixels = []

    for image, mask in zip(images, valid_masks):
        valid = mask > 0
        if np.count_nonzero(valid) > 0:
            fallback_pixels.append(image[valid])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            focus = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
            focus = cv2.GaussianBlur(focus, (0, 0), 2.0)
            confidence = _valid_edge_confidence(mask, (height, width))
            score = focus * (0.05 + 0.95 * confidence)
            candidate = valid & (confidence > 0.02)
            replace_pixels = candidate & (score > best_scores)
            composite[replace_pixels] = image[replace_pixels]
            best_scores[replace_pixels] = score[replace_pixels]
            valid_any |= candidate

    if fallback_pixels:
        fallback = np.median(np.concatenate(fallback_pixels, axis=0), axis=0).astype(np.float32)
    else:
        fallback = np.array([0, 0, 0], dtype=np.float32)

    composite[~valid_any] = np.clip(fallback, 0, 255).astype(np.uint8)
    return composite


def _valid_edge_confidence(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    valid = np.where(mask > 0, 1, 0).astype(np.uint8)
    if valid.shape != shape:
        valid = cv2.resize(valid, (width, height), interpolation=cv2.INTER_NEAREST)
    feather_width = float(np.clip(round(min(height, width) * 0.025), 24, 64))
    padded = cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    confidence = np.clip(distance / feather_width, 0.0, 1.0).astype(np.float32)
    return confidence * confidence * (3.0 - 2.0 * confidence)


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image
