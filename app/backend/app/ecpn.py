from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select

from .config import (
    ECPN_DEVICE, ECPN_DIR, ECPN_MODELS_DIR, ECPN_ONNX_MULTI,
    ECPN_ONNX_SINGLE, ECPN_RUNTIME,
)
from .database import ModelVersion, SessionLocal
from .image_io import imread_unicode


class ECPNInferenceError(RuntimeError):
    """Raised when the ECPN neural-network inference fails."""


@dataclass(slots=True)
class ECPNSegmentationResult:
    """Binary output plus the continuous ECPN response and group agreement."""

    binary: np.ndarray
    probability: np.ndarray
    source: str
    threshold: float
    agreement: np.ndarray | None = None
    support_count: np.ndarray | None = None
    group_count: int = 1

    @property
    def mask(self) -> np.ndarray:
        """Alias for callers that name the binary output a mask."""
        return self.binary


@dataclass(slots=True)
class _ProbabilityPrediction:
    probability: np.ndarray
    source: str
    agreement: np.ndarray | None = None
    support_count: np.ndarray | None = None
    group_count: int = 1


class ECPNSegmenter:
    tile_size = 512
    overlap = 128
    stride = tile_size - overlap

    def __init__(self, device: str | None = None) -> None:
        self.device_name = device or ECPN_DEVICE
        self._single_model = None
        self._multi_model = None
        self._single_onnx = None
        self._multi_onnx = None
        self._single_model_key = None
        self._multi_model_key = None
        self._single_model_label = ""
        self._multi_model_label = ""
        self._tile_weight_cache = None
        self._last_error: str | None = None

    @property
    def available(self) -> bool:
        try:
            self._load_runtime_model(multi_inputs=False)
            self._last_error = None
            return True
        except Exception as exc:
            self._last_error = _exception_summary(exc)
            return False

    def segment(self, image_path: Path, threshold: float = 0.5) -> tuple[np.ndarray, str]:
        try:
            bgr = imread_unicode(image_path, cv2.IMREAD_COLOR)
            mask = self.segment_image(bgr, threshold=threshold)
            self._last_error = None
            return mask, self._source_with_model("ecpn_single_input", multi_inputs=False)
        except Exception as exc:
            self._last_error = _exception_summary(exc)
            raise ECPNInferenceError(self._last_error) from exc

    def segment_images(
        self,
        images_bgr: list[np.ndarray],
        threshold: float = 0.5,
        strategy: str = "auto",
        valid_masks: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, str]:
        result = self.segment_images_detailed(
            images_bgr,
            threshold=threshold,
            strategy=strategy,
            valid_masks=valid_masks,
        )
        return result.binary, result.source

    def segment_images_detailed(
        self,
        images_bgr: list[np.ndarray],
        threshold: float = 0.5,
        strategy: str = "auto",
        valid_masks: list[np.ndarray] | None = None,
    ) -> ECPNSegmentationResult:
        """Return binary, float32 response and seven-frame-group agreement."""
        if not images_bgr:
            raise ValueError("No images were provided for segmentation")
        try:
            threshold = float(threshold)
            if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError("ECPN threshold must be between 0 and 1")

            strategy = _normalize_segmentation_strategy(strategy)
            if strategy == "auto":
                strategy = _auto_segmentation_strategy(len(images_bgr))

            masks = _normalize_valid_masks(valid_masks, images_bgr[0].shape[:2]) if valid_masks else None
            stream_groups = strategy == "ensemble_of_7" and len(images_bgr) > 7
            prepared_images = images_bgr if stream_groups else (
                _fill_invalid_pixels(images_bgr, masks) if masks else images_bgr
            )
            union_valid = _union_valid_mask(masks) if masks else None

            multi_input_strategy = strategy in {"padded_to_7", "best_7", "ensemble_of_7"} or (
                strategy not in {"single", "max_merge"} and len(images_bgr) == 7
            )
            edge_guard = None
            uses_support_aware_edges = bool(masks and len(masks) > 1 and multi_input_strategy)
            if uses_support_aware_edges and not stream_groups:
                suppression_masks = _selected_valid_masks_for_strategy(
                    images_bgr,
                    masks,
                    strategy,
                )
                edge_guard = _multi_frame_supported_edge_confidence(
                    suppression_masks, images_bgr[0].shape[:2]
                )

            prediction = self._predict_probability_details_by_strategy(
                prepared_images,
                strategy,
                masks,
                threshold=threshold,
                probability_multiplier=edge_guard,
                stream_groups=stream_groups,
            )
            probability = np.clip(
                np.asarray(prediction.probability, dtype=np.float32), 0.0, 1.0
            )
            source = prediction.source
            if uses_support_aware_edges:
                source = f"{source}:frame-contours-support-aware"

            agreement = prediction.agreement
            support_count = prediction.support_count
            if union_valid is not None and union_valid.shape == probability.shape:
                outside = union_valid == 0
                probability[outside] = 0.0
                if agreement is not None:
                    agreement[outside] = 0.0
                if support_count is not None:
                    support_count[outside] = 0
                source = f"{source}:valid-mask"

            binary = ((probability >= threshold).astype(np.uint8) * 255)
            self._last_error = None
            return ECPNSegmentationResult(
                binary=binary,
                probability=probability.astype(np.float32, copy=False),
                source=source,
                threshold=threshold,
                agreement=agreement,
                support_count=support_count,
                group_count=prediction.group_count,
            )
        except Exception as exc:
            self._last_error = _exception_summary(exc)
            raise ECPNInferenceError(self._last_error) from exc

    def segment_image(self, image_bgr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probability = self.predict_probability_image(image_bgr)
        return ((probability >= threshold).astype(np.uint8) * 255)

    def predict_probability_multi_image(
        self,
        images_bgr: list[np.ndarray],
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if len(images_bgr) != 7:
            raise ValueError("The ECPN multi-input model requires exactly 7 images")

        normalized_images = [_normalize_bgr(image) for image in images_bgr]
        height, width = normalized_images[0].shape[:2]
        if any(image.shape[:2] != (height, width) for image in normalized_images):
            raise ValueError("All multi-input images must have the same size")
        normalized_valid = None
        if valid_mask is not None:
            normalized_valid = _normalize_valid_masks([valid_mask], (height, width))[0]
        if (height, width) == (self.tile_size, self.tile_size):
            if normalized_valid is not None and not np.any(normalized_valid):
                return np.zeros((height, width), dtype=np.float32)
            return self._predict_multi_tile(normalized_images)

        pad_top, pad_bottom, pad_left, pad_right = self._padding_for_tiling(height, width)
        border_mode = self._border_mode(height, width)
        padded_images = [
            cv2.copyMakeBorder(
                image,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                border_mode,
            )
            for image in normalized_images
        ]

        padded_valid = None
        if normalized_valid is not None:
            padded_valid = cv2.copyMakeBorder(
                normalized_valid,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=0,
            )

        padded_h, padded_w = padded_images[0].shape[:2]
        y_positions = self._tile_positions(padded_h)
        x_positions = self._tile_positions(padded_w)
        probability_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
        weights = np.zeros((padded_h, padded_w), dtype=np.float32)

        for y in y_positions:
            for x in x_positions:
                if padded_valid is not None and not np.any(
                    padded_valid[y : y + self.tile_size, x : x + self.tile_size]
                ):
                    continue
                tiles = [image[y : y + self.tile_size, x : x + self.tile_size] for image in padded_images]
                tile_probability = self._predict_multi_tile(tiles)
                tile_weight = self._tile_weight()
                probability_sum[y : y + self.tile_size, x : x + self.tile_size] += tile_probability * tile_weight
                weights[y : y + self.tile_size, x : x + self.tile_size] += tile_weight

        probability = probability_sum / np.maximum(weights, 1e-6)
        cropped = probability[pad_top : pad_top + height, pad_left : pad_left + width]
        return np.clip(cropped, 0.0, 1.0)

    def predict_probability_adaptive_multi_image(
        self,
        images_bgr: list[np.ndarray],
        valid_masks: list[np.ndarray],
    ) -> np.ndarray:
        """Run each tile with the seven safest frames without copying the full mosaic."""
        if len(images_bgr) < 7 or len(valid_masks) != len(images_bgr):
            raise ValueError("Adaptive multi-input ECPN requires at least 7 images and matching masks")
        normalized_images = [_normalize_bgr(image) for image in images_bgr]
        height, width = normalized_images[0].shape[:2]
        if any(image.shape[:2] != (height, width) for image in normalized_images):
            raise ValueError("All adaptive multi-input images must have the same size")
        masks = _normalize_valid_masks(valid_masks, (height, width))

        pad_top, pad_bottom, pad_left, pad_right = self._padding_for_tiling(height, width)
        padded_h = height + pad_top + pad_bottom
        padded_w = width + pad_left + pad_right
        probability_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
        weights = np.zeros((padded_h, padded_w), dtype=np.float32)
        tile_weight = self._tile_weight()
        support = tile_weight >= 0.45

        for y in self._tile_positions(padded_h):
            for x in self._tile_positions(padded_w):
                mask_tiles = [
                    _extract_padded_tile(mask, y, x, self.tile_size, pad_top, pad_left, cv2.BORDER_CONSTANT)
                    for mask in masks
                ]
                safety = [
                    (float(np.min(tile[support])) / 255.0, float(np.mean(tile[support])) / 255.0)
                    for tile in mask_tiles
                ]
                ranked = sorted(range(len(images_bgr)), key=lambda index: safety[index], reverse=True)
                safe = [index for index in ranked if safety[index][0] >= 0.99]
                selected = (safe or ranked[:1])[:7]
                selected = [selected[index % len(selected)] for index in range(7)]

                selected_confidences = [
                    _tile_edge_confidence(mask_tiles[index], feather_width=48.0)
                    for index in selected
                ]
                selected_confidence = np.minimum.reduce(selected_confidences)
                if float(np.max(selected_confidence * tile_weight)) <= 1e-6:
                    continue
                tiles = [
                    _extract_padded_tile(
                        normalized_images[index], y, x, self.tile_size, pad_top, pad_left,
                        self._border_mode(height, width),
                    )
                    for index in selected
                ]
                tile_probability = self._predict_multi_tile(tiles) * selected_confidence
                probability_sum[y : y + self.tile_size, x : x + self.tile_size] += tile_probability * tile_weight
                weights[y : y + self.tile_size, x : x + self.tile_size] += tile_weight * selected_confidence

        probability = probability_sum / np.maximum(weights, 1e-6)
        cropped = probability[pad_top : pad_top + height, pad_left : pad_left + width]
        return np.clip(cropped, 0.0, 1.0)

    def predict_probability_image(
        self,
        image_bgr: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        image_bgr = _normalize_bgr(image_bgr)

        height, width = image_bgr.shape[:2]
        normalized_valid = None
        if valid_mask is not None:
            normalized_valid = _normalize_valid_masks([valid_mask], (height, width))[0]
        if (height, width) == (self.tile_size, self.tile_size):
            if normalized_valid is not None and not np.any(normalized_valid):
                return np.zeros((height, width), dtype=np.float32)
            return self._predict_single_tile(image_bgr)

        pad_top, pad_bottom, pad_left, pad_right = self._padding_for_tiling(height, width)
        padded = cv2.copyMakeBorder(
            image_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            self._border_mode(height, width),
        )

        padded_valid = None
        if normalized_valid is not None:
            padded_valid = cv2.copyMakeBorder(
                normalized_valid,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=0,
            )

        padded_h, padded_w = padded.shape[:2]
        y_positions = self._tile_positions(padded_h)
        x_positions = self._tile_positions(padded_w)
        probability_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
        weights = np.zeros((padded_h, padded_w), dtype=np.float32)

        for y in y_positions:
            for x in x_positions:
                if padded_valid is not None and not np.any(
                    padded_valid[y : y + self.tile_size, x : x + self.tile_size]
                ):
                    continue
                tile = padded[y : y + self.tile_size, x : x + self.tile_size]
                tile_probability = self._predict_single_tile(tile)
                tile_weight = self._tile_weight()
                probability_sum[y : y + self.tile_size, x : x + self.tile_size] += tile_probability * tile_weight
                weights[y : y + self.tile_size, x : x + self.tile_size] += tile_weight

        probability = probability_sum / np.maximum(weights, 1e-6)
        cropped = probability[pad_top : pad_top + height, pad_left : pad_left + width]
        return np.clip(cropped, 0.0, 1.0)

    def _predict_probability_details_by_strategy(
        self,
        images_bgr: list[np.ndarray],
        strategy: str,
        valid_masks: list[np.ndarray] | None,
        *,
        threshold: float,
        probability_multiplier: np.ndarray | None,
        stream_groups: bool,
    ) -> _ProbabilityPrediction:
        if not stream_groups:
            probability, source = self._predict_probability_by_strategy(
                images_bgr, strategy, valid_masks
            )
            probability = np.asarray(probability, dtype=np.float32)
            if probability_multiplier is not None:
                if probability_multiplier.shape != probability.shape:
                    raise ValueError("Probability multiplier has an unexpected shape")
                probability = probability * probability_multiplier
            return _ProbabilityPrediction(
                probability=np.clip(probability, 0.0, 1.0).astype(np.float32, copy=False),
                source=source,
            )

        tile_suffix = "512x512" if _all_tile_sized(images_bgr, self.tile_size) else "tiled_512x512"
        groups = _multi_input_index_groups(len(images_bgr))
        maximum: np.ndarray | None = None
        support_count: np.ndarray | None = None
        group_count = 0

        for group in groups:
            group_images = [images_bgr[index] for index in group]
            group_masks = [valid_masks[index] for index in group] if valid_masks else None
            if group_masks:
                group_images = _fill_invalid_pixels(group_images, group_masks)
            group_valid = _union_valid_mask(group_masks)
            probability = self.predict_probability_multi_image(
                group_images,
                valid_mask=group_valid,
            )
            probability = np.asarray(probability, dtype=np.float32)
            if group_masks:
                probability = probability * _multi_frame_supported_edge_confidence(
                    group_masks, probability.shape
                )
            if probability_multiplier is not None:
                if probability_multiplier.shape != probability.shape:
                    raise ValueError("Probability multiplier has an unexpected shape")
                probability = probability * probability_multiplier
            probability = np.clip(probability, 0.0, 1.0).astype(np.float32, copy=False)

            if maximum is None:
                maximum = probability.copy()
                support_count = np.zeros(probability.shape, dtype=np.uint16)
            else:
                np.maximum(maximum, probability, out=maximum)
            support_count += (probability >= threshold).astype(np.uint16)
            group_count += 1

        if maximum is None or support_count is None or group_count == 0:
            raise ValueError("No seven-frame ECPN groups were generated")
        agreement = support_count.astype(np.float32) / float(group_count)
        source = (
            f"ecpn_multi_inputs_batches_of_7_{tile_suffix}:"
            f"{group_count} batch(es):{len(images_bgr)} image(s)"
        )
        return _ProbabilityPrediction(
            probability=maximum,
            source=self._source_with_model(source, multi_inputs=True),
            agreement=agreement.astype(np.float32, copy=False),
            support_count=support_count,
            group_count=group_count,
        )

    def _predict_probability_by_strategy(
        self,
        images_bgr: list[np.ndarray],
        strategy: str,
        valid_masks: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, str]:
        tile_suffix = "512x512" if _all_tile_sized(images_bgr, self.tile_size) else "tiled_512x512"

        if strategy == "single":
            probability = self.predict_probability_image(
                images_bgr[0],
                valid_masks[0] if valid_masks else None,
            )
            return probability, self._source_with_model(f"ecpn_single_input_{tile_suffix}", multi_inputs=False)

        if strategy == "max_merge":
            probabilities = [
                self.predict_probability_image(
                    image,
                    valid_masks[index] if valid_masks and index < len(valid_masks) else None,
                )
                for index, image in enumerate(images_bgr)
            ]
            source = f"ecpn_single_input_max_merge_{tile_suffix}:{len(images_bgr)} image(s)"
            probability = _merge_probabilities_edge_aware(probabilities, valid_masks)
            if valid_masks and len(probabilities) > 1:
                source = f"{source}:edge-aware"
            return probability, self._source_with_model(source, multi_inputs=False)

        if strategy == "padded_to_7":
            base_indices = list(range(len(images_bgr))) if len(images_bgr) <= 7 else _best_frame_indices(images_bgr, valid_masks, count=7)
            indices = _pad_indices_to_7(base_indices, _frame_scores(images_bgr, valid_masks))
            selected = [images_bgr[index] for index in indices]
            probability = self.predict_probability_multi_image(selected)
            source = f"ecpn_multi_inputs_padded_to_7_{tile_suffix}:{len(images_bgr)} image(s)"
            return probability, self._source_with_model(source, multi_inputs=True)

        if strategy == "best_7":
            indices = _best_frame_indices(images_bgr, valid_masks, count=min(7, len(images_bgr)))
            indices = _pad_indices_to_7(indices, _frame_scores(images_bgr, valid_masks))
            selected = [images_bgr[index] for index in indices]
            probability = self.predict_probability_multi_image(selected)
            source = f"ecpn_multi_inputs_best_7_{tile_suffix}:{len(images_bgr)} image(s)"
            return probability, self._source_with_model(source, multi_inputs=True)

        if strategy == "ensemble_of_7":
            if valid_masks and len(images_bgr) > 7:
                probability = self.predict_probability_adaptive_multi_image(images_bgr, valid_masks)
                source = f"ecpn_multi_inputs_adaptive_safe_tiles_{tile_suffix}:{len(images_bgr)} image(s)"
                return probability, self._source_with_model(source, multi_inputs=True)
            groups = _multi_input_index_groups(len(images_bgr))
            probabilities = []
            for group in groups:
                group_masks = [valid_masks[index] for index in group] if valid_masks else None
                group_valid = _union_valid_mask(group_masks)
                probability = self.predict_probability_multi_image(
                    [images_bgr[index] for index in group],
                    valid_mask=group_valid,
                )
                probabilities.append(probability)
            source = f"ecpn_multi_inputs_batches_of_7_{tile_suffix}:{len(groups)} batch(es):{len(images_bgr)} image(s)"
            return np.maximum.reduce(probabilities).astype(np.float32), self._source_with_model(source, multi_inputs=True)

        if len(images_bgr) == 7:
            probability = self.predict_probability_multi_image(images_bgr)
            return probability, self._source_with_model(f"ecpn_multi_inputs_7_{tile_suffix}", multi_inputs=True)

        probabilities = [
            self.predict_probability_image(
                image,
                valid_masks[index] if valid_masks and index < len(valid_masks) else None,
            )
            for index, image in enumerate(images_bgr)
        ]
        source = f"ecpn_single_input_max_merge_{tile_suffix}:{len(images_bgr)} image(s)"
        probability = _merge_probabilities_edge_aware(probabilities, valid_masks)
        if valid_masks and len(probabilities) > 1:
            source = f"{source}:edge-aware"
        return probability, self._source_with_model(source, multi_inputs=False)

    def _source_with_model(self, source: str, multi_inputs: bool) -> str:
        label = self._multi_model_label if multi_inputs else self._single_model_label
        return f"{source}:model={label}" if label else source

    def _tile_positions(self, length: int) -> list[int]:
        if length <= self.tile_size:
            return [0]
        positions = list(range(0, length - self.tile_size + 1, self.stride))
        last = length - self.tile_size
        if positions[-1] != last:
            positions.append(last)
        return positions

    def _padding_for_tiling(self, height: int, width: int) -> tuple[int, int, int, int]:
        context = self.overlap
        base_h = height + context * 2
        base_w = width + context * 2
        padded_h = max(base_h, self.tile_size)
        padded_w = max(base_w, self.tile_size)
        return (
            context,
            context + padded_h - base_h,
            context,
            context + padded_w - base_w,
        )

    def _border_mode(self, height: int, width: int) -> int:
        if height > 1 and width > 1:
            return cv2.BORDER_REFLECT_101
        return cv2.BORDER_REPLICATE

    def _tile_weight(self) -> np.ndarray:
        if self._tile_weight_cache is not None:
            return self._tile_weight_cache
        axis = np.arange(self.tile_size, dtype=np.float32)
        ramp = np.minimum(axis + 1.0, axis[::-1] + 1.0)
        ramp /= np.max(ramp)
        weight = np.outer(ramp, ramp).astype(np.float32)
        self._tile_weight_cache = 0.2 + 0.8 * weight
        return self._tile_weight_cache

    def _runtime_kind(self, multi_inputs: bool = False) -> str:
        if ECPN_RUNTIME != "auto":
            return ECPN_RUNTIME
        onnx_path = ECPN_ONNX_MULTI if multi_inputs else ECPN_ONNX_SINGLE
        has_onnx_model = onnx_path.exists() or (multi_inputs and ECPN_ONNX_SINGLE.exists())
        if has_onnx_model:
            import importlib.util
            if importlib.util.find_spec("onnxruntime") is not None:
                return "onnx"
        return "torch"

    def _load_runtime_model(self, multi_inputs: bool):
        if self._runtime_kind(multi_inputs) == "onnx":
            return self._load_onnx_model(multi_inputs)
        return self._load_model(multi_inputs)

    def _load_onnx_model(self, multi_inputs: bool):
        model_path = ECPN_ONNX_MULTI if multi_inputs else ECPN_ONNX_SINGLE
        if not model_path.exists():
            raise FileNotFoundError(f"ECPN ONNX model was not found: {model_path}")
        cached = self._multi_onnx if multi_inputs else self._single_onnx
        model_key = str(model_path.resolve())
        cached_key = self._multi_model_key if multi_inputs else self._single_model_key
        if cached is not None and cached_key == model_key:
            return cached

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        loaded = (session, session.get_inputs()[0].name)
        label = f"builtin:{'multi_7' if multi_inputs else 'single'}:{model_path.name}:onnx"
        if multi_inputs:
            self._multi_onnx = loaded
            self._multi_model_key = model_key
            self._multi_model_label = label
        else:
            self._single_onnx = loaded
            self._single_model_key = model_key
            self._single_model_label = label
        return loaded

    def _load_model(self, multi_inputs: bool):
        weights, model_label = self._resolve_weights(multi_inputs)
        model_key = str(weights.resolve())
        cached_model = self._multi_model if multi_inputs else self._single_model
        cached_key = self._multi_model_key if multi_inputs else self._single_model_key
        if cached_model is not None and cached_key == model_key:
            return cached_model

        model_code = _resolve_model_code()

        ecpn_root = model_code.parents[1]
        sys.path.insert(0, str(ecpn_root))
        import torch
        _patch_torchvision_register_fake(torch)
        import timm
        from model.model_CSv2 import MLEEP

        original_create_model = timm.create_model

        def create_model_without_download(*args, **kwargs):
            kwargs["pretrained"] = False
            return original_create_model(*args, **kwargs)

        timm.create_model = create_model_without_download
        device = torch.device(self.device_name)
        try:
            model = MLEEP(
                cuda_num=0,
                multi_inputs=multi_inputs,
                upsample_type="Transpose-conv",
                decoder_type="Bidecoder",
            )
        finally:
            timm.create_model = original_create_model

        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.to(device).eval()
        loaded = (model, torch, device)
        if multi_inputs:
            self._multi_model = loaded
            self._multi_model_key = model_key
            self._multi_model_label = model_label
        else:
            self._single_model = loaded
            self._single_model_key = model_key
            self._single_model_label = model_label
        return loaded

    def _resolve_weights(self, multi_inputs: bool) -> tuple[Path, str]:
        input_type = "multi_7" if multi_inputs else "single"
        default_name = "MLEEP(multi-inputs).pth" if multi_inputs else "MLEEP(max-input).pth"
        active_model: ModelVersion | None = None

        try:
            with SessionLocal() as session:
                active_model = session.scalar(
                    select(ModelVersion)
                    .where(ModelVersion.input_type == input_type, ModelVersion.status == "active")
                    .order_by(ModelVersion.updated_at.desc(), ModelVersion.created_at.desc())
                )
        except Exception:
            active_model = None

        requested = Path(active_model.weights_path) if active_model and active_model.weights_path else ECPN_MODELS_DIR / default_name
        include_default = _is_builtin_model(active_model, default_name)
        candidates = _weight_candidates(requested, default_name, include_default=include_default)
        for candidate in candidates:
            if candidate.exists():
                label = active_model.name if active_model else f"builtin:{input_type}"
                return candidate, f"{label}:{candidate.name}"

        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"ECPN weights were not found for {input_type}. Searched: {searched}")

    def model_diagnostics(self) -> dict:
        runtime_kind = self._runtime_kind(False)
        if runtime_kind == "onnx":
            single = _onnx_model_diagnostic("single", ECPN_ONNX_SINGLE)
            multi = _onnx_model_diagnostic("multi_7", ECPN_ONNX_MULTI)
            runtime = _onnx_runtime_diagnostic()
            model_code = {"path": None, "exists": True, "required": False}
        else:
            single = _weights_diagnostic("single", "MLEEP(max-input).pth")
            multi = _weights_diagnostic("multi_7", "MLEEP(multi-inputs).pth")
            runtime = _runtime_diagnostic()
            try:
                model_code = {"path": str(_resolve_model_code()), "exists": True}
            except Exception as exc:
                model_code = {"path": None, "exists": False, "error": _exception_summary(exc)}
        return {
            "single": single,
            "multi_7": multi,
            "model_code": model_code,
            "runtime": runtime,
            "model_ready": bool(single.get("exists") and multi.get("exists") and model_code.get("exists") and runtime.get("exists")),
            "device": self.device_name,
            "runtime_kind": runtime_kind,
            "last_error": self._last_error,
        }

    def _predict_single_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        if tile_bgr.shape[:2] != (self.tile_size, self.tile_size):
            tile_bgr = cv2.resize(tile_bgr, (self.tile_size, self.tile_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        array = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        if self._runtime_kind(False) == "onnx":
            session, input_name = self._load_onnx_model(multi_inputs=False)
            prob = np.asarray(session.run(None, {input_name: array})[0]).squeeze()
        else:
            model, torch, device = self._load_model(multi_inputs=False)
            tensor = torch.from_numpy(array).float().to(device)
            with torch.no_grad():
                output = model(tensor)[-1]
                prob = torch.sigmoid(output).squeeze().detach().cpu().numpy()

        if prob.shape != (self.tile_size, self.tile_size):
            prob = cv2.resize(prob, (self.tile_size, self.tile_size), interpolation=cv2.INTER_LINEAR)
        return np.clip(prob.astype(np.float32), 0.0, 1.0)

    def _predict_multi_tile(self, tiles_bgr: list[np.ndarray]) -> np.ndarray:
        if self._runtime_kind(True) == "onnx" and not ECPN_ONNX_MULTI.exists():
            probabilities = [self._predict_single_tile(tile) for tile in tiles_bgr]
            self._multi_model_label = "onnx:single-model-max-merge"
            return np.maximum.reduce(probabilities).astype(np.float32)

        channels = []
        for tile_bgr in tiles_bgr:
            if tile_bgr.shape[:2] != (self.tile_size, self.tile_size):
                tile_bgr = cv2.resize(tile_bgr, (self.tile_size, self.tile_size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            channels.append(np.transpose(rgb, (2, 0, 1)))

        stacked = np.concatenate(channels, axis=0)
        array = stacked[None, ...].astype(np.float32)
        if self._runtime_kind(True) == "onnx":
            session, input_name = self._load_onnx_model(multi_inputs=True)
            prob = np.asarray(session.run(None, {input_name: array})[0]).squeeze()
        else:
            model, torch, device = self._load_model(multi_inputs=True)
            tensor = torch.from_numpy(array).float().to(device)
            with torch.no_grad():
                output = model(tensor)[-1]
                prob = torch.sigmoid(output).squeeze().detach().cpu().numpy()

        if prob.shape != (self.tile_size, self.tile_size):
            prob = cv2.resize(prob, (self.tile_size, self.tile_size), interpolation=cv2.INTER_LINEAR)
        return np.clip(prob.astype(np.float32), 0.0, 1.0)


@lru_cache(maxsize=1)
def get_segmenter() -> ECPNSegmenter:
    return ECPNSegmenter()



def _extract_padded_tile(
    image: np.ndarray,
    y: int,
    x: int,
    tile_size: int,
    pad_top: int,
    pad_left: int,
    border_mode: int,
) -> np.ndarray:
    source_y0 = y - pad_top
    source_x0 = x - pad_left
    source_y1 = source_y0 + tile_size
    source_x1 = source_x0 + tile_size
    y0, x0 = max(0, source_y0), max(0, source_x0)
    y1, x1 = min(image.shape[0], source_y1), min(image.shape[1], source_x1)
    crop = image[y0:y1, x0:x1]
    top, left = y0 - source_y0, x0 - source_x0
    bottom, right = source_y1 - y1, source_x1 - x1
    if top or bottom or left or right:
        value = 0 if image.ndim == 2 else (0, 0, 0)
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, border_mode, value=value)
    return crop


def _tile_edge_confidence(mask_tile: np.ndarray, feather_width: float) -> np.ndarray:
    binary = np.where(mask_tile > 0, 255, 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return np.clip(distance / max(1.0, feather_width), 0.0, 1.0).astype(np.float32)


def _normalize_bgr(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    if image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    return image_bgr


def _resolve_model_code() -> Path:
    candidates = [
        ECPN_DIR / "model" / "model_CSv2.py",
        ECPN_MODELS_DIR / "model" / "model_CSv2.py",
        Path(__file__).resolve().parents[1] / "models" / "ecpn" / "model" / "model_CSv2.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"ECPN model code was not found. Searched: {searched}")


def _patch_torchvision_register_fake(torch_module) -> None:
    try:
        library = torch_module.library
        original_register_fake = library.register_fake
        if getattr(library, "_ecpn_register_fake_patch", False):
            return
    except Exception:
        return

    def safe_register_fake(op, func=None, /, **kwargs):
        def apply(fn):
            try:
                return original_register_fake(op, fn, **kwargs)
            except RuntimeError as exc:
                message = str(exc)
                if str(op) == "torchvision::nms" and "does not exist" in message:
                    return fn
                raise

        if func is None:
            return apply
        return apply(func)

    library.register_fake = safe_register_fake
    library._ecpn_register_fake_patch = True


@lru_cache(maxsize=1)
def _runtime_diagnostic() -> dict:
    try:
        import importlib.metadata as metadata
        import torch

        _patch_torchvision_register_fake(torch)
        import timm

        try:
            import torchvision
            torchvision_version = getattr(torchvision, "__version__", metadata.version("torchvision"))
        except Exception as exc:
            return {
                "exists": False,
                "torch": getattr(torch, "__version__", "unknown"),
                "timm": getattr(timm, "__version__", metadata.version("timm")),
                "torchvision": None,
                "error": _exception_summary(exc),
            }

        return {
            "exists": True,
            "torch": getattr(torch, "__version__", metadata.version("torch")),
            "torchvision": torchvision_version,
            "timm": getattr(timm, "__version__", metadata.version("timm")),
        }
    except Exception as exc:
        return {
            "exists": False,
            "error": _exception_summary(exc),
        }


def _onnx_model_diagnostic(input_type: str, path: Path) -> dict:
    return {
        "input_type": input_type,
        "active_model": None,
        "resolved_path": str(path) if path.exists() else None,
        "exists": path.exists(),
        "required": input_type == "single",
    }


def _onnx_runtime_diagnostic() -> dict:
    try:
        import onnxruntime as ort
        return {
            "exists": True,
            "runtime": "onnxruntime",
            "version": getattr(ort, "__version__", "unknown"),
            "providers": ort.get_available_providers(),
        }
    except Exception as exc:
        return {"exists": False, "runtime": "onnxruntime", "error": _exception_summary(exc)}


def _exception_summary(exc: Exception) -> str:
    message = " ".join(str(exc).split())
    if not message:
        return exc.__class__.__name__
    summary = f"{exc.__class__.__name__}: {message}"
    return summary[:500]


def _weight_candidates(requested: Path, default_name: str, include_default: bool = True) -> list[Path]:
    names = []
    if requested.name:
        names.append(requested.name)
    if include_default and default_name not in names:
        names.append(default_name)

    candidates = [requested]
    for name in names:
        candidates.extend(
            [
                ECPN_MODELS_DIR / name,
                ECPN_DIR / name,
                Path(__file__).resolve().parents[1] / "models" / "ecpn" / name,
            ]
        )

    unique: list[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _weights_diagnostic(input_type: str, default_name: str) -> dict:
    active_model: ModelVersion | None = None
    try:
        with SessionLocal() as session:
            active_model = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.input_type == input_type, ModelVersion.status == "active")
                .order_by(ModelVersion.updated_at.desc(), ModelVersion.created_at.desc())
            )
    except Exception as exc:
        return {
            "input_type": input_type,
            "active_model": None,
            "resolved_path": None,
            "exists": False,
            "error": str(exc),
        }

    requested = Path(active_model.weights_path) if active_model and active_model.weights_path else ECPN_MODELS_DIR / default_name
    include_default = _is_builtin_model(active_model, default_name)
    candidates = _weight_candidates(requested, default_name, include_default=include_default)
    resolved = next((candidate for candidate in candidates if candidate.exists()), None)
    return {
        "input_type": input_type,
        "active_model": active_model.name if active_model else None,
        "requested_path": str(requested),
        "resolved_path": str(resolved) if resolved else None,
        "exists": resolved is not None,
        "candidates": [str(candidate) for candidate in candidates],
    }


def _is_builtin_model(active_model: ModelVersion | None, default_name: str) -> bool:
    if active_model is None:
        return True
    params = active_model.params or {}
    if params.get("source") == "builtin":
        return True
    return bool(active_model.weights_path and Path(active_model.weights_path).name == default_name)


def _normalize_segmentation_strategy(strategy: str | None) -> str:
    value = str(strategy or "auto").strip().lower().replace("-", "_")
    aliases = {
        "padded_to_7": "padded_to_7",
        "padded_7": "padded_to_7",
        "pad_to_7": "padded_to_7",
        "best7": "best_7",
        "ensemble7": "ensemble_of_7",
        "ensemble": "ensemble_of_7",
        "max": "max_merge",
    }
    value = aliases.get(value, value)
    allowed = {"auto", "single", "max_merge", "padded_to_7", "best_7", "ensemble_of_7"}
    return value if value in allowed else "auto"


def _auto_segmentation_strategy(image_count: int) -> str:
    if image_count == 1:
        return "single"
    if image_count < 7:
        return "max_merge"
    return "ensemble_of_7"


def _normalize_valid_masks(valid_masks: list[np.ndarray] | None, shape: tuple[int, int]) -> list[np.ndarray]:
    normalized = []
    if not valid_masks:
        return normalized
    height, width = shape
    for mask in valid_masks:
        if mask is None:
            normalized.append(np.full((height, width), 255, dtype=np.uint8))
            continue
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        normalized.append(np.where(mask > 0, 255, 0).astype(np.uint8))
    return normalized


def _fill_invalid_pixels(
    images_bgr: list[np.ndarray],
    valid_masks: list[np.ndarray] | None,
) -> list[np.ndarray]:
    if not valid_masks:
        return images_bgr

    height, width = images_bgr[0].shape[:2]
    feather_width = float(np.clip(round(min(height, width) * 0.025), 24, 64))
    confidences = [
        _edge_confidence(mask, (height, width), feather_width=feather_width)
        for mask in valid_masks
    ]

    weighted_sum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width, 1), dtype=np.float32)
    plain_sum = np.zeros((height, width, 3), dtype=np.float32)
    plain_count = np.zeros((height, width, 1), dtype=np.float32)
    fallback_colors = []
    for image, mask, confidence in zip(images_bgr, valid_masks, confidences):
        valid = mask > 0
        if np.count_nonzero(valid) == 0:
            continue
        image_float = image.astype(np.float32)
        weight = confidence[..., None]
        weighted_sum += image_float * weight
        weight_sum += weight
        plain_sum[valid] += image_float[valid]
        plain_count[valid] += 1.0
        fallback_colors.append(np.median(image[valid], axis=0))

    if fallback_colors:
        fallback = np.median(np.stack(fallback_colors, axis=0), axis=0).astype(np.float32)
    else:
        fallback = np.array([0, 0, 0], dtype=np.float32)

    composite = np.empty((height, width, 3), dtype=np.float32)
    trusted = weight_sum[..., 0] > 1e-6
    covered = plain_count[..., 0] > 0
    composite[trusted] = weighted_sum[trusted] / weight_sum[trusted]
    composite[covered & ~trusted] = plain_sum[covered & ~trusted] / plain_count[covered & ~trusted]
    composite[~covered] = fallback
    del weighted_sum, weight_sum, plain_sum, plain_count, trusted, covered

    # Hide the hard transition between a warped frame and synthetic filling
    # before ECPN sees it. Interior source pixels remain unchanged.
    filled = []
    for image, confidence in zip(images_bgr, confidences):
        alpha = confidence[..., None]
        blended = image.astype(np.float32) * alpha + composite * (1.0 - alpha)
        filled.append(np.clip(blended, 0, 255).astype(np.uint8))
    return filled

def _union_valid_mask(valid_masks: list[np.ndarray] | None) -> np.ndarray | None:
    if not valid_masks:
        return None
    return (np.logical_or.reduce([mask > 0 for mask in valid_masks]).astype(np.uint8) * 255)


def _merge_probabilities_edge_aware(
    probabilities: list[np.ndarray],
    valid_masks: list[np.ndarray] | None,
) -> np.ndarray:
    """Merge detections while suppressing artificial registered-frame borders.

    ECPN sees a sharp transition where a rotated frame ends and its missing pixels
    are filled from the neighbouring frames. A plain maximum keeps that false
    response forever. Distance-based confidence only reduces a frame's influence
    close to its own technical border; away from borders max merge is unchanged.
    """
    if not probabilities:
        raise ValueError("No probability maps were provided for merging")
    if not valid_masks or len(probabilities) <= 1 or len(valid_masks) != len(probabilities):
        return np.maximum.reduce(probabilities).astype(np.float32)

    shape = probabilities[0].shape
    if any(probability.shape != shape for probability in probabilities):
        raise ValueError("All probability maps must have the same size")

    weighted_probabilities = []
    for probability, mask in zip(probabilities, valid_masks):
        confidence = _edge_confidence(mask, shape)
        weighted_probabilities.append(np.asarray(probability, dtype=np.float32) * confidence)

    return np.maximum.reduce(weighted_probabilities).astype(np.float32)


def _frame_scores(
    images_bgr: list[np.ndarray],
    valid_masks: list[np.ndarray] | None = None,
) -> list[float]:
    scores = []
    for index, image in enumerate(images_bgr):
        gray = cv2.cvtColor(_normalize_bgr(image), cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        if valid_masks and index < len(valid_masks):
            valid = valid_masks[index] > 0
            valid_ratio = float(np.count_nonzero(valid) / max(1, valid.size))
            if np.count_nonzero(valid) > 64:
                sharpness = float(laplacian[valid].var())
                contrast = float(np.std(gray[valid]))
            else:
                sharpness = 0.0
                contrast = 0.0
        else:
            valid_ratio = 1.0
            sharpness = float(laplacian.var())
            contrast = float(np.std(gray))
        scores.append(float(valid_ratio * (sharpness + contrast)))
    return scores


def _best_frame_indices(
    images_bgr: list[np.ndarray],
    valid_masks: list[np.ndarray] | None,
    count: int = 7,
) -> list[int]:
    scores = _frame_scores(images_bgr, valid_masks)
    ranked = sorted(range(len(images_bgr)), key=lambda index: scores[index], reverse=True)
    return sorted(ranked[: max(1, min(count, len(ranked)))])


def _pad_indices_to_7(indices: list[int], scores: list[float]) -> list[int]:
    if not indices:
        raise ValueError("No frame indices are available for multi-input segmentation")
    padded = list(indices[:7])
    best_index = max(range(len(scores)), key=lambda index: scores[index]) if scores else indices[0]
    while len(padded) < 7:
        padded.append(best_index)
    return padded[:7]


def _multi_input_index_groups(image_count: int) -> list[list[int]]:
    if image_count < 7:
        raise ValueError("The 21-channel ECPN model requires at least 7 images")
    starts = list(range(0, image_count - 6, 7))
    final_start = image_count - 7
    if final_start not in starts:
        starts.append(final_start)
    return [list(range(start, start + 7)) for start in sorted(set(starts))]


def _selected_valid_masks_for_strategy(
    images_bgr: list[np.ndarray],
    valid_masks: list[np.ndarray],
    strategy: str,
) -> list[np.ndarray]:
    """Use only masks belonging to the frames actually sent to the 21-channel model."""
    if strategy in {"padded_to_7", "best_7"} and len(images_bgr) > 7:
        indices = _best_frame_indices(images_bgr, valid_masks, count=7)
        return [valid_masks[index] for index in indices]
    return valid_masks


def _technical_frame_edge_suppression(
    valid_masks: list[np.ndarray],
    shape: tuple[int, int],
    width_px: float = 6.0,
    support_margin_px: int = 12,
) -> np.ndarray:
    """Suppress a frame contour only when no other frame covers it safely.

    A real grain boundary may cross the geometric edge of one warped frame.  If
    another input frame contains that point at least ``support_margin_px`` from
    its own edge, the model response is preserved instead of being cut to zero.
    """
    height, width = shape
    kernel = np.ones((3, 3), dtype=np.uint8)
    normalized: list[np.ndarray] = []
    for mask in valid_masks:
        valid = np.where(mask > 0, 1, 0).astype(np.uint8)
        if valid.shape != shape:
            valid = cv2.resize(valid, (width, height), interpolation=cv2.INTER_NEAREST)
        normalized.append(valid)
    if not normalized:
        return np.ones(shape, dtype=np.float32)

    margin = max(1, int(round(support_margin_px)))
    clean_masks = [cv2.erode(valid, kernel, iterations=margin) for valid in normalized]
    clean_count = np.sum(np.stack(clean_masks, axis=0), axis=0, dtype=np.uint16)
    unsupported_contours = np.zeros((height, width), dtype=np.uint8)
    for valid, clean in zip(normalized, clean_masks):
        inner_contour = valid & (1 - cv2.erode(valid, kernel, iterations=1))
        other_clean_support = (clean_count - clean.astype(np.uint16)) > 0
        unsupported = inner_contour & (~other_clean_support).astype(np.uint8)
        unsupported_contours = np.maximum(unsupported_contours, unsupported)
    if not np.any(unsupported_contours):
        return np.ones(shape, dtype=np.float32)
    distance = cv2.distanceTransform((unsupported_contours == 0).astype(np.uint8), cv2.DIST_L2, 5)
    confidence = np.clip(distance / max(1.0, float(width_px)), 0.0, 1.0).astype(np.float32)
    return confidence * confidence * (3.0 - 2.0 * confidence)


def _multi_frame_edge_confidence(
    valid_masks: list[np.ndarray],
    shape: tuple[int, int],
) -> np.ndarray:
    confidences = [_edge_confidence(mask, shape) for mask in valid_masks]
    return np.maximum.reduce(confidences).astype(np.float32)


def _multi_frame_supported_edge_confidence(
    valid_masks: list[np.ndarray],
    shape: tuple[int, int],
) -> np.ndarray:
    coverage = _multi_frame_edge_confidence(valid_masks, shape)
    technical_edges = _technical_frame_edge_suppression(valid_masks, shape)
    return (coverage * technical_edges).astype(np.float32)


def _edge_confidence(
    mask: np.ndarray,
    shape: tuple[int, int],
    feather_width: float | None = None,
) -> np.ndarray:
    height, width = shape
    valid = np.where(mask > 0, 1, 0).astype(np.uint8)
    if valid.shape != shape:
        valid = cv2.resize(valid, (width, height), interpolation=cv2.INTER_NEAREST)
    if feather_width is None:
        feather_width = float(np.clip(round(min(height, width) * 0.01), 8, 24))
    feather_width = max(1.0, float(feather_width))
    padded = cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    confidence = np.clip(distance / feather_width, 0.0, 1.0).astype(np.float32)
    return confidence * confidence * (3.0 - 2.0 * confidence)


def _ensemble_index_groups(
    images_bgr: list[np.ndarray],
    valid_masks: list[np.ndarray] | None,
) -> list[list[int]]:
    count = len(images_bgr)
    scores = _frame_scores(images_bgr, valid_masks)
    if count <= 7:
        return [_pad_indices_to_7(list(range(count)), scores)]

    groups: list[list[int]] = []
    best = _pad_indices_to_7(_best_frame_indices(images_bgr, valid_masks, count=7), scores)
    groups.append(best)

    even = sorted(set(int(round(value)) for value in np.linspace(0, count - 1, 7)))
    groups.append(_pad_indices_to_7(even, scores))

    max_groups = min(8, count - 6)
    starts = sorted(set(int(round(value)) for value in np.linspace(0, count - 7, max_groups)))
    for start in starts:
        groups.append(list(range(start, start + 7)))

    unique: list[list[int]] = []
    seen = set()
    for group in groups:
        key = tuple(group)
        if key not in seen:
            seen.add(key)
            unique.append(group)
    return unique


def _all_tile_sized(images_bgr: list[np.ndarray], tile_size: int) -> bool:
    return all(image is not None and image.shape[:2] == (tile_size, tile_size) for image in images_bgr)
