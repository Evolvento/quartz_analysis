from __future__ import annotations

import gc
import json
import os

import cv2
import numpy as np

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("ECPN_DEVICE", "cpu")

from backend.app import ecpn
from backend.app.config import SAMPLE_IMAGE
from backend.app.image_io import imread_unicode


def main() -> None:
    image = imread_unicode(SAMPLE_IMAGE, cv2.IMREAD_COLOR)

    ecpn.ECPN_RUNTIME = "torch"
    torch_segmenter = ecpn.ECPNSegmenter(device="cpu")
    torch_probability = torch_segmenter._predict_single_tile(image)
    del torch_segmenter
    gc.collect()

    ecpn.ECPN_RUNTIME = "onnx"
    onnx_segmenter = ecpn.ECPNSegmenter(device="cpu")
    onnx_probability = onnx_segmenter._predict_single_tile(image)

    difference = np.abs(torch_probability - onnx_probability)
    torch_mask = torch_probability >= 0.5
    onnx_mask = onnx_probability >= 0.5
    union = np.count_nonzero(torch_mask | onnx_mask)
    intersection = np.count_nonzero(torch_mask & onnx_mask)
    result = {
        "mean_absolute_error": float(np.mean(difference)),
        "max_absolute_error": float(np.max(difference)),
        "binary_pixel_agreement": float(np.mean(torch_mask == onnx_mask)),
        "binary_iou": float(intersection / max(1, union)),
        "onnx_source": onnx_segmenter._single_model_label,
    }
    print(json.dumps(result, indent=2))
    if result["mean_absolute_error"] > 1e-4 or result["binary_pixel_agreement"] < 0.999:
        raise SystemExit("ONNX output differs too much from PyTorch")


if __name__ == "__main__":
    main()
