from __future__ import annotations

import cv2
import numpy as np


def rotate_same_size(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate an image around its centre without changing its canvas size."""
    height, width = image.shape[:2]
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, float(angle_degrees), 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def skeletonize(image: np.ndarray, method: str = "zhang_suen") -> np.ndarray:
    """Return a one-pixel skeleton using the selected topology-preserving method."""
    normalized = str(method or "zhang_suen").strip().lower().replace("-", "_")
    if normalized == "guo_hall":
        return _skeletonize_guo_hall(image)
    if normalized == "morphological":
        return _skeletonize_morphological(image)
    if normalized != "zhang_suen":
        raise ValueError(f"Unsupported skeletonization method: {method}")
    return _skeletonize_zhang_suen(image)


def _skeletonize_zhang_suen(image: np.ndarray) -> np.ndarray:
    current = (image > 0).astype(np.uint8)
    if current.ndim != 2:
        raise ValueError("skeletonize expects a 2D image")

    padded = np.pad(current, 1, mode="constant")
    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            centre = padded[1:-1, 1:-1]
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if phase == 0:
                triplet_a = p2 * p4 * p6
                triplet_b = p4 * p6 * p8
            else:
                triplet_a = p2 * p4 * p8
                triplet_b = p2 * p6 * p8
            remove = (
                (centre == 1)
                & (neighbours >= 2)
                & (neighbours <= 6)
                & (transitions == 1)
                & (triplet_a == 0)
                & (triplet_b == 0)
            )
            if np.any(remove):
                centre[remove] = 0
                changed = True

    return padded[1:-1, 1:-1].astype(bool)


def _skeletonize_guo_hall(image: np.ndarray) -> np.ndarray:
    current = (image > 0).astype(np.uint8)
    if current.ndim != 2:
        raise ValueError("skeletonize expects a 2D image")
    padded = np.pad(current, 1, mode="constant")
    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            centre = padded[1:-1, 1:-1]
            p2, p3 = padded[:-2, 1:-1], padded[:-2, 2:]
            p4, p5 = padded[1:-1, 2:], padded[2:, 2:]
            p6, p7 = padded[2:, 1:-1], padded[2:, :-2]
            p8, p9 = padded[1:-1, :-2], padded[:-2, :-2]
            c = (
                ((p2 == 0) & ((p3 | p4) > 0)).astype(np.uint8)
                + ((p4 == 0) & ((p5 | p6) > 0)).astype(np.uint8)
                + ((p6 == 0) & ((p7 | p8) > 0)).astype(np.uint8)
                + ((p8 == 0) & ((p9 | p2) > 0)).astype(np.uint8)
            )
            n1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8)
            n2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9)
            neighbours = np.minimum(n1, n2)
            if phase == 0:
                preserve = ((p6 | p7 | (1 - p9)) & p8)
            else:
                preserve = ((p2 | p3 | (1 - p5)) & p4)
            remove = (centre == 1) & (c == 1) & (neighbours >= 2) & (neighbours <= 3) & (preserve == 0)
            if np.any(remove):
                centre[remove] = 0
                changed = True
    return padded[1:-1, 1:-1].astype(bool)


def _skeletonize_morphological(image: np.ndarray) -> np.ndarray:
    current = np.where(image > 0, 255, 0).astype(np.uint8)
    if current.ndim != 2:
        raise ValueError("skeletonize expects a 2D image")
    skeleton = np.zeros_like(current)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while np.any(current):
        eroded = cv2.erode(current, kernel)
        opened = cv2.dilate(eroded, kernel)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(current, opened))
        current = eroded
    return skeleton > 0
