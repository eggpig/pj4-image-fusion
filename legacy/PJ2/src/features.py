"""Image feature extractors used by the coursework experiments."""

import cv2
import numpy as np

HSV_BINS = (16, 4, 4)
SIFT_DIMENSIONS = 128
SIFT_MAX_IMAGE_SIDE = 320
SIFT_MAX_KEYPOINTS = 300


def hsv_histogram(image: np.ndarray) -> np.ndarray:
    """Return the L1-normalized joint HSV histogram for a BGR image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # OpenCV stores 8-bit hue in [0, 180) and saturation/value in [0, 256).
    counts = cv2.calcHist([hsv], [0, 1, 2], None, HSV_BINS, [0, 180, 0, 256, 0, 256])
    vector = counts.ravel()
    return vector / vector.sum()


def sift_descriptors(gray: np.ndarray) -> np.ndarray:
    """Extract bounded sets of 128-dimensional SIFT descriptors from grayscale images."""
    height, width = gray.shape
    if max(height, width) > SIFT_MAX_IMAGE_SIDE:
        scale = SIFT_MAX_IMAGE_SIDE / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    detector = cv2.SIFT_create(nfeatures=SIFT_MAX_KEYPOINTS)
    _, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, SIFT_DIMENSIONS), dtype=np.float32)
    return descriptors[:SIFT_MAX_KEYPOINTS]
