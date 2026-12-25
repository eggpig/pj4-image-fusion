"""PJ2 分区颜色、纹理、SIFT 词袋与 VLAD。只有视觉词典随拟合子集变化。"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

HSV_BINS = (16, 4, 4)
SIFT_MAX_IMAGE_SIDE = 320
SIFT_MAX_KEYPOINTS = 300
SEED = 42
DENSE_SIDE = 192
DENSE_SIZES = (16, 28)
DENSE_GRID = tuple((x, y) for y in range(12, 181, 14) for x in range(12, 181, 14))
DENSE_COUNT = len(DENSE_GRID) * len(DENSE_SIZES)


def hsv_histogram(image: np.ndarray) -> np.ndarray:
    """Return the L1-normalized joint HSV histogram for a BGR image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # OpenCV stores 8-bit hue in [0, 180) and saturation/value in [0, 256).
    counts = cv2.calcHist([hsv], [0, 1, 2], None, HSV_BINS, [0, 180, 0, 256, 0, 256])
    vector = counts.ravel()
    return vector / vector.sum()


def color_features(image):
    h, w = image.shape[:2]
    h_mid, w_mid = h // 2, w // 2
    quadrants = (image[:h_mid, :w_mid], image[:h_mid, w_mid:],
                 image[h_mid:, :w_mid], image[h_mid:, w_mid:])
    return np.sqrt(np.concatenate([
        0.5 * hsv_histogram(image),
        *(0.125 * hsv_histogram(region) for region in quadrants),
    ]))


def load_color_and_gray(path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None or gray is None:
        raise ValueError(f"Cannot decode {path}")
    h, w = gray.shape
    if max(h, w) > SIFT_MAX_IMAGE_SIDE:
        scale = SIFT_MAX_IMAGE_SIDE / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return image, gray


def sparse_keypoint_features(gray, detector):
    h, w = gray.shape
    points, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.uint8)
    sparse = descriptors[:SIFT_MAX_KEYPOINTS].astype(np.uint8)
    cells = np.array([
        2 * (point.pt[1] >= h / 2) + (point.pt[0] >= w / 2)
        for point in points[:len(sparse)]
    ], dtype=np.uint8)
    return sparse, cells


def hog_features(gray):
    descriptor = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    return descriptor.compute(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)).ravel()


def uniform_bin(code):
    rotated = ((code << 1) | (code >> 7)) & 255
    return code.bit_count() if (code ^ rotated).bit_count() <= 2 else 9


UNIFORM_BINS = np.array([uniform_bin(code) for code in range(256)], dtype=np.uint8)


def regions(image):
    h, w = image.shape[:2]
    hm, wm = h // 2, w // 2
    return (
        image, image[h//5:h-h//5, w//5:w-w//5], image[:hm, :wm], image[:hm, wm:],
        image[hm:, :wm], image[hm:, wm:],
    )


def center_color(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    weights = (0.25, 0.50, 0.0625, 0.0625, 0.0625, 0.0625)
    parts = []
    for region, weight in zip(regions(lab), weights):
        counts = cv2.calcHist([region], [0, 1, 2], None, [6, 12, 12], [0, 256, 0, 256, 0, 256]).ravel()
        parts.append(counts * (0.5 * weight / counts.sum()))
    parts.append(0.5 * hsv_histogram(regions(image)[1]))
    return np.sqrt(np.concatenate(parts))


def lbp_features(gray):
    texture = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    weights = (0.25, 0.125, 0.03125, 0.03125, 0.03125, 0.03125)
    parts = []
    for radius in (1, 3):
        size = 128 - 2 * radius
        center = texture[radius:radius+size, radius:radius+size]
        codes = np.zeros_like(center)
        for bit, (dy, dx) in enumerate(offsets):
            y, x = radius + dy * radius, radius + dx * radius
            codes |= (texture[y:y+size, x:x+size] >= center).astype(np.uint8) << bit
        for region, weight in zip(regions(UNIFORM_BINS[codes]), weights):
            counts = np.bincount(region.ravel(), minlength=10).astype(np.float32)
            parts.append(counts * (weight / counts.sum()))
    return np.sqrt(np.concatenate(parts))


def root_sift(rows):
    descriptors = rows.astype(np.float32)
    descriptors /= np.maximum(descriptors.sum(axis=-1, keepdims=True), 1)
    return np.sqrt(descriptors, out=descriptors)


def unit_rows(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows /= np.maximum(norms, np.finfo(rows.dtype).eps)
    return rows


def spatial_histograms(row_ids, cells, words, counts, size):
    rows = len(counts)
    whole = np.zeros((rows, size), dtype=np.float32)
    regions = np.zeros((rows, 4 * size), dtype=np.float32)
    np.add.at(whole, (row_ids, words), 1)
    np.add.at(regions, (row_ids, cells * size + words), 1)
    denominator = np.maximum(1, counts[:, None]).astype(np.float32)
    return np.sqrt(np.hstack((whole, regions)) / (2 * denominator))


def extract_image(path, food):
    image, gray = load_color_and_gray(path)
    detector = cv2.SIFT_create(nfeatures=SIFT_MAX_KEYPOINTS)
    desc, cells = sparse_keypoint_features(gray, detector)
    blocks = dict(hsv=color_features(image), hog=hog_features(gray))
    dense = None
    if food:
        blocks.update(center_color=center_color(image), lbp=lbp_features(gray))
    else:
        small = cv2.resize(gray, (DENSE_SIDE, DENSE_SIDE), interpolation=cv2.INTER_AREA)
        grid = [cv2.KeyPoint(x, y, s) for s in DENSE_SIZES for x, y in DENSE_GRID]
        dense = detector.compute(small, grid)[1].astype(np.uint8)
    return blocks, desc, cells, dense


def extract(paths, food, workers):
    """每张图仅解码一次，所有折共用未量化的描述子与固定特征。"""
    cv2.setNumThreads(1)
    blocks, sparse, cells, dense = {}, [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (features, desc, regions, grid) in enumerate(
            pool.map(partial(extract_image, food=food), paths), 1
        ):
            for key, vector in features.items():
                blocks.setdefault(key, []).append(vector)
            sparse.append(desc)
            cells.append(regions)
            if not food:
                dense.append(grid)
            if i % 1000 == 0 or i == len(paths):
                print(f"HSV + SIFT + HOG: {i}/{len(paths)}", flush=True)
    fixed = {name: np.stack(rows) for name, rows in blocks.items()}
    fixed["hog"] = unit_rows(fixed["hog"])
    return fixed, sparse, cells, dense


def sample(rows, fit, limit):
    rng = np.random.default_rng(SEED)
    return np.concatenate([
        rows[i][rng.choice(len(rows[i]), min(limit, len(rows[i])), replace=False)]
        for i in fit
    ])


def fit_centers(sparse, dense, fit):
    """fit 仅含当前折的训练行号。VLAD 和密集词袋共用抽样，分别聚类。"""
    def kmeans(x, k):
        return MiniBatchKMeans(
            n_clusters=k, batch_size=4096, n_init=3, random_state=SEED
        ).fit(x).cluster_centers_

    centers = {"sparse_bow": kmeans(sample(sparse, fit, 16).astype(np.float32), 256)}
    if dense:
        rows = root_sift(sample(dense, fit, 32))
        centers.update(dense_bow=kmeans(rows, 384), dense_vlad=kmeans(rows, 48))
    return centers


def nearest(x, centers):
    # 对固定描述子，最小化 ||x-c||² 等价于最大化 2 x·c - ||c||²。
    return np.argmax(x @ centers.T - 0.5 * np.sum(centers ** 2, axis=1), axis=1)


def encode(sparse, cells, dense, centers, n):
    """前 n 张图逐批编码，折外计算时不读验证集或测试集。"""
    grid_cells = np.array([2 * (y >= 96) + (x >= 96)
                           for _ in DENSE_SIZES for x, y in DENSE_GRID])
    output = {name: np.empty((n, len(c) * (128 if name == "dense_vlad" else 5)), np.float32)
              for name, c in centers.items()}
    for start in range(0, n, 64):
        batch = slice(start, min(n, start + 64))
        counts = np.array(list(map(len, sparse[batch])))
        order = np.arange(len(counts))
        x = np.concatenate(sparse[batch]).astype(np.float32)
        output["sparse_bow"][batch] = spatial_histograms(
            np.repeat(order, counts), np.concatenate(cells[batch]).astype(int),
            nearest(x, centers["sparse_bow"]), counts, 256
        )
        if not dense:
            continue
        x = root_sift(np.concatenate(dense[batch]))
        ids = np.repeat(order, DENSE_COUNT)
        output["dense_bow"][batch] = spatial_histograms(
            ids, np.tile(grid_cells, len(order)), nearest(x, centers["dense_bow"]),
            np.full(len(order), DENSE_COUNT), 384
        )
        c = centers["dense_vlad"]
        labels = nearest(x, c)
        v = np.zeros((len(order) * len(c), 128), np.float32)
        np.add.at(v, ids * len(c) + labels, x - c[labels])
        v = unit_rows(v).reshape(len(order), -1)
        output["dense_vlad"][batch] = unit_rows(np.sign(v) * np.sqrt(np.abs(v)))
    return output
