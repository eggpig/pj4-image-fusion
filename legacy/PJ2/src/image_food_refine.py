"""Refine the Food-101 CPU baseline with center color and LBP features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from features import SIFT_MAX_KEYPOINTS, hsv_histogram
from image_datasets import DATASETS, PROJECT_ROOT, split_file_paths
from image_fusion import (
    SEED, color_features, distance_profiles, evaluate, save_result,
    hog_features, load_color_and_gray, sparse_keypoint_features, spatial_histograms,
    unit_rows,
)

BLOCKS = ("hsv", "sparse_bow", "hog", "center_color", "lbp")
WEIGHTS = {
    "previous": (0.45, 0.30, 0.25, 0.0, 0.0),
    "center_color": (0.30, 0.25, 0.20, 0.25, 0.0),
    "more_center_color": (0.20, 0.25, 0.15, 0.40, 0.0),
    "lbp": (0.38, 0.25, 0.22, 0.0, 0.15),
    "center_and_lbp": (0.25, 0.20, 0.20, 0.25, 0.10),
}
SVMS = ((4.0, 1.0), (16.0, 1.0), (16.0, 0.5), (16.0, 2.0), (64.0, 0.5))
REFERENCE = ("previous", 16.0, 1.0)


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


def extract_image(path):
    image, gray = load_color_and_gray(path)
    detector = cv2.SIFT_create(nfeatures=SIFT_MAX_KEYPOINTS)
    descriptors, cells = sparse_keypoint_features(gray, detector)
    return (
        color_features(image), descriptors, cells.astype(np.int32), hog_features(gray),
        center_color(image), lbp_features(gray),
    )


def extract_split(dataset, root, split, workers):
    paths, label = split_file_paths(dataset, root, split)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(extract_image, paths):
            rows.append(row)
            if len(rows) % 1000 == 0 or len(rows) == len(paths):
                print(f"{split}: {len(rows)}/{len(paths)} extracted", flush=True)
    hsv, sparse, cells, hog, color, texture = zip(*rows, strict=True)
    return label, sparse, cells, (np.stack(hsv), unit_rows(np.stack(hog)), np.stack(color), np.stack(texture))


def train_vocabulary(samples, indexes):
    return MiniBatchKMeans(n_clusters=256, batch_size=4096, n_init=3, random_state=SEED).fit(
        np.concatenate([samples[index] for index in indexes]).astype(np.float32)
    )


def encode(descriptors, cells, vocabulary):
    features = []
    for start in range(0, len(descriptors), 64):
        stop = min(start + 64, len(descriptors))
        rows = descriptors[start:stop]
        counts = np.array([len(row) for row in rows])
        batch = np.concatenate(rows).astype(np.float32)
        words = vocabulary.predict(batch) if len(batch) else np.empty(0, dtype=np.int32)
        features.append(spatial_histograms(
            np.repeat(np.arange(len(rows)), counts), np.concatenate(cells[start:stop]),
            words, counts, vocabulary.n_clusters,
        ))
    return np.vstack(features)


def matrices_for_weights(profiles, weights):
    active = [(w, profile) for w, profile in zip(weights, profiles, strict=True) if w]
    columns = sum(p.columns for _, p in active)
    rowsum = sum(w ** 0.5 * p.row_sum for w, p in active)
    rownorm = sum(w * p.row_norm for w, p in active)
    gamma = 1 / (rownorm - rowsum**2 / columns)
    return (
        sum(w * p.train for w, p in active),
        sum(w * p.evaluation for w, p in active),
    ), gamma


def kernel(distances, gamma):
    return tuple(np.ascontiguousarray(np.exp(-gamma * distance), dtype=np.float64) for distance in distances)


def score_trials(features, label, fit, val, trials):
    profiles = distance_profiles([x[fit] for x in features], [x[val] for x in features])
    for recipe, weights in WEIGHTS.items():
        distances, gamma = matrices_for_weights(profiles, weights)
        for c, scale in SVMS:
            matrices = kernel(distances, gamma * scale)
            _, result = evaluate(matrices, c, label[fit], label[val])
            del matrices
            trials[recipe, c, scale].append(result)


def run(root, output, workers):
    dataset = DATASETS["food101"]
    started = perf_counter()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=workers):
        label, descriptors, cells, (hsv, hog, color, texture) = extract_split(dataset, root, "train", workers)
        rng = np.random.default_rng(SEED)
        samples = [d[rng.choice(len(d), min(len(d), 16), replace=False)] for d in descriptors]
        trials = {(recipe, c, scale): [] for recipe in WEIGHTS for c, scale in SVMS}
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        # The fusion extension used folds 1 and 2. Use the other three for this round.
        for fold, (fit, val) in enumerate(splitter.split(label, label), start=1):
            if fold < 3:
                continue
            sparse = encode(descriptors, cells, train_vocabulary(samples, fit))
            score_trials((hsv, sparse, hog, color, texture), label, fit, val, trials)
            best = max(trials, key=lambda spec: trials[spec][-1]["accuracy"])
            print(f"Fold {fold}: {best} {trials[best][-1]['accuracy']:.2%}", flush=True)
        validation = [
            dict(recipe=recipe, C=c, gamma_multiplier=scale, folds=fold_scores,
                 accuracy=float(np.mean([x["accuracy"] for x in fold_scores])),
                 macro_f1=float(np.mean([x["macro_f1"] for x in fold_scores])))
            for (recipe, c, scale), fold_scores in trials.items()
        ]
        validation.sort(key=lambda row: (row["accuracy"], row["macro_f1"]), reverse=True)
        winner = validation[0]
        selected = (winner["recipe"], winner["C"], winner["gamma_multiplier"])
        reference = next(row for row in validation if (row["recipe"], row["C"], row["gamma_multiplier"]) == REFERENCE)
        print(f"Validation reference {reference['accuracy']:.2%} vs selected {winner['accuracy']:.2%}: {selected}", flush=True)

        vocabulary = train_vocabulary(samples, np.arange(len(label)))
        train_features = (hsv, encode(descriptors, cells, vocabulary), hog, color, texture)
        test_y, test_sparse, test_cells, (test_hsv, test_hog, test_color, test_texture) = extract_split(dataset, root, "test", workers)
        test_features = (test_hsv, encode(test_sparse, test_cells, vocabulary), test_hog, test_color, test_texture)
        profiles = distance_profiles(train_features, test_features)
        for tag, (recipe, c, scale) in (("reference", REFERENCE), ("selected", selected)):
            distances, gamma = matrices_for_weights(profiles, WEIGHTS[recipe])
            prediction, metrics = evaluate(kernel(distances, gamma * scale), c, label, test_y)
            metrics.update(
                dataset=dataset.name, recipe=recipe, weights=dict(zip(BLOCKS, WEIGHTS[recipe])),
                classifier={"name": "SVC", "kernel": "rbf", "C": c, "gamma": gamma * scale, "gamma_multiplier": scale},
                train_images=len(label), test_images=len(test_y), sparse_words=256,
                elapsed_seconds=round(perf_counter() - started, 2),
                python_packages={"opencv": cv2.__version__, "numpy": np.__version__},
            )
            save_result(output / f"food101_refine_{tag}", dataset, prediction, test_y, metrics)
            print(f"Official {tag}: {metrics['accuracy']:.2%} ({metrics['correct_predictions']}/{len(test_y)}), "
                  f"F1 {metrics['macro_f1']:.4f}", flush=True)
        metadata = {"splitter": {"n_splits": 5, "folds": [3, 4, 5], "random_state": SEED}, "trials": validation}
        (output / "food101_refine_selected" / "validation.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Extracted Food-101 root")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        root = DATASETS["food101"].resolve_input(args.data_dir, directory_only=True)
    except FileNotFoundError as error:
        parser.error(str(error))
    run(root, args.results_dir, args.workers)


if __name__ == "__main__":
    main()

