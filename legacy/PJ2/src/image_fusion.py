"""Compare CPU-only HSV, SIFT, and HOG feature combinations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from features import SIFT_MAX_IMAGE_SIDE, SIFT_MAX_KEYPOINTS, hsv_histogram
from image_datasets import DATASETS, PROJECT_ROOT, split_file_paths

SEED = 42
DENSE_SIDE = 192
DENSE_SIZES = (16, 28)
DENSE_GRID = tuple((x, y) for y in range(12, 181, 14) for x in range(12, 181, 14))
DENSE_COUNT = len(DENSE_GRID) * len(DENSE_SIZES)
SIFT_DIM = 128
BLOCKS = ("hsv", "sparse_bow", "dense_bow", "hog", "dense_vlad")
# Each weight controls the contribution to squared distance in the RBF kernel.
WEIGHTS = {
    "reference": (0.65, 0.35, 0.0, 0.0, 0.0),
    "dense_bow": (0.45, 0.15, 0.40, 0.0, 0.0),
    "dense_vlad": (0.45, 0.15, 0.0, 0.0, 0.40),
    "dense_bow_vlad": (0.40, 0.10, 0.25, 0.0, 0.25),
    "dense_without_sparse": (0.40, 0.0, 0.30, 0.0, 0.30),
    "hog": (0.45, 0.30, 0.0, 0.25, 0.0),
    "all": (0.35, 0.10, 0.25, 0.15, 0.15),
    "all_more_color": (0.55, 0.10, 0.15, 0.10, 0.10),
}
CANDIDATE_C = (1.0, 4.0, 16.0)
REFERENCE = ("reference", 16.0)


@dataclass
class Images:
    labels: np.ndarray
    colors: np.ndarray
    sparse: np.ndarray
    sparse_cells: np.ndarray
    sparse_counts: np.ndarray
    dense: np.ndarray
    hog: np.ndarray


@dataclass(frozen=True)
class FeatureDistances:
    train: np.ndarray
    evaluation: np.ndarray
    columns: int
    row_sum: float
    row_norm: float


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
        descriptors = np.empty((0, SIFT_DIM), dtype=np.uint8)
    sparse = descriptors[:SIFT_MAX_KEYPOINTS].astype(np.uint8)
    cells = np.array([
        2 * (point.pt[1] >= h / 2) + (point.pt[0] >= w / 2)
        for point in points[:len(sparse)]
    ], dtype=np.uint8)
    return sparse, cells


def hog_features(gray):
    descriptor = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    return descriptor.compute(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)).ravel()


def extract_image(path):
    image, gray = load_color_and_gray(path)
    detector = cv2.SIFT_create(nfeatures=SIFT_MAX_KEYPOINTS)
    sparse, cells = sparse_keypoint_features(gray, detector)
    dense_image = cv2.resize(gray, (DENSE_SIDE, DENSE_SIDE), interpolation=cv2.INTER_AREA)
    keypoints = [cv2.KeyPoint(x, y, size) for size in DENSE_SIZES for x, y in DENSE_GRID]
    _, dense = detector.compute(dense_image, keypoints)
    return color_features(image), sparse, cells, dense.astype(np.uint8), hog_features(gray)


def extract_split(dataset, root, split, workers):
    paths, labels = split_file_paths(dataset, root, split)
    count = len(paths)
    sparse = np.zeros((count, SIFT_MAX_KEYPOINTS, SIFT_DIM), dtype=np.uint8)
    cells = np.zeros((count, SIFT_MAX_KEYPOINTS), dtype=np.uint8)
    sparse_counts = np.zeros(count, dtype=np.int32)
    dense = np.empty((count, DENSE_COUNT, SIFT_DIM), dtype=np.uint8)
    colors, hog = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, count, 64):
            rows = pool.map(extract_image, paths[start:start + 64])
            for offset, (color, desc, regions, grid, shape) in enumerate(rows):
                index = start + offset
                sparse_counts[index] = len(desc)
                sparse[index, :len(desc)] = desc
                cells[index, :len(desc)] = regions
                dense[index] = grid
                colors.append(color)
                hog.append(shape)
            if (start + 64) // 1000 != start // 1000 or start + 64 >= count:
                print(f"{split}: {len(colors)}/{count} images", flush=True)
    return Images(labels, np.stack(colors), sparse, cells, sparse_counts, dense, unit_rows(np.stack(hog)))


def root_sift(rows):
    descriptors = rows.astype(np.float32)
    descriptors /= np.maximum(descriptors.sum(axis=-1, keepdims=True), 1)
    return np.sqrt(descriptors, out=descriptors)


def unit_rows(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows /= np.maximum(norms, np.finfo(rows.dtype).eps)
    return rows


def training_samples(images):
    # Sample independently of which rows will be used to fit the vocabulary.
    # Preserve the sparse baseline's fixed seed and descriptor sampling.
    sparse_rng = np.random.default_rng(SEED)
    dense_rng = np.random.default_rng(SEED)
    sparse_samples, dense_samples = [], []
    for index, count in enumerate(images.sparse_counts):
        indices = sparse_rng.choice(count, min(16, count), replace=False)
        sparse_samples.append(images.sparse[index, indices])
        indices = dense_rng.choice(DENSE_COUNT, 32, replace=False)
        dense_samples.append(images.dense[index, indices])
    return sparse_samples, np.stack(dense_samples)


def fit_vocabularies(samples, indexes):
    sparse, dense = samples
    sparse_rows = np.concatenate([sparse[index] for index in indexes]).astype(np.float32)
    dense_rows = root_sift(dense[indexes].reshape(-1, SIFT_DIM))
    return tuple(
        MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=SEED).fit(rows)
        for k, rows in ((256, sparse_rows), (384, dense_rows), (48, dense_rows))
    )


def spatial_histograms(row_ids, cells, words, counts, size):
    rows = len(counts)
    whole = np.zeros((rows, size), dtype=np.float32)
    regions = np.zeros((rows, 4 * size), dtype=np.float32)
    np.add.at(whole, (row_ids, words), 1)
    np.add.at(regions, (row_ids, cells * size + words), 1)
    denominator = np.maximum(1, counts[:, None]).astype(np.float32)
    return np.sqrt(np.hstack((whole, regions)) / (2 * denominator))


def visual_features(images, vocabularies):
    sparse_vocabulary, dense_vocabulary, vlad_vocabulary = vocabularies
    dense_regions = np.array([
        2 * (y >= DENSE_SIDE / 2) + (x >= DENSE_SIDE / 2)
        for _ in DENSE_SIZES for x, y in DENSE_GRID
    ], dtype=np.int32)
    sparse, dense, vlad = [], [], []
    for start in range(0, len(images.labels), 64):
        stop = min(start + 64, len(images.labels))
        count = stop - start
        sparse_counts = images.sparse_counts[start:stop]
        order = np.arange(count)
        keep = np.arange(SIFT_MAX_KEYPOINTS) < sparse_counts[:, None]
        descriptors = images.sparse[start:stop][keep].astype(np.float32)
        sparse_words = (sparse_vocabulary.predict(descriptors)
                        if len(descriptors) else np.empty(0, dtype=np.int32))
        sparse.append(spatial_histograms(
            np.repeat(order, sparse_counts), images.sparse_cells[start:stop][keep].astype(np.int32),
            sparse_words, sparse_counts, sparse_vocabulary.n_clusters,
        ))

        descriptors = root_sift(images.dense[start:stop].reshape(-1, SIFT_DIM))
        row_ids = np.repeat(order, DENSE_COUNT)
        dense_words = dense_vocabulary.predict(descriptors)
        dense.append(spatial_histograms(
            row_ids, np.tile(dense_regions, count), dense_words,
            np.full(count, DENSE_COUNT), dense_vocabulary.n_clusters,
        ))

        vlad_words = vlad_vocabulary.predict(descriptors)
        residuals = descriptors - vlad_vocabulary.cluster_centers_[vlad_words]
        aggregated = np.zeros((count * vlad_vocabulary.n_clusters, SIFT_DIM), dtype=np.float32)
        np.add.at(aggregated, row_ids * vlad_vocabulary.n_clusters + vlad_words, residuals)
        # Normalize each center's residual vector, then apply a signed square root.
        aggregated = unit_rows(aggregated).reshape(count, -1)
        vlad.append(unit_rows(np.sign(aggregated) * np.sqrt(np.abs(aggregated))))

    return images.colors, np.vstack(sparse), np.vstack(dense), images.hog, np.vstack(vlad)


def squared_distances(left, right, left_norm, right_norm):
    distances = left @ right.T
    distances *= -2
    distances += left_norm[:, None]
    distances += right_norm[None, :]
    return np.maximum(distances, 0, out=distances)


def distance_profiles(train_features, eval_features):
    profiles = []
    for x, y in zip(train_features, eval_features):
        x_norm = np.einsum("ij,ij->i", x, x)
        y_norm = np.einsum("ij,ij->i", y, y)
        train = squared_distances(x, x, x_norm, x_norm)
        np.fill_diagonal(train, 0)
        evaluation = squared_distances(y, x, y_norm, x_norm)
        profiles.append(FeatureDistances(
            train, evaluation, x.shape[1], float(x.sum(axis=1).mean()), float(x_norm.mean()),
        ))
    return profiles


def rbf_matrices(profiles, recipe):
    active = [(weight, profile) for weight, profile in zip(WEIGHTS[recipe], profiles) if weight]
    columns = sum(profile.columns for _, profile in active)
    row_sum = sum(weight ** 0.5 * profile.row_sum for weight, profile in active)
    row_norm = sum(weight * profile.row_norm for weight, profile in active)
    gamma = 1 / (row_norm - row_sum ** 2 / columns)

    matrices = []
    for field in ("train", "evaluation"):
        distance = np.zeros_like(getattr(active[0][1], field))
        for weight, profile in active:
            distance += weight * getattr(profile, field)
        distance *= -gamma
        np.exp(distance, out=distance)
        matrices.append(np.ascontiguousarray(distance, dtype=np.float64))
    return matrices, gamma


def evaluate(matrices, c, y_train, y_eval):
    prediction = SVC(kernel="precomputed", C=c).fit(matrices[0], y_train).predict(matrices[1])
    return prediction, {
        "accuracy": float(accuracy_score(y_eval, prediction)),
        "macro_f1": float(f1_score(y_eval, prediction, average="macro")),
        "correct_predictions": int(np.count_nonzero(y_eval == prediction)),
    }


def save_result(directory, dataset, prediction, labels, metrics):
    directory.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(labels, prediction, labels=dataset.classes)
    metrics["class_order"] = dataset.classes
    metrics["confusion_matrix"] = matrix.tolist()
    metrics["per_class_recall"] = dict(zip(dataset.classes, (matrix.diagonal() / matrix.sum(axis=1)).tolist()))
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    plot_confusion_matrix(directory / "confusion_matrix.png", dataset, matrix, metrics["recipe"])


def plot_confusion_matrix(path, dataset, matrix, recipe):
    figure = Figure(figsize=(10, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    display = ConfusionMatrixDisplay(matrix, display_labels=[name.replace("_", " ") for name in dataset.classes])
    display.plot(ax=axes, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=45)
    features = "Spatial HSV + SIFT" if recipe == "reference" else "Fused features"
    axes.set_title(f"{dataset.title}: {features} + RBF SVM")
    figure.savefig(path, dpi=150)


def validate(train, samples):
    trials = {(recipe, c): [] for recipe in WEIGHTS for c in CANDIDATE_C}
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit, val) in enumerate(splitter.split(train.labels, train.labels), start=1):
        if fold > 2:
            break
        features = visual_features(train, fit_vocabularies(samples, fit))
        profiles = distance_profiles([x[fit] for x in features], [x[val] for x in features])
        for recipe in WEIGHTS:
            matrices, _ = rbf_matrices(profiles, recipe)
            for c in CANDIDATE_C:
                _, metrics = evaluate(matrices, c, train.labels[fit], train.labels[val])
                trials[recipe, c].append(metrics)
            del matrices
        del profiles
        best = max(trials, key=lambda spec: trials[spec][-1]["accuracy"])
        print(f"Fold {fold}: {best} {trials[best][-1]['accuracy']:.2%}", flush=True)
    rows = [
        dict(recipe=recipe, C=c, folds=folds,
             accuracy=float(np.mean([fold["accuracy"] for fold in folds])),
             macro_f1=float(np.mean([fold["macro_f1"] for fold in folds])))
        for (recipe, c), folds in trials.items()
    ]
    return sorted(rows, key=lambda row: (row["accuracy"], row["macro_f1"]), reverse=True)


def run_experiment(dataset, root, results_dir, workers):
    cv2.setNumThreads(1)
    started = perf_counter()
    with threadpool_limits(limits=workers):
        train = extract_split(dataset, root, "train", workers)
        samples = training_samples(train)
        validation = validate(train, samples)
        winner = validation[0]
        print(f"Selected on training folds: {winner['recipe']} C={winner['C']:g}, "
              f"validation accuracy {winner['accuracy']:.2%}", flush=True)
        vocabulary = fit_vocabularies(samples, np.arange(len(train.labels)))
        train_features = visual_features(train, vocabulary)
        test = extract_split(dataset, root, "test", workers)
        profiles = distance_profiles(train_features, visual_features(test, vocabulary))
        for tag, (recipe, c) in (("reference", REFERENCE), ("selected", (winner["recipe"], winner["C"]))):
            matrices, gamma = rbf_matrices(profiles, recipe)
            prediction, metrics = evaluate(matrices, c, train.labels, test.labels)
            del matrices
            metrics.update(
                dataset=dataset.name, recipe=recipe, weights=dict(zip(BLOCKS, WEIGHTS[recipe])),
                classifier={"name": "SVC", "kernel": "rbf", "C": c, "gamma": gamma},
                train_images=len(train.labels), test_images=len(test.labels),
                sparse_words=256, dense_words=384, vlad_centers=48,
                elapsed_seconds=round(perf_counter() - started, 2),
                python_packages={"opencv": cv2.__version__, "numpy": np.__version__},
            )
            directory = results_dir / f"{dataset.key}_fusion_{tag}"
            save_result(directory, dataset, prediction, test.labels, metrics)
            print(f"Official {tag}: {metrics['accuracy']:.2%} "
                  f"({metrics['correct_predictions']}/{len(test.labels)}), F1 {metrics['macro_f1']:.4f}", flush=True)
        metadata = {"splitter": {"n_splits": 5, "evaluated_folds": 2, "random_state": SEED}, "trials": validation}
        (results_dir / f"{dataset.key}_fusion_selected" / "validation.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-dir", type=Path, help="Extracted dataset root")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    dataset = DATASETS[args.dataset]
    try:
        root = dataset.resolve_input(args.data_dir, directory_only=True)
    except FileNotFoundError as error:
        parser.error(str(error))
    run_experiment(dataset, root, args.results_dir, args.workers)


if __name__ == "__main__":
    main()

