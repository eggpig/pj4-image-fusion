"""Evaluate classifiers on SIFT visual-word histograms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from typing import BinaryIO

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from features import SIFT_DIMENSIONS, SIFT_MAX_IMAGE_SIDE, SIFT_MAX_KEYPOINTS, sift_descriptors
from image_classification import CLASSIFIERS, evaluate_classifier
from image_datasets import DATASETS, PROJECT_ROOT, ImageDataset, ImageRecord

VISUAL_WORDS = 256
VOCABULARY_SAMPLES_PER_IMAGE = 16
RANDOM_SEED = 42
WORKERS = 4
ENCODING_BATCH_IMAGES = 64


def extract_image_descriptors(record: ImageRecord) -> np.ndarray:
    gray = cv2.imdecode(np.frombuffer(record.contents, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not decode image: {record.image_id}")
    return sift_descriptors(gray)


def encode_batch(file: BinaryIO, counts: list[int], vocabulary: MiniBatchKMeans) -> np.ndarray:
    """Read consecutive descriptor sets and turn them into L1-normalized word counts."""
    histogram = np.zeros((len(counts), vocabulary.n_clusters), dtype=np.float32)
    total = sum(counts)
    if total:
        byte_count = total * SIFT_DIMENSIONS * np.dtype(np.float32).itemsize
        data = file.read(byte_count)
        descriptors = np.frombuffer(data, dtype=np.float32).reshape(total, SIFT_DIMENSIONS)
        word_ids = vocabulary.predict(descriptors)
        image_rows = np.repeat(np.arange(len(counts)), counts)
        np.add.at(histogram, (image_rows, word_ids), 1)
        histogram /= np.maximum(1, counts)[:, None]
    return histogram


def run_experiment(
    dataset: ImageDataset, input_path: Path, results_dir: Path, classifiers: tuple[str, ...] = CLASSIFIERS
) -> None:
    rows = {"train": [], "test": []}
    labels = {"train": [], "test": []}
    splits = []
    counts = []
    samples = []
    rng = np.random.default_rng(RANDOM_SEED)

    cv2.setNumThreads(1)
    with TemporaryFile() as descriptor_file:
        started = perf_counter()
        records = dataset.images(input_path)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            # Bound the number of decoded images and descriptors held in memory.
            while batch := list(islice(records, WORKERS * 8)):
                extracted = executor.map(extract_image_descriptors, batch)
                for record, descriptors in zip(batch, extracted, strict=True):
                    descriptor_file.write(descriptors.tobytes())
                    count = len(descriptors)
                    counts.append(count)
                    splits.append(record.split)
                    labels[record.split].append(record.label)
                    if record.split == "train" and count:
                        selected = rng.choice(count, size=min(count, VOCABULARY_SAMPLES_PER_IMAGE), replace=False)
                        samples.append(descriptors[selected])
                    if len(counts) % 1000 == 0:
                        print(f"SIFT extracted from {len(counts)} images.", flush=True)
        extraction_seconds = perf_counter() - started

        sample_count = sum(map(len, samples))
        if sample_count < VISUAL_WORDS:
            raise ValueError(f"Found only {sample_count} training descriptors for {VISUAL_WORDS} visual words.")
        print(f"Fitting {VISUAL_WORDS} visual words on {sample_count} training descriptors.", flush=True)
        vocabulary = MiniBatchKMeans(
            n_clusters=VISUAL_WORDS, batch_size=4096, n_init=3, random_state=RANDOM_SEED
        )
        with threadpool_limits(limits=WORKERS):
            started = perf_counter()
            vocabulary.fit(np.concatenate(samples))
            vocabulary_seconds = perf_counter() - started

            print(f"Encoding {len(counts)} images with the fitted vocabulary.", flush=True)
            started = perf_counter()
            descriptor_file.seek(0)
            for offset in range(0, len(counts), ENCODING_BATCH_IMAGES):
                end = offset + ENCODING_BATCH_IMAGES
                histograms = encode_batch(descriptor_file, counts[offset:end], vocabulary)
                for split, vector in zip(splits[offset:end], histograms, strict=True):
                    rows[split].append(vector)
            encoding_seconds = perf_counter() - started

    feature_parameters = {
        "name": "SIFT bag of visual words",
        "descriptor_dimensions": SIFT_DIMENSIONS,
        "max_image_side_pixels": SIFT_MAX_IMAGE_SIDE,
        "max_keypoints_per_image": SIFT_MAX_KEYPOINTS,
        "visual_words": VISUAL_WORDS,
        "normalization": "L1",
        "images_without_descriptors": counts.count(0),
        "vocabulary": {
            "algorithm": type(vocabulary).__name__,
            "training_descriptors": sample_count,
            "samples_per_training_image_cap": VOCABULARY_SAMPLES_PER_IMAGE,
            "batch_size": vocabulary.batch_size,
            "n_init": vocabulary.n_init,
            "random_state": RANDOM_SEED,
        },
    }
    feature_seconds = {
        "read_decode_and_extract": round(extraction_seconds, 3),
        "fit_vocabulary": round(vocabulary_seconds, 3),
        "encode_histograms": round(encoding_seconds, 3),
    }
    features = {split: np.stack(histograms) for split, histograms in rows.items()}
    for classifier in classifiers:
        evaluate_classifier(
            classifier,
            features,
            labels,
            dataset=dataset,
            feature_parameters=feature_parameters,
            feature_label="SIFT visual words",
            feature_seconds=feature_seconds,
            output_dir=results_dir / f"{dataset.key}_sift_{classifier}",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="food101", help="Coursework dataset")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Extracted dataset root")
    source.add_argument("--archive", type=Path, help="Dataset .tgz archive")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results", help="Results parent directory")
    parser.add_argument(
        "--classifier", choices=("all", *CLASSIFIERS), default="all", help="Classifier to evaluate (default: all)"
    )
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    try:
        input_path = dataset.resolve_input(args.data_dir, args.archive)
    except FileNotFoundError as error:
        parser.error(str(error))
    classifiers = CLASSIFIERS if args.classifier == "all" else (args.classifier,)
    run_experiment(dataset, input_path, args.results_dir, classifiers)


if __name__ == "__main__":
    main()
