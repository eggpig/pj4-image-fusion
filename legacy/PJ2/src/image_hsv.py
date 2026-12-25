"""Evaluate classifiers on global HSV histograms."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from features import HSV_BINS, hsv_histogram
from image_classification import CLASSIFIERS, evaluate_classifier
from image_datasets import DATASETS, PROJECT_ROOT, ImageDataset


def run_experiment(
    dataset: ImageDataset, input_path: Path, output_dir: Path | None, classifiers: tuple[str, ...]
) -> None:
    histograms = {"train": [], "test": []}
    labels = {"train": [], "test": []}

    started = perf_counter()
    for record in dataset.images(input_path):
        image = cv2.imdecode(np.frombuffer(record.contents, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {record.image_id}")
        histograms[record.split].append(hsv_histogram(image))
        labels[record.split].append(record.label)
    extraction_seconds = perf_counter() - started
    print(f"Extracted {len(labels['train'])} training and {len(labels['test'])} test features.", flush=True)

    features = {split: np.stack(rows) for split, rows in histograms.items()}
    for classifier in classifiers:
        result_dir = (output_dir or PROJECT_ROOT / "results") / f"{dataset.key}_hsv_{classifier}"
        if output_dir is not None and len(classifiers) == 1:
            result_dir = output_dir
        evaluate_classifier(
            classifier,
            features,
            labels,
            dataset=dataset,
            feature_parameters={"name": "joint HSV histogram", "bins": HSV_BINS, "normalization": "L1"},
            feature_label="HSV histogram",
            feature_seconds={"read_decode_and_extract": round(extraction_seconds, 3)},
            output_dir=result_dir,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="food101", help="Coursework dataset")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Extracted dataset root")
    source.add_argument("--archive", type=Path, help="Dataset .tgz archive")
    parser.add_argument(
        "--classifier", choices=("all", *CLASSIFIERS), default="all", help="Classifier to evaluate (default: all)"
    )
    parser.add_argument("--output-dir", type=Path, help="Results directory (parent directory for all classifiers)")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    try:
        input_path = dataset.resolve_input(args.data_dir, args.archive)
    except FileNotFoundError as error:
        parser.error(str(error))
    classifiers = CLASSIFIERS if args.classifier == "all" else (args.classifier,)
    run_experiment(dataset, input_path, args.output_dir, classifiers)


if __name__ == "__main__":
    main()
