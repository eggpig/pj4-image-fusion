"""Coursework datasets and their official train/test splits."""

import tarfile
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np

from food101 import DEFAULT_ARCHIVE as FOOD101_ARCHIVE
from food101 import EXPECTED_CLASSES, PROJECT_ROOT
from food101 import iter_images as iter_food101

IMAGENETTE_CLASSES = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}
IMAGENETTE_SPLITS = {"train": "train", "val": "test"}
IMAGENETTE_COUNTS = {"train": 9469, "test": 3925}


class ImageRecord(NamedTuple):
    split: str
    image_id: str
    label: str
    contents: bytes


@dataclass(frozen=True)
class ImageDataset:
    key: str
    title: str
    name: str
    archive: Path
    directory: Path
    classes: tuple[str, ...]
    archive_images: Callable[[Path], Iterator[ImageRecord]]

    def resolve_input(
        self, data_dir: Path | None = None, archive: Path | None = None, *, directory_only: bool = False
    ) -> Path:
        if data_dir is not None:
            if not data_dir.is_dir():
                raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
            return data_dir
        if archive is not None:
            if not archive.is_file():
                raise FileNotFoundError(f"Dataset archive does not exist: {archive}")
            return archive

        directories = (PROJECT_ROOT / "data" / self.directory.name, self.directory)
        for directory in directories:
            if directory.is_dir():
                return directory
        if not directory_only:
            for candidate in (self.archive, PROJECT_ROOT.parent / self.archive.name):
                if candidate.is_file():
                    return candidate
        options = "--data-dir" if directory_only else "--data-dir or --archive"
        raise FileNotFoundError(f"Could not find {self.title} data. Set {options} explicitly.")

    def images(self, source: Path) -> Iterator[ImageRecord]:
        if source.is_file():
            yield from self.archive_images(source)
            return
        for split in ("train", "test"):
            paths, labels = split_file_paths(self, source, split)
            for path, label in zip(paths, labels, strict=True):
                filename = path.stem if self.key == "food101" else path.name
                yield ImageRecord(split, f"{path.parent.name}/{filename}", str(label), path.read_bytes())


def food101_images(archive_path: Path) -> Iterator[ImageRecord]:
    for split, image_id, contents in iter_food101(archive_path):
        yield ImageRecord(split, image_id, image_id.split("/", 1)[0], contents)


def imagenette_images(archive_path: Path) -> Iterator[ImageRecord]:
    counts = Counter()
    seen = set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or len(path.parts) != 4
                or path.parts[0] != "imagenette2-320"
                or path.suffix.lower() not in {".jpg", ".jpeg"}
            ):
                continue
            _, folder, class_id, filename = path.parts
            if folder not in IMAGENETTE_SPLITS or class_id not in IMAGENETTE_CLASSES:
                raise ValueError(f"Unexpected Imagenette image path: {path}")
            image_id = f"{class_id}/{filename}"
            if image_id in seen:
                raise ValueError(f"Duplicate Imagenette image: {image_id}")
            seen.add(image_id)
            split = IMAGENETTE_SPLITS[folder]
            label = IMAGENETTE_CLASSES[class_id]
            counts[split, label] += 1
            with archive.extractfile(member) as file:
                yield ImageRecord(split, image_id, label, file.read())

    for split, expected in IMAGENETTE_COUNTS.items():
        class_counts = [counts[split, label] for label in IMAGENETTE_CLASSES.values()]
        if not all(class_counts) or sum(class_counts) != expected:
            raise ValueError(f"Unexpected Imagenette {split} class counts: {class_counts}")


def split_file_paths(dataset: ImageDataset, root: Path, split: str) -> tuple[list[Path], np.ndarray]:
    if dataset.key == "food101":
        ids = (root / "meta" / f"{split}.txt").read_text(encoding="utf-8").split()
        labels = [image_id.split("/")[0] for image_id in ids]
        expected = 750 if split == "train" else 250
        invalid_id = any(
            image_id.count("/") != 1 or "\\" in image_id
            or image_id.partition("/")[2] in {"", ".", ".."}
            for image_id in ids
        )
        if invalid_id or len(set(ids)) != len(ids) or Counter(labels) != dict.fromkeys(dataset.classes, expected):
            raise ValueError(f"Unexpected Food-101 {split} manifest")
        paths = [root / "images" / f"{image_id}.jpg" for image_id in ids]
    else:
        folder = root / ("train" if split == "train" else "val")
        paths, labels = [], []
        for class_id, label in IMAGENETTE_CLASSES.items():
            class_paths = sorted(p for p in (folder / class_id).iterdir()
                                 if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
            if not class_paths:
                raise ValueError(f"No images in {folder / class_id}")
            paths.extend(class_paths)
            labels.extend([label] * len(class_paths))
        if len(paths) != IMAGENETTE_COUNTS[split]:
            raise ValueError(f"Unexpected Imagenette {split} count of {len(paths)}")
    return paths, np.asarray(labels)


DATASETS = {
    "food101": ImageDataset(
        key="food101",
        title="Food-101",
        name="Food-101 coursework subset",
        archive=FOOD101_ARCHIVE,
        directory=PROJECT_ROOT.parent / "PJ2--food_101_dataset" / "food-101-coursework-6classes",
        classes=tuple(sorted(EXPECTED_CLASSES)),
        archive_images=food101_images,
    ),
    "imagenette": ImageDataset(
        key="imagenette",
        title="Imagenette",
        name="Imagenette 320px",
        archive=PROJECT_ROOT / "data" / "archives" / "PJ2--imagenette2-320.tgz",
        directory=PROJECT_ROOT.parent / "PJ2--imagenette2-320" / "imagenette2-320",
        classes=tuple(IMAGENETTE_CLASSES.values()),
        archive_images=imagenette_images,
    ),
}
