"""Read the provided Food-101 coursework archive and its official splits."""

import tarfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "archives" / "PJ2--food_101_dataset.tgz"
DATASET_ROOT = "food-101-coursework-6classes"
SPLIT_MANIFESTS = {
    f"{DATASET_ROOT}/meta/train.txt": "train",
    f"{DATASET_ROOT}/meta/test.txt": "test",
}
EXPECTED_CLASSES = {"sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles"}


def read_splits(archive_path: Path) -> dict[str, str]:
    manifests = {}
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if member.name in SPLIT_MANIFESTS and member.isfile():
                with archive.extractfile(member) as file:
                    manifests[member.name] = file.read().decode("utf-8").splitlines()
                if len(manifests) == len(SPLIT_MANIFESTS):
                    break

    missing = SPLIT_MANIFESTS.keys() - manifests.keys()
    if missing:
        raise ValueError(f"Missing Food-101 split manifests: {sorted(missing)}")

    splits = {}
    for manifest, split in SPLIT_MANIFESTS.items():
        counts = dict.fromkeys(EXPECTED_CLASSES, 0)
        for line in manifests[manifest]:
            image_id = line.strip()
            if not image_id:
                continue
            category, separator, filename = image_id.partition("/")
            if category not in counts or not separator or not filename or "/" in filename:
                raise ValueError(f"Invalid image ID in {manifest}: {image_id}")
            if image_id in splits:
                raise ValueError(f"Duplicate image ID in Food-101 splits: {image_id}")
            splits[image_id] = split
            counts[category] += 1
        expected_count = 750 if split == "train" else 250
        if any(count != expected_count for count in counts.values()):
            raise ValueError(f"Unexpected Food-101 {split} class counts: {counts}")
    return splits


def iter_images(archive_path: Path) -> Iterator[tuple[str, str, bytes]]:
    """Yield the official split, image ID, and JPEG contents for each image."""
    splits = read_splits(archive_path)
    seen = set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.parts[:2] != (DATASET_ROOT, "images"):
                continue
            if path.suffix.lower() != ".jpg":
                continue
            image_id = PurePosixPath(*path.parts[2:]).with_suffix("").as_posix()
            if image_id not in splits:
                continue
            if image_id in seen:
                raise ValueError(f"Duplicate image in Food-101 archive: {image_id}")
            seen.add(image_id)
            with archive.extractfile(member) as file:
                yield splits[image_id], image_id, file.read()

    missing = splits.keys() - seen
    if missing:
        raise ValueError(f"Food-101 archive is missing {len(missing)} listed images: {min(missing)}")
