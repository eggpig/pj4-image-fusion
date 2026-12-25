"""One immutable sample order for feature extraction, training and comparisons."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"food101": (4050, 450, 1500), "imagenette": (8522, 947, 3925)}
NAMES = {"food101": ["Sushi", "Tacos", "Takoyaki", "Tiramisu", "Tuna tartare", "Waffles"],
         "imagenette": ["Tench", "English springer", "Cassette player", "Chain saw", "Church",
                        "French horn", "Garbage truck", "Gas pump", "Golf ball", "Parachute"]}
T = "T1 T2 T3 T4 T5 T6 T7".split()
D = "D1 D2 D3 D4 D5".split()
REFINE_SEEDS = [42, 7, 2026]


class Dataset:
    def __init__(self, name, images=None, root=ROOT):
        self.name = name
        folder = root / "splits" / name
        self.index = folder / "split.csv"
        with self.index.open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.split = np.array([r["split"] for r in rows])
        self.rel = [r["path"] for r in rows]
        self.classes = sorted(set(r["label"] for r in rows))
        self.y = np.array([self.classes.index(r["label"]) for r in rows], dtype=np.int64)
        expected = np.repeat(["train", "val", "test"], COUNTS[name])
        if not np.array_equal(self.split, expected) or len(set(self.rel)) != len(expected):
            raise ValueError(f"{name}: invalid split or duplicate path")
        for r in rows:
            path = Path(r["path"])
            if path.parent.name != r["label"] or ".." in path.parts or path.is_absolute():
                raise ValueError(r)
            if name == "imagenette" and (path.parts[0] == "val") != (r["split"] == "test"):
                raise ValueError(r)
        if images is not None:
            base = images / ("imagenette2-320" if name == "imagenette" else "food-101-coursework-6classes")
            if name == "food101" and not base.exists():
                base = images / "food-101"
            self.paths = [base / p for p in self.rel]
            for path in self.paths:
                if not path.is_file():
                    raise FileNotFoundError(path)

    def write_index(self, out):
        dest = out / "splits" / self.name
        dest.mkdir(exist_ok=True, parents=True)
        source = self.index
        if source.resolve() != (dest / source.name).resolve():
            (dest / source.name).write_bytes(source.read_bytes())
        index = dict(enumerate(zip(self.classes, NAMES[self.name])))
        (dest / "classes.json").write_text(json.dumps(index, indent=2) + "\n")
