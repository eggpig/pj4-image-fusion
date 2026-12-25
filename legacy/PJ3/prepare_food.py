"""Build Food-101 coursework metadata from the fast.ai Food-101 mirror."""
import argparse
from pathlib import Path

import dataset as ds
import project3 as pj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    source = args.data / "food-101"
    target = args.data / pj.DATASETS["food101"][1]
    classes = ds.read_json(ds.BASE / "food101" / "metrics.json")["class_order"]
    if target.exists():
        ds.check_split(args.data, "food101")
        print("Existing coursework subset verified")
        return
    raw = {}
    for subset, total in (("train", 750), ("test", 250)):
        rows = ds.read_json(source / f"{subset}.json")
        entries = []
        for name in classes:
            paths = rows[name]
            if len(paths) != total:
                raise ValueError(f"Unexpected size of {name} {subset}")
            for item in paths:
                if Path(item).parent.as_posix() != name:
                    raise ValueError(f"Unexpected category for {item}")
                if not (source / "images" / (item + ".jpg")).is_file():
                    raise FileNotFoundError(item)
            entries.extend(paths)
        raw[subset] = entries
    meta = target / "meta"
    meta.mkdir(parents=True)
    (target / "images").symlink_to(Path("..") / "food-101" / "images", target_is_directory=True)
    for key, lines in {"classes": classes, **raw}.items():
        (meta / (key + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    ds.check_split(args.data, "food101")
    print("All Food-101 rows match the archived split")


if __name__ == "__main__":
    main()
