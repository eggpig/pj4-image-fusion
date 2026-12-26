"""Rebuild the course split independently and match only public image metadata."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent


def read(file):
    with open(file, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with open(file, "w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def split(ds):
    rows = read(f"splits/{ds}/split.csv")
    assert (
        rows
        == read(f"legacy/PJ3/results/cnn/{ds}/split.csv")
        == read(f"extension/splits/{ds}/split.csv")
    )
    classes = sorted({r["label"] for r in rows})
    if ds == "food101":
        origin = {}
        for part in ("train", "test"):
            master = json.loads((SRC / f"{part}.json").read_text())
            assert len(master) == 101
            for cls in classes:
                assert len(master[cls]) == (750 if part == "train" else 250)
                for name in master[cls]:
                    key = f"images/{name}.jpg"
                    assert key not in origin
                    origin[key] = (part, cls)
    else:
        source = read(SRC / "noisy_imagenette.csv")
        origin = {
            r["path"]: ("test" if r["is_valid"] == "True" else "train", r["noisy_labels_0"])
            for r in source
        }
        assert len(origin) == len(source) == 13394
    rng = np.random.default_rng(42)
    built = {s: [] for s in ["train", "val", "test"]}
    for c in classes:
        train = sorted(k for k, x in origin.items() if x == ("train", c))
        test = sorted(k for k, x in origin.items() if x == ("test", c))
        ix = rng.permutation(len(train))
        n = round(0.1 * len(train))
        built["train"] += [(train[i], c) for i in sorted(ix[n:])]
        built["val"] += [(train[i], c) for i in sorted(ix[:n])]
        built["test"] += [(p, c) for p in test]
    assert [(s, p, c) for s in built for p, c in built[s]] == [
        (r["split"], r["path"], r["label"]) for r in rows
    ]
    assert len(rows) == len(set(r["path"] for r in rows)) == len(origin)
    print(ds, "split matches source + legacy + extension", len(rows), flush=True)
    return rows


def compare(out):
    desc = read(out / "centered/imagenette_files.csv")
    source = {}
    for folder in ("train_full", "val_12k"):
        for item in read(SRC / (folder + ".csv")):
            key = item["filename"]
            assert key not in source
            source[key] = dict(item, source=folder)
    val = {}
    for line in (SRC / "valprep.txt").read_text().splitlines():
        if line.startswith("mv "):
            _, key, cls = line.split()
            val[cls + key] = True
    assert len(val) == 50000
    official = {r["filename"]: r["original"] for r in read(SRC / "ilsvrc.csv")}
    assert len(official) == len(desc) == 13394
    assert {r["path"].split("/", 1)[1] for r in desc} == set(official)
    assert {k for k in official if official[k] == "val"} == set(official) & set(val)
    print("Caffe train and val checked against every course ID and independent val list")
    matched = []
    for r in desc:
        key = r["path"].split("/", 1)[1]
        item = source.get(key)
        ev = dict(
            split=r["split"],
            path=r["path"],
            fall11_index=item["source"] if item else "",
            ilsvrc_original=official[key],
            ilsvrc_val=int(key in val),
            mean_rgb_abs_diff="",
            aspect_ratio_rel_diff="",
        )
        if item:
            diff = np.mean([abs(float(item["mean_" + ch]) - float(r[ch])) for ch in "rgb"])
            aspect = float(r["w"]) / float(r["h"])
            ratio = float(item["width"]) / float(item["height"])
            ev.update(
                mean_rgb_abs_diff=round(float(diff), 4),
                aspect_ratio_rel_diff=round(abs(aspect / ratio - 1), 6),
            )
        matched.append(ev)
    save(out / "source_ids.csv", matched)
    print(Counter((r["split"], bool(r["fall11_index"]), r["ilsvrc_val"]) for r in matched))
    m = [r for r in matched if r["split"] == "test" and r["fall11_index"]]
    for col in ["mean_rgb_abs_diff", "aspect_ratio_rel_diff"]:
        z = [r[col] for r in m]
        print(col, np.percentile(z, [0, 50, 95, 99, 100]))
    print(
        "mean RGB within 2 and aspect within 1%",
        sum(r["mean_rgb_abs_diff"] < 2 and r["aspect_ratio_rel_diff"] < 0.01 for r in m),
    )
    return matched


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    for ds in ("food101", "imagenette"):
        split(ds)
    if args.out:
        compare(args.out)
