"""Match Caffe's ILSVRC image lists. Never extract or load the archive's model objects."""

import csv
import hashlib
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
archive = HERE / "caffe.tgz"
with archive.open("rb") as f:
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1 << 18), b""):
        h.update(block)
    assert h.hexdigest() == "e35c0c1994a21f7d8ed49d01881ce17ab766743d3b0372cdc0183ff4d0dfc491"
with open(sys.argv[1], encoding="utf-8-sig") as f:
    classes = {r["label"] for r in csv.DictReader(f)}
with tarfile.open(archive, "r:gz") as z, (HERE / "ilsvrc.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "original"])
    labels = z.extractfile("synsets.txt").read().decode().splitlines()
    assert len(labels) == 1000
    for part, n in [("train", 1281167), ("val", 50000)]:
        hits = 0
        for i, line in enumerate(z.extractfile(part + ".txt"), 1):
            name, index = line.decode().split()
            cls = labels[int(index)]
            if cls in classes:
                key = name if part == "train" else cls + "/" + name
                assert key.split("/")[0] == cls
                writer.writerow([key, part])
                hits += 1
        assert i == n
        print(part, i, hits)
