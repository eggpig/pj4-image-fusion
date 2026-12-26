"""Stream both public Fall 2011 metadata partitions. Keep only the ten synsets."""

import csv
import sys
from hashlib import sha256

COMMIT = "f1411f14ccf3f729727df46ba813efb783a7d616"
SHA = {
    "train_full": "44a91d3e2f198115be6fa51da169783d14da18aeae4ea91eb6ceb8797594c0ae",
    "val_12k": "2ab2cb6d5ce393868b93fd78fc390b73cfb47f9260ebbc1fabbba5e50b5fd8a7",
}
if __name__ == "__main__":
    source = sys.argv[1]
    with open(sys.argv[2], encoding="utf-8-sig") as fp:
        targets = {row["label"].encode() for row in csv.DictReader(fp)}
    h = sha256()
    rows = hits = 0
    with open(source + ".csv", "wb") as out:
        for line in sys.stdin.buffer:
            h.update(line)
            if line[:9] in targets or not rows:
                out.write(line)
                hits += 1
            rows += 1
            if (rows % 2000000) == 0:
                print(source, rows, flush=True)
    print(source, rows - 1, hits - 1, h.hexdigest(), flush=True)
    assert h.hexdigest() == SHA[source]
