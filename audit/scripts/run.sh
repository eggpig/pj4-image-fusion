#!/usr/bin/env bash
# Run from the unpacked PJ4 v2.0 directory on a CUDA server.
set -euo pipefail
: "${DATA:?Point DATA to the parent of food-101 and imagenette2-320}"
OUT=${OUT:-"$PWD/runs/audit"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$OUT/huggingface}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
S="$OUT/scripts"
mkdir -p "$S"
cp "$(dirname "$0")"/*.py "$S/"
INDEX="$PWD/splits/imagenette/split.csv"
(
    cd "$S"
    curl -fsSL --range 0-1048575 https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz -o food.part
    python - <<'PY'
from pathlib import Path
import tarfile
with tarfile.open('food.part','r|gz') as f:
    for item in f:
        if item.name in ('food-101/train.json', 'food-101/test.json'):
            Path(item.name.split('/')[-1]).write_bytes(f.extractfile(item).read())
        if item.name=='food-101/images': break
PY
    curl -fsSL https://raw.githubusercontent.com/fastai/imagenette/master/noisy_imagenette.csv -o noisy_imagenette.csv
    curl -fsSL https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh -o valprep.txt
    sha256sum -c <<'SUMS'
203df9e8f6935a97929356a5353d046708d26f01bbd2797a224f49371c2947f5  train.json
4c8977721ce1efe10085ef1be227dc39c4c374b578d6f08614253e46f0750594  test.json
e4e5f1ab4dc5556a0d11a39c8f173b3c8d37950eee5cee41fadaf6cfea4cb37a  noisy_imagenette.csv
dc5a6a8ac37f33adfb6e949b7b2fa42fd84600f38c58089e60a674f2a289d67d  valprep.txt
SUMS
    curl -fsSL http://dl.caffe.berkeleyvision.org/caffe_ilsvrc12.tar.gz -o caffe.tgz
    python ilsvrc.py "$INDEX"
    commit=$(python -c 'from index22 import COMMIT; print(COMMIT)')
    for name in train_full val_12k; do
        curl -fsSL "https://huggingface.co/datasets/rwightman/imagenet-12k-metadata/resolve/$commit/$name.csv" |
            python index22.py "$name" "$INDEX"
    done
)
python "$S/pairs.py" --data "$DATA" --out "$OUT/centered"
python "$S/align.py" --data "$DATA" --out "$OUT"
python "$S/source_check.py" --out "$OUT" | tee "$OUT/source.log"
python "$S/sensitivity.py" --out "$OUT" | tee "$OUT/sensitivity.log"
python "$S/course.py" --data "$DATA" --out "$OUT"
args=(--data "$DATA" --out "$OUT")
if [[ -n "${WEIGHTS:-}" ]]; then args+=(--weights "$WEIGHTS"); fi
for model in dino siglip; do
    python "$S/blind.py" "$model" "${args[@]}"
    python "$S/replay.py" --check "$model" "${args[@]}"
done
python "$S/replay.py" "${args[@]}"
python "$S/prune.py" --out "$OUT"
