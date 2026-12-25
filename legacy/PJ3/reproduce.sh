#!/usr/bin/env bash
# Launch inside tmux. Arguments: extracted dataset directory, new result directory.
set -euo pipefail
cd "$(dirname "$0")"
DATA="${1:?Pass an absolute path to the extracted data directory}"
OUT="${2:?Pass a new, absolute output directory}"
if [[ "$DATA" != /* || "$OUT" != /* || -e "$OUT" ]]; then
    echo "Use absolute paths and a new output directory." >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/cnn"
python test_gpu.py --save "$OUT/gpu_parity.json"
for name in imagenette food101; do
    mkdir "$OUT/cnn/$name"
    cp "results/cnn/$name/"{cnn.npz,svm.npz,predictions.csv,split.csv,metrics.json,history.json} "$OUT/cnn/$name/"
    python dataset.py "$name" --data "$DATA" --output "$OUT/cnn"
    python train_gpu.py "$name" --data "$DATA" --output "$OUT/resnet18"
    python verify.py "$name" --data "$DATA" --results "$OUT"
done
python figures.py --results "$OUT"
