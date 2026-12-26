"""Independent image -> feature check. Run from PJ4/ on CUDA with the pinned weights."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from src.transfer import model_for
from torch.nn.functional import normalize


@torch.inference_mode()
def encode(model, batch, dino):
    a = torch.from_numpy(np.stack(batch)).cuda().float() / 255
    mu, sd = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)) if dino else ((0.5,) * 3, (0.5,) * 3)
    a = ((a - a.new_tensor(mu)) / a.new_tensor(sd)).permute(0, 3, 1, 2).bfloat16()
    response = model(torch.cat([a, torch.flip(a, (-1,))]))
    tokens = response.last_hidden_state.float()[:, int(dino) :]
    parts = normalize(tokens.mean(1))
    whole = normalize(response.pooler_output.float())
    views = torch.cat([whole, parts], dim=1).chunk(2)
    return normalize(views[0] + views[1]).half().cpu().numpy()


def check(name, ds, model, args):
    base = args.data / ("food-101" if ds == "food101" else "imagenette2-320")
    if ds == "food101" and not base.exists():
        base = args.data / "food-101-coursework-6classes"
    with open(f"splits/{ds}/split.csv", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    size = 336 if name == "dino" else 224

    def read(i):
        data = np.frombuffer((base / table[i]["path"]).read_bytes(), np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return cv2.resize(bgr[:, :, ::-1], (size, size), interpolation=cv2.INTER_CUBIC)

    rng = np.random.default_rng(1919)
    results = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for part in ("train", "val", "test"):
            ids = rng.permutation([i for i, row in enumerate(table) if row["split"] == part])
            for pos in range(0, len(ids), 64):
                idx = ids[pos : pos + 64]
                results.append((idx, encode(model, list(pool.map(read, idx)), name == "dino")))
            print(ds, name, part, len(ids), flush=True)
    order = np.concatenate([x[0] for x in results])
    assert np.array_equal(np.sort(order), np.arange(len(table)))
    fresh = np.vstack([x[1] for x in results])[np.argsort(order)]
    folder = args.out / ds
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / (name + ".npy"), fresh)
    old = np.load(f"extension/transfer/{ds}/{name}.npz")["x"]
    delta = abs(fresh.astype(float) - old)
    cosine = (normalize(torch.tensor(fresh).float()) * normalize(torch.tensor(old).float())).sum(1)
    print(
        "CHECK",
        ds,
        name,
        old.shape,
        (delta.max(1) == 0).sum(),
        delta.max(),
        cosine.min().item(),
        flush=True,
    )
    np.savez(folder / (name + "_check.npz"), maximum=delta.max(1), cos=cosine.numpy(), order=order)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["dino", "siglip"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    model = model_for(args.name, args.weights)
    for ds in ["food101", "imagenette"]:
        check(args.name, ds, model, args)
