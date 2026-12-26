"""Train D5 on the original train rows, with validation-only checkpoint selection."""

import argparse
import copy
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.data import COUNTS, REFINE_SEEDS
from src.deep import normalize_pixels
from src.refine import SCALE, cutmix, network

SPLITS = {
    "food101": "aaa8677031ed381615aa42d1849e2c87a30adaba0fdbea074e66cec06dc6a749",
    "imagenette": "4bd23943768b1dbaca96ea6fd89c0804a7bbc7de3c682c03f241e6cddf7a4727",
}
BATCH = 96
STAGES = [(40, 128), (28, 160), (12, 192)]
EPOCHS = sum(length for length, _ in STAGES)
SIZES = [size for length, size in STAGES for _ in range(length)]
ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def rows(ds, split):
    file = ROOT / "splits" / ds / "split.csv"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == SPLITS[ds]
    with file.open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load(data, ds, part, classes, size=224):
    records = rows(ds, part)
    folder = data / ("imagenette2-320" if ds == "imagenette" else "food-101")
    if ds == "food101" and not folder.is_dir():
        folder = data / "food-101-coursework-6classes"

    def decode(row):
        im = cv2.imread(str(folder / row["path"]))
        return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        images = np.stack(list(pool.map(decode, records)))
    labels = torch.tensor([classes.index(r["label"]) for r in records], device="cuda")
    return torch.from_numpy(images).cuda(), labels


def augment(pixels, stats, size, finish):
    """Crop from 224px, rotate and reflect in one sampling pass. Ease augmentation at the end."""
    x = normalize_pixels(pixels, stats)
    n = len(x)
    r = torch.rand(n, 10, device=x.device)
    w = (0.76 if finish else 0.55) + (0.26 if finish else 0.49) * r[:, 0]
    h = w * (0.87 + 0.26 * r[:, 1])
    theta = (r[:, 2] - 0.5) * (0.16 if finish else 0.40)
    c, s = theta.cos(), theta.sin()
    a = w * torch.where(r[:, 3] < 0.5, 1.0, -1.0)
    mat = torch.stack(
        (c * a, -s * h, (1.08 - w) * (2 * r[:, 4] - 1), s * a, c * h, (1.08 - h) * (2 * r[:, 5] - 1)),
        dim=1,
    )
    grid = F.affine_grid(mat.view(n, 2, 3), (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    jitter = (r[:, 6:, None, None] - 0.5) * (0.35 if finish else 0.65)
    x = x + jitter[:, :1] * (x - x.mean(1, keepdim=True))
    return x * (1 + jitter[:, 1:2]) + jitter[:, 2:3] + jitter[:, 3:4] * x.mean((2, 3), keepdim=True)


@torch.no_grad()
def views(model, pixels, stats, size, crop=1.0):
    """Return mean features for the whole image and its horizontal reflection."""
    parts = []
    for batch in pixels.split(96):
        x = normalize_pixels(batch, stats)
        m = round((1 - crop) * x.size(2) / 2)
        if m:
            x = x[:, :, m:-m, m:-m]
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        out = {}
        model(torch.cat((x, x.flip(3))).contiguous(memory_format=torch.channels_last), out)
        a, b = out["h"].chunk(2)
        parts.append((a + b) * 0.5)
    return torch.cat(parts)


def fit(ds, seed, train, val, stats, dest):
    dest.mkdir(exist_ok=False, parents=True)
    x, y = train
    classes = len(torch.unique(y))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network("D5", classes, "cuda")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [
        {
            "params": [p for p in model.parameters() if (p.ndim > 1) == decay],
            "weight_decay": 0.035 if decay else 0.0,
        }
        for decay in (True, False)
    ]
    opt = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.003,
        epochs=EPOCHS,
        steps_per_epoch=(len(y) + BATCH - 1) // BATCH,
        pct_start=0.10,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=100,
    )
    params = lambda mod: [p for p in (*mod.parameters(), *mod.buffers()) if p.is_floating_point()]
    shadow, current = params(ema), params(model)
    start = monotonic()
    best = (-1, -float("inf"))
    history = []
    for epoch, size in enumerate(SIZES, 1):
        finish = epoch > EPOCHS - 10
        loss_sum = torch.zeros((), device="cuda")
        for ids in torch.randperm(len(y), device="cuda").split(BATCH):
            inputs = augment(x[ids], stats, size, finish).contiguous(memory_format=torch.channels_last)
            target = F.one_hot(y[ids], classes).float()
            if not finish:
                target = cutmix(inputs, target, rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs) * SCALE
                loss = F.cross_entropy(logits, target, label_smoothing=0.05)
            loss.backward()
            opt.step()
            schedule.step()
            loss_sum += loss.detach() * len(ids)
            with torch.no_grad():
                torch._foreach_lerp_(shadow, current, 0.12 if epoch < 5 else 0.03)
        with torch.no_grad():
            logits = ema.fc(views(ema, val[0], stats, size)) * SCALE
            correct = int(logits.argmax(1).eq(val[1]).sum())
            nll = F.cross_entropy(logits, val[1]).item()
        row = dict(
            epoch=epoch,
            size=size,
            loss=loss_sum.item() / len(y),
            correct=correct,
            nll=nll,
            seconds=round(monotonic() - start, 2),
        )
        history.append(row)
        if (correct, -nll) > best:
            best = (correct, -nll)
            chosen = epoch
            torch.save(ema.state_dict(), dest / "best.pt")
        print(ds, seed, row, "best", chosen, flush=True)
        save(
            dest / "history.json",
            dict(
                dataset=ds,
                seed=seed,
                stats=stats.tolist(),
                selected=chosen,
                split_sha256=SPLITS[ds],
                history=history,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLITS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=REFINE_SEEDS)
    args = parser.parse_args()
    ds = args.dataset
    classes = sorted({r["label"] for r in rows(ds, "train")})
    train, val = [load(args.data, ds, part, classes) for part in ("train", "val")]
    assert (len(train[0]), len(val[0])) == COUNTS[ds][:2]
    mean, std = cv2.meanStdDev(train[0].cpu().numpy().reshape(-1, 224, 3))
    stats = torch.tensor(np.stack([mean, std]).reshape(2, 3) / 255, device="cuda", dtype=torch.float)
    print(ds, len(train[0]), len(val[0]), "training only", stats.tolist(), flush=True)
    for seed in args.seeds:
        fit(ds, seed, train, val, stats, args.out / ds / str(seed))


if __name__ == "__main__":
    main()
