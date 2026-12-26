"""Paired D5 training controls. Only training images and validation images are loaded."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiment.train import BATCH, EPOCHS, SIZES, SPLITS, augment, load, rows, save, views
from src.data import COUNTS, REFINE_SEEDS
from src.deep import normalize_pixels
from src.refine import SCALE, cutmix, network

# (resolution, augmentation). None uses the published 40/28/12 schedule.
ARMS = {
    "full": (None, "new"),
    "fixed128": (128, "new"),
    "fixed160": (160, "new"),
    "fixed192": (192, "new"),
    "previous": (None, "old"),
    "previous128": (128, "old"),
    "plain": (None, "none"),
}
VIEWS = (128, 160, 192, 224)


def alternate(pixels, stats, size, policy):
    """v2 crop/flip/colour ranges on the same 224 cache, or deterministic resizing."""
    x = normalize_pixels(pixels, stats)
    # Keep CUDA random draws aligned with experiment.train.augment across arms.
    r = torch.rand(len(x), 10, device=x.device)
    if policy == "none":
        return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    scale = 0.66 + 0.39 * r[:, :2]
    affine = x.new_zeros(len(x), 2, 3)
    affine[:, 0, 0] = scale[:, 0] * torch.where(r[:, 2] < 0.5, -1.0, 1.0)
    affine[:, 1, 1] = scale[:, 1]
    affine[:, :, 2] = (2 * r[:, 3:5] - 1) * (1.12 - scale)
    grid = F.affine_grid(affine, (len(x), 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    return (0.8 + 0.4 * r[:, 5, None, None, None]) * x + 0.6 * (r[:, 6, None, None, None] - 0.5)


@torch.inference_mode()
def scores(net, images, stats, size):
    net.eval()
    return SCALE * net.fc(views(net, images, stats, size))


def fit(ds, seed, arm, train, val, stats, dest):
    fixed, policy = ARMS[arm]
    x, y = train
    classes = int(y.max()) + 1
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network("D5", classes, "cuda")
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [
        dict(params=[p for p in model.parameters() if (p.ndim > 1) == decay],
             weight_decay=0.035 if decay else 0.0)
        for decay in (True, False)
    ]
    opt = torch.optim.AdamW(groups, fused=True)
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, epochs=EPOCHS, steps_per_epoch=(len(y) + BATCH - 1) // BATCH,
        pct_start=0.1, cycle_momentum=False, div_factor=10, final_div_factor=100,
    )

    def floats(net):
        return [p for p in (*net.parameters(), *net.buffers()) if p.is_floating_point()]

    shadow, current = floats(ema), floats(model)
    best, states, last, history = {}, {}, {}, []
    order = hashlib.sha256()
    start = monotonic()
    for epoch, scheduled in enumerate(SIZES, 1):
        model.train()
        size = fixed or scheduled
        finish = epoch > EPOCHS - 10
        loss_sum = torch.zeros((), device="cuda")
        perm = torch.randperm(len(y), device="cuda")
        order.update(perm.cpu().numpy().tobytes())
        for ids in perm.split(BATCH):
            if policy == "new":
                inputs = augment(x[ids], stats, size, finish)
            else:
                inputs = alternate(x[ids], stats, size, policy)
            inputs = inputs.contiguous(memory_format=torch.channels_last)
            target = F.one_hot(y[ids], classes).float()
            if policy == "old" or (policy == "new" and not finish):
                target = cutmix(inputs, target, rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs) * SCALE
                loss = F.cross_entropy(logits, target, label_smoothing=0.05)
            loss.backward()
            opt.step()
            lr.step()
            loss_sum += loss.detach() * len(ids)
            with torch.no_grad():
                torch._foreach_lerp_(shadow, current, 0.12 if epoch < 5 else 0.03)
        record = dict(epoch=epoch, size=size, loss=loss_sum.item() / len(y))
        for kind, net in (("raw", model), ("ema", ema)):
            # Same validation resolution, independent checkpoint choice, no effect on SGD.
            z = scores(net, val[0], stats, 192)
            correct = int(z.argmax(1).eq(val[1]).sum())
            nll = F.cross_entropy(z, val[1]).item()
            record[kind] = dict(correct=correct, nll=nll)
            if (correct, -nll) > best.get(kind, (-1, -float("inf"))):
                best[kind] = correct, -nll
                states[kind] = (epoch, copy.deepcopy(net.state_dict()))
            if epoch == EPOCHS:
                last[kind + "_last"] = z.cpu().numpy()
        record["seconds"] = round(monotonic() - start, 3)
        history.append(record)
        if epoch % 10 == 0:
            print(ds, arm, seed, epoch, record, flush=True)
    for kind, (_, state) in states.items():
        model.load_state_dict(state)
        for size in VIEWS:
            last[f"{kind}_{size}"] = scores(model, val[0], stats, size).cpu().numpy()
        assert int((last[f"{kind}_192"].argmax(1) == val[1].cpu().numpy()).sum()) == best[kind][0]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "val.npz"
    np.savez_compressed(path, **last)
    save(dest / "run.json", dict(
        dataset=ds, arm=arm, seed=seed, device=torch.cuda.get_device_name(), torch=torch.__version__,
        split_sha256=SPLITS[ds], order_sha256=order.hexdigest(), stats=stats.tolist(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        val_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        selected={k: v[0] for k, v in states.items()}, history=history,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("jobs", nargs="+", help="dataset/arm/seed, in execution order")
    args = parser.parse_args()
    cache = {}
    for job in args.jobs:
        ds, arm, seed = job.split("/")
        assert ds in SPLITS and arm in ARMS and int(seed) in REFINE_SEEDS
        dest = args.out / job
        if (dest / "run.json").exists():
            old = json.loads((dest / "run.json").read_text())
            assert old["code_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            assert old["val_sha256"] == hashlib.sha256((dest / "val.npz").read_bytes()).hexdigest()
            continue
        if ds not in cache:
            classes = sorted({r["label"] for r in rows(ds, "train")})
            train, val = [load(args.data, ds, part, classes) for part in ("train", "val")]
            assert (len(train[0]), len(val[0])) == COUNTS[ds][:2]
            mean, std = cv2.meanStdDev(train[0].cpu().numpy().reshape(-1, 224, 3))
            stats = torch.tensor(np.stack([mean, std]).reshape(2, 3) / 255, device="cuda", dtype=torch.float)
            cache[ds] = train, val, stats
        print("start", job, flush=True)
        fit(ds, int(seed), arm, *cache[ds], dest)
        print("finished", job, flush=True)


if __name__ == "__main__":
    main()
