"""Controlled dense-grid ResNet-18 runs, without external data or pretrained weights."""
import argparse
import copy
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import deep
from .data import COUNTS, REFINE_SEEDS, Dataset
from .evaluate import save_metrics
from .models import Classifier

BATCH, EPOCHS, SCALE = 64, 40, 6.0


def network(rule, classes, device):
    model = Classifier(rule, classes)
    model.body[3] = torch.nn.Identity()  # 16×16 layer3 instead of 8×8 on 128px inputs
    return model.to(device, memory_format=torch.channels_last)


def augment(images, stats):
    """Independent resized crops, reflection, horizontal flip, brightness and contrast."""
    x = deep.normalize_pixels(images, stats)
    n = len(x)
    r = torch.rand(n, 7, device=x.device)
    scale = .66 + .39 * r[:, :2]
    affine = x.new_zeros(n, 2, 3)
    affine[:, 0, 0] = scale[:, 0] * torch.where(r[:, 2] < .5, -1., 1.)
    affine[:, 1, 1] = scale[:, 1]
    affine[:, :, 2] = (2 * r[:, 3:5] - 1) * (1.12 - scale)
    grid = F.affine_grid(affine, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    return ((.8 + .4 * r[:, 5, None, None, None]) * x + .6 * (r[:, 6, None, None, None] - .5))


def cutmix(x, labels, rng):
    if rng.random() < .35:
        h = x.shape[-1]
        size = int(rng.uniform(.25, .7) * h)
        i, j = rng.integers(0, h - size + 1, 2)
        region = x[:, :, i:i + size, j:j + size]
        region.copy_(region.roll(1, dims=0))
        labels = torch.lerp(labels, labels.roll(1, dims=0), (size / h) ** 2)
    return labels


@torch.no_grad()
def predict(model, pixels, stats):
    """Average the features of an image and its horizontal reflection."""
    vectors = []
    for batch in pixels.split(128):
        x = deep.normalize_pixels(batch, stats)
        left, right = {}, {}
        model(x, left)
        model(x.flip(3), right)
        vectors.append((left['h'] + right['h']) * .5)
    h = torch.cat(vectors)
    return model.fc(h) * SCALE, h


def run(data, inputs, out, rule, seed):
    tag = f"{rule}_s{seed}"
    folder = out / "models" / data.name / tag
    folder.mkdir(exist_ok=False, parents=True)
    pixels, target, stats = inputs
    n, v, _ = COUNTS[data.name]
    classes = len(data.classes)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(rule, classes, pixels.device)
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    groups = [{"params": [p for p in model.parameters() if (p.ndim > 1) == decay],
               "weight_decay": .03 if decay else 0.} for decay in (True, False)]
    optimizer = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=.003, epochs=EPOCHS, steps_per_epoch=math.ceil(n / BATCH),
        pct_start=.1, cycle_momentum=False, div_factor=10, final_div_factor=10)
    best, history = (-1, -math.inf), []
    begin = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        loss_sum = pixels.new_zeros((), dtype=torch.float32)
        for idx in torch.randperm(n, device=pixels.device).split(BATCH):
            x = augment(pixels[idx], stats)
            y = cutmix(x, F.one_hot(target[idx], classes).float(), rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last)) * SCALE
                loss = F.cross_entropy(logits, y, label_smoothing=.06)
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach() * len(idx)
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()), list(model.parameters()), .12 if epoch < 4 else .025)
                for a, b in zip(teacher.buffers(), model.buffers()):
                    if a.is_floating_point():
                        a.lerp_(b, .12 if epoch < 4 else .025)
        scores, _ = predict(teacher, pixels[n:n+v], stats)
        correct = int((scores.argmax(1) == target[n:n+v]).sum())
        val_loss = float(F.cross_entropy(scores, target[n:n+v]))
        row = dict(epoch=epoch, loss=float(loss_sum) / n, val_accuracy=correct/v,
                   val_loss=val_loss, seconds=perf_counter() - begin)
        history.append(row)
        print(data.name, tag, row, flush=True)
        if (correct, -val_loss) > best:
            best, chosen = (correct, -val_loss), epoch
            torch.save(teacher.state_dict(), folder / "best.pt")
    teacher.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    scores, h = predict(teacher, pixels, stats)
    np.savez(folder / "features.npz", h=h.cpu().numpy(), row=np.arange(len(h)))
    deep.write_json(folder / "training.json", dict(rule=rule, seed=seed, scale=SCALE, epochs=EPOCHS,
                    batch=BATCH, stats=stats.tolist(), selected=chosen, history=history))
    save_metrics(data, out, tag, scores.cpu().numpy())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--datasets", choices=COUNTS, nargs="+", default=list(COUNTS))
    cli.add_argument("--rules", nargs="+", choices=["D1", "D5"], default=["D5", "D1"])
    cli.add_argument("--seeds", type=int, nargs="+", default=REFINE_SEEDS)
    args = cli.parse_args()
    for name in args.datasets:
        data = Dataset(name, args.data)
        data.write_index(args.out)
        inputs = deep.prepare(data, torch.device("cuda"))
        for rule in args.rules:
            for seed in args.seeds:
                run(data, inputs, args.out, rule, seed)
