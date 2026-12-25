"""Train one model per fusion rule. Replay uses only the cached h and the head."""
import json
import math
import platform
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .models import Classifier

SEED, SIZE, PAD, BATCH = 42, 128, 8, 32


def read_image(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f'Cannot read {path}')
    image = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare(data, device):
    """Keep uint8 RGB images on device. Fit pixel statistics on training rows."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        pixels = np.stack(list(pool.map(read_image, data.paths)))
    mean, std = cv2.meanStdDev(pixels[data.split == 'train'].reshape(-1, SIZE, 3))
    stats = np.stack([mean, std]).reshape(2, 3).astype(np.float32) / 255
    return (torch.from_numpy(pixels).to(device), torch.as_tensor(data.y, device=device),
            torch.from_numpy(stats).to(device))


def normalize_pixels(rgb, stats):
    return ((rgb.float() / 255 - stats[0]) / stats[1]).permute(0, 3, 1, 2)


def batches(images, rows, rng):
    """Reflect the coordinate grid, then crop and flip each sample independently."""
    order = rng.permutation(rows)
    starts = rng.integers(0, 2 * PAD + 1, (len(order), 2, 1))
    grid = np.pad(np.arange(SIZE), PAD, mode='reflect')
    xy = grid[starts + np.arange(SIZE)]
    flip = rng.random(len(order)) < 0.5
    xy[flip, 1] = xy[flip, 1, ::-1]
    indices = torch.as_tensor(order, device=images.device)
    coords = torch.as_tensor(xy, device=images.device)
    for i, pos in zip(indices.split(BATCH), coords.split(BATCH)):
        yield i, images[i[:, None, None], pos[:, 0, :, None], pos[:, 1, None, :]]


@torch.inference_mode()
def validate(model, images, truth, stats):
    model.eval()
    scores = torch.cat([model(normalize_pixels(batch, stats)) for batch in images.split(BATCH)])
    return (scores.argmax(1) == truth).sum().item(), F.cross_entropy(scores, truth).item()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def fit(model, tensors, split, epochs, checkpoint, result, amp):
    images, labels, stats = tensors
    train_rows = np.flatnonzero(split == 'train')
    val = torch.as_tensor(np.flatnonzero(split == 'val'), device=images.device)
    val_images, val_y = images[val], labels[val]
    rng = np.random.default_rng(SEED)
    # Only kernels and the classifier matrix get weight decay.
    groups = [{'params': [p for p in model.parameters() if (p.ndim > 1) == decay],
               'weight_decay': 1e-4 if decay else 0.} for decay in (True, False)]
    optimizer = torch.optim.AdamW(groups, fused=images.is_cuda)
    history, best = [], (-1, -math.inf)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        phase = math.pi * (epoch - 1) / max(epochs - 1, 1)
        lr = 0.0003 + 0.0006 * (1 + math.cos(phase))
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        loss_sum = torch.zeros((), device=images.device)
        correct = torch.zeros((), device=images.device, dtype=torch.long)
        for idx, pixels in batches(images, train_rows, rng):
            y = labels[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                logits = model(normalize_pixels(pixels, stats))
                loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
        n_correct, val_loss = validate(model, val_images, val_y, stats)
        record = dict(epoch=epoch, learning_rate=lr, train_loss=loss_sum.item() / len(train_rows),
                      train_accuracy=correct.item() / len(train_rows), val_loss=val_loss,
                      val_accuracy=n_correct / len(val), seconds=perf_counter() - start)
        history.append(record)
        write_json(result / 'history.json', history)
        print(model.method, json.dumps(record), flush=True)
        if (n_correct, -val_loss) > best:
            best = n_correct, -val_loss
            selected = record
            torch.save(model.state_dict(), checkpoint)
    return selected


@torch.inference_mode()
def export(model, tensors, directory):
    """A and B response maps and h are from the very same forward pass."""
    images, _, stats = tensors
    model.eval()
    collected, logits = {}, []
    start = perf_counter()
    for batch in images.split(BATCH):
        vectors = {}
        logits.append(model(normalize_pixels(batch, stats), vectors))
        for name, value in vectors.items():
            collected.setdefault(name, []).append(value)
    scores = torch.cat(logits).cpu().numpy()
    elapsed = perf_counter() - start
    features = {key: torch.cat(values).cpu().numpy() for key, values in collected.items()}
    np.savez(directory / 'features.npz', row=np.arange(len(images)), **features)
    return scores, elapsed * 1000 / len(images)


def train(data, out, ids, device='auto', epochs=24):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(device)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    tensors = prepare(data, device)
    mean, std = tensors[2].cpu().tolist()
    for method in ids:
        weights = out / 'models' / data.name / 'deep' / method
        features = out / 'features' / data.name / 'deep' / method
        result = out / 'results' / data.name / method
        for directory in (weights, features, result):
            directory.mkdir(exist_ok=True, parents=True)
        torch.manual_seed(SEED)
        model = Classifier(method, len(data.classes)).to(device, memory_format=torch.channels_last)
        checkpoint = weights / 'best.pt'
        config = dict(dataset=data.name, method=method, classes=list(data.classes), seed=SEED,
                      backbone='resnet18', pretrained=False, image_size=SIZE, mean=mean, std=std,
                      padding=PAD, horizontal_flip=0.5, batch_size=BATCH, epochs=epochs,
                      optimizer='AdamW', weight_decay=1e-4, cosine_lr=[0.0015, 0.0003],
                      parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                      hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine(),
                      torch_version=torch.__version__, cuda_version=torch.version.cuda, bf16_amp=amp)
        write_json(result / 'config.json', config)
        start = perf_counter()
        selected = fit(model, tensors, data.split, epochs, checkpoint, result, amp)
        config.update(best_epoch=selected['epoch'], val_accuracy=selected['val_accuracy'],
                      val_loss=selected['val_loss'], train_seconds=perf_counter() - start)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        scores, cost = export(model, tensors, features)
        config.update(inference_ms_per_image=cost)
        write_json(result / 'config.json', config)
        yield method, scores


def cached(out, dataset, ids):
    for method in ids:
        path = out / 'features' / dataset / 'deep' / method / 'features.npz'
        model = out / 'models' / dataset / 'deep' / method / 'best.pt'
        weights = torch.load(model, map_location='cpu', weights_only=True)
        with np.load(path) as vectors:
            h = torch.from_numpy(vectors['h'])
            scores = F.linear(h, weights['fc.weight'], weights['fc.bias'])
        yield method, scores.numpy()
