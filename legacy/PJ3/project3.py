"""Train a five-layer CNN or a ResNet-18 and a linear SVM on the learned features."""

import argparse
import csv
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


SEED = 42
IMAGE_SIZE = 64
CHANNELS = (3, 16, 32, 48, 64, 96)
STRIDES = (2, 2, 2, 2, 1)
DATASETS = {
    "food101": ("PJ2--food_101_dataset.tgz", "food-101-coursework-6classes"),
    "imagenette": ("PJ2--imagenette2-320.tgz", "imagenette2-320"),
}
IMAGENETTE = (
    "n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
    "n03394916", "n03417042", "n03425413", "n03445777", "n03888257",
)


def get_split(root, dataset):
    if dataset == "food101":
        names = sorted((root / "meta/classes.txt").read_text().split())
        origin = {}
        for subset in ("train", "test"):
            entries = (root / "meta" / (subset + ".txt")).read_text().split()
            origin[subset] = [f"images/{name}.jpg" for name in entries]
    else:
        names = list(IMAGENETTE)
        origin = {}
        for subset, folder in (("train", "train"), ("test", "val")):
            origin[subset] = [
                path.relative_to(root).as_posix()
                for name in names
                for path in sorted((root / folder / name).iterdir())
                if path.suffix.lower() == ".jpeg"
            ]

    rng = np.random.default_rng(SEED)
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(names):
        pool = sorted(path for path in origin["train"] if path.split("/")[-2] == name)
        test = sorted(path for path in origin["test"] if path.split("/")[-2] == name)
        if len(pool) < 2 or not test:
            raise ValueError(f"Missing images for class {name}")
        order = rng.permutation(len(pool))
        n_val = max(1, round(len(pool) * 0.1))
        splits["train"].extend((pool[i], label) for i in sorted(order[n_val:]))
        splits["val"].extend((pool[i], label) for i in sorted(order[:n_val]))
        splits["test"].extend((path, label) for path in test)
    used = [path for rows in splits.values() for path, _ in rows]
    if len(set(used)) != len(used) or len(used) != sum(map(len, origin.values())):
        raise ValueError("Split contains duplicate files or unknown classes")
    expected = (4500, 1500) if dataset == "food101" else (9469, 3925)
    if tuple(map(len, origin.values())) != expected:
        raise ValueError(f"Expected course counts {expected}")
    return names, splits


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(
        cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    )


def materialize_split(root, splits):
    data = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for subset, rows in splits.items():
            images = np.stack(list(pool.map(read_image, (root / path for path, _ in rows))))
            data[subset] = images, np.array([label for _, label in rows])
    return data


class ConvBlock:
    def __init__(self, rng, channels_in, channels_out, stride):
        fan_in = 3 * 3 * channels_in
        self.w = rng.standard_normal((fan_in, channels_out), dtype=np.float32)
        self.w *= np.sqrt(2 / fan_in)
        self.scale = np.ones(channels_out, dtype=np.float32)
        self.bias = np.zeros(channels_out, dtype=np.float32)
        self.mean = np.zeros_like(self.bias)
        self.var = np.ones_like(self.bias)
        self.stride = stride

    def forward(self, x, training):
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        windows = windows[:, ::self.stride, ::self.stride]
        shape = windows.shape[:3]
        # Flatten the receptive fields so one matrix product applies all filters.
        columns = np.ascontiguousarray(windows).reshape(-1, self.w.shape[0])
        values = columns @ self.w
        if training:
            mean = values.mean(axis=0)
            var = values.var(axis=0)
            self.mean = 0.9 * self.mean + 0.1 * mean
            self.var = 0.9 * self.var + 0.1 * var
        else:
            mean, var = self.mean, self.var
        inv_std = 1 / np.sqrt(var + 1e-5)
        norm = (values - mean) * inv_std
        output = np.maximum(norm * self.scale + self.bias, 0)
        if training:
            self.cache = columns, x.shape, norm, inv_std, output > 0
        return output.reshape(*shape, -1)

    def backward(self, grad, need_input):
        columns, input_shape, norm, inv_std, mask = self.cache
        flat = grad.reshape(mask.shape) * mask
        grad_scale = (flat * norm).sum(axis=0)
        grad_bias = flat.sum(axis=0)
        # The batch mean and variance both depend on every activation in the channel.
        grad_norm = flat - flat.mean(axis=0) - norm * (flat * norm).mean(axis=0)
        grad_values = grad_norm * (inv_std * self.scale)
        grad_w = columns.T @ grad_values
        if not need_input:
            return None, (grad_w, grad_scale, grad_bias)

        n, h, w, channels = input_shape
        oh, ow = grad.shape[1:3]
        patches = (grad_values @ self.w.T).reshape(n, oh, ow, channels, 3, 3)
        padded = np.zeros((n, h + 2, w + 2, channels), dtype=np.float32)
        stride = self.stride
        for y in range(3):
            for x in range(3):
                padded[:, y:y + oh * stride:stride, x:x + ow * stride:stride] += patches[..., y, x]
        return padded[:, 1:-1, 1:-1], (grad_w, grad_scale, grad_bias)


class CNN:
    def __init__(self, rng, classes):
        self.blocks = [
            ConvBlock(rng, channels_in, channels_out, stride)
            for channels_in, channels_out, stride in zip(CHANNELS, CHANNELS[1:], STRIDES)
        ]
        width = 4 * CHANNELS[-1]
        self.w = rng.standard_normal((width, classes), dtype=np.float32) * np.sqrt(1 / width)
        self.bias = np.zeros(classes, dtype=np.float32)

    def forward(self, images, training=False):
        x = images
        for block in self.blocks:
            x = block.forward(x, training)
        regions = x.reshape(len(x), 2, 2, 2, 2, CHANNELS[-1])
        features = regions.mean(axis=(2, 4)).reshape(len(x), -1)
        if training:
            self.features = features
        return features @ self.w + self.bias, features

    def backward(self, grad):
        feature_grad = (grad @ self.w.T).reshape(len(grad), 2, 2, CHANNELS[-1])
        spatial_grad = feature_grad.repeat(2, axis=1).repeat(2, axis=2) / 4
        params = [(self.w, self.features.T @ grad, True), (self.bias, grad.sum(0), False)]
        for index in reversed(range(len(self.blocks))):
            block = self.blocks[index]
            spatial_grad, (dw, ds, db) = block.backward(spatial_grad, index > 0)
            params.extend([(block.w, dw, True), (block.scale, ds, False), (block.bias, db, False)])
        return params

    def state(self):
        arrays = {"head_w": self.w, "head_bias": self.bias}
        for index, block in enumerate(self.blocks):
            for key in ("w", "scale", "bias", "mean", "var"):
                arrays[f"block{index}_{key}"] = getattr(block, key)
        return arrays

    def load(self, path):
        with np.load(path) as checkpoint:
            for name, array in self.state().items():
                array[...] = checkpoint[name]


def relu(x):
    return np.maximum(x, 0)


class Conv2d:
    """Plain 2-D convolution (stride/padding), no normalisation or activation."""

    def __init__(self, rng, channels_in, channels_out, kernel, stride=1, padding=0):
        fan_in = kernel * kernel * channels_in
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        self.w = rng.standard_normal((fan_in, channels_out), dtype=np.float32)
        self.w *= np.sqrt(2 / fan_in)
        self.bias = np.zeros(channels_out, dtype=np.float32)

    def forward(self, x, training):
        if self.padding:
            x = np.pad(x, ((0, 0), (self.padding, self.padding),
                           (self.padding, self.padding), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(
            x, (self.kernel, self.kernel), axis=(1, 2)
        )[:, ::self.stride, ::self.stride]
        shape = windows.shape[:3]
        columns = np.ascontiguousarray(windows).reshape(-1, self.w.shape[0])
        output = (columns @ self.w + self.bias).reshape(*shape, -1)
        if training:
            self.cache = (columns, x.shape, shape)
        return output

    def backward(self, grad):
        columns, padded_shape, out_shape = self.cache
        n, oh, ow, channels_out = grad.shape
        flat = grad.reshape(-1, channels_out)
        grad_w = columns.T @ flat
        grad_bias = flat.sum(axis=0)
        channels_in = self.w.shape[0] // (self.kernel * self.kernel)
        patches = (flat @ self.w.T).reshape(
            n, oh, ow, channels_in, self.kernel, self.kernel)
        padded = np.zeros(padded_shape, dtype=np.float32)
        for y in range(self.kernel):
            for x in range(self.kernel):
                padded[:, y:y + oh * self.stride:self.stride,
                       x:x + ow * self.stride:self.stride] += patches[..., y, x]
        if self.padding:
            p = self.padding
            padded = padded[:, p:-p, p:-p]
        return padded, (grad_w, grad_bias)


class BatchNorm2d:
    """Batch normalisation with per-channel scale/bias and running statistics."""

    def __init__(self, channels):
        self.scale = np.ones(channels, dtype=np.float32)
        self.bias = np.zeros(channels, dtype=np.float32)
        self.mean = np.zeros(channels, dtype=np.float32)
        self.var = np.ones(channels, dtype=np.float32)

    def forward(self, x, training):
        if training:
            mean = x.mean(axis=(0, 1, 2))
            var = x.var(axis=(0, 1, 2))
            self.mean = 0.9 * self.mean + 0.1 * mean
            self.var = 0.9 * self.var + 0.1 * var
        else:
            mean, var = self.mean, self.var
        inv_std = 1 / np.sqrt(var + 1e-5)
        norm = (x - mean) * inv_std
        output = norm * self.scale + self.bias
        if training:
            self.cache = (norm, inv_std)
        return output

    def backward(self, grad):
        norm, inv_std = self.cache
        grad_scale = (grad * norm).sum(axis=(0, 1, 2))
        grad_bias = grad.sum(axis=(0, 1, 2))
        centered = grad - grad.mean(axis=(0, 1, 2)) - norm * (grad * norm).mean(axis=(0, 1, 2))
        grad_x = centered * (inv_std * self.scale)
        return grad_x, (grad_scale, grad_bias)


class MaxPool2d:
    """Fixed 2-D max pooling with argmax routing for the backward pass."""

    def __init__(self, kernel, stride, padding):
        self.kernel = kernel
        self.stride = stride
        self.padding = padding

    def forward(self, x, training):
        if self.padding:
            x = np.pad(x, ((0, 0), (self.padding, self.padding),
                           (self.padding, self.padding), (0, 0)), constant_values=-np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(
            x, (self.kernel, self.kernel), axis=(1, 2)
        )[:, ::self.stride, ::self.stride]
        output = windows.max(axis=(4, 5))
        if training:
            self.cache = (windows == output[..., None, None], x.shape)
        return output

    def backward(self, grad):
        mask, padded_shape = self.cache
        n, oh, ow, channels = grad.shape
        padded = np.zeros(padded_shape, dtype=np.float32)
        contrib = mask * grad[..., None, None]
        for y in range(self.kernel):
            for x in range(self.kernel):
                padded[:, y:y + oh * self.stride:self.stride,
                       x:x + ow * self.stride:self.stride] += contrib[..., y, x]
        if self.padding:
            p = self.padding
            padded = padded[:, p:-p, p:-p]
        return padded


class BasicBlock:
    """Residual block: conv-bn-relu -> conv-bn -> (+shortcut) -> relu."""

    def __init__(self, rng, channels_in, channels_out, stride):
        self.conv1 = Conv2d(rng, channels_in, channels_out, 3, stride, 1)
        self.bn1 = BatchNorm2d(channels_out)
        self.conv2 = Conv2d(rng, channels_out, channels_out, 3, 1, 1)
        self.bn2 = BatchNorm2d(channels_out)
        self.shortcut = None
        if stride != 1 or channels_in != channels_out:
            self.shortcut = Conv2d(rng, channels_in, channels_out, 1, stride, 0)
            self.shortcut_bn = BatchNorm2d(channels_out)

    def forward(self, x, training):
        identity = x
        out = self.bn1.forward(self.conv1.forward(x, training), training)
        if training:
            self.mask1 = out > 0
        out = relu(out)
        out = self.bn2.forward(self.conv2.forward(out, training), training)
        if self.shortcut is not None:
            identity = self.shortcut_bn.forward(self.shortcut.forward(x, training), training)
        added = out + identity
        if training:
            self.mask2 = added > 0
        return relu(added)

    def backward(self, grad):
        params = []
        grad_added = grad * self.mask2
        grad_bn2_out, (d_bn2_scale, d_bn2_bias) = self.bn2.backward(grad_added)
        params.append((self.bn2.scale, d_bn2_scale, False))
        params.append((self.bn2.bias, d_bn2_bias, False))
        grad_relu1, (d_conv2_w, d_conv2_bias) = self.conv2.backward(grad_bn2_out)
        params.append((self.conv2.w, d_conv2_w, True))
        params.append((self.conv2.bias, d_conv2_bias, False))
        grad_bn1_out, (d_bn1_scale, d_bn1_bias) = self.bn1.backward(grad_relu1 * self.mask1)
        params.append((self.bn1.scale, d_bn1_scale, False))
        params.append((self.bn1.bias, d_bn1_bias, False))
        grad_x, (d_conv1_w, d_conv1_bias) = self.conv1.backward(grad_bn1_out)
        params.append((self.conv1.w, d_conv1_w, True))
        params.append((self.conv1.bias, d_conv1_bias, False))
        if self.shortcut is not None:
            grad_sc_bn_out, (d_sc_scale, d_sc_bias) = self.shortcut_bn.backward(grad_added)
            params.append((self.shortcut_bn.scale, d_sc_scale, False))
            params.append((self.shortcut_bn.bias, d_sc_bias, False))
            grad_sc_x, (d_sc_w, d_sc_bias) = self.shortcut.backward(grad_sc_bn_out)
            params.append((self.shortcut.w, d_sc_w, True))
            params.append((self.shortcut.bias, d_sc_bias, False))
            grad_x = grad_x + grad_sc_x
        else:
            grad_x = grad_x + grad_added
        return grad_x, params


def make_res_layer(rng, channels_in, channels_out, blocks, stride):
    layer = [BasicBlock(rng, channels_in, channels_out, stride)]
    layer.extend(BasicBlock(rng, channels_out, channels_out, 1) for _ in range(blocks - 1))
    return layer


class ResNet18:
    """ResNet-18 with the standard stem, four stages and a global-average-pool head."""

    def __init__(self, rng, classes):
        self.stem = Conv2d(rng, 3, 64, 7, 2, 3)
        self.stem_bn = BatchNorm2d(64)
        self.maxpool = MaxPool2d(3, 2, 1)
        self.layer1 = make_res_layer(rng, 64, 64, 2, 1)
        self.layer2 = make_res_layer(rng, 64, 128, 2, 2)
        self.layer3 = make_res_layer(rng, 128, 256, 2, 2)
        self.layer4 = make_res_layer(rng, 256, 512, 2, 2)
        self.fc_w = rng.standard_normal((512, classes), dtype=np.float32) * np.sqrt(1 / 512)
        self.fc_bias = np.zeros(classes, dtype=np.float32)

    def forward(self, images, training=False):
        x = self.stem.forward(images, training)
        x = self.stem_bn.forward(x, training)
        if training:
            self.stem_mask = x > 0
        x = relu(x)
        x = self.maxpool.forward(x, training)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in layer:
                x = block.forward(x, training)
        if training:
            self.pool_shape = x.shape[1:3]
        features = x.mean(axis=(1, 2))
        if training:
            self.features = features
        return features @ self.fc_w + self.fc_bias, features

    def backward(self, grad):
        n = grad.shape[0]
        feature_grad = grad @ self.fc_w.T
        h, w = self.pool_shape
        spatial_grad = np.broadcast_to(
            feature_grad[:, None, None, :] / (h * w), (n, h, w, feature_grad.shape[1]))
        params = [(self.fc_w, self.features.T @ grad, True), (self.fc_bias, grad.sum(0), False)]
        for layer in reversed((self.layer1, self.layer2, self.layer3, self.layer4)):
            for block in reversed(layer):
                spatial_grad, block_params = block.backward(spatial_grad)
                params.extend(block_params)
        spatial_grad = self.maxpool.backward(spatial_grad)
        spatial_grad = spatial_grad * self.stem_mask
        spatial_grad, (d_bn_scale, d_bn_bias) = self.stem_bn.backward(spatial_grad)
        params.append((self.stem_bn.scale, d_bn_scale, False))
        params.append((self.stem_bn.bias, d_bn_bias, False))
        spatial_grad, (d_stem_w, d_stem_bias) = self.stem.backward(spatial_grad)
        params.append((self.stem.w, d_stem_w, True))
        params.append((self.stem.bias, d_stem_bias, False))
        return params

    def state(self):
        arrays = {
            "stem_w": self.stem.w, "stem_bias": self.stem.bias,
            "stem_bn_scale": self.stem_bn.scale, "stem_bn_bias": self.stem_bn.bias,
            "stem_bn_mean": self.stem_bn.mean, "stem_bn_var": self.stem_bn.var,
            "fc_w": self.fc_w, "fc_bias": self.fc_bias,
        }
        for li, layer in enumerate((self.layer1, self.layer2, self.layer3, self.layer4)):
            for bi, block in enumerate(layer):
                prefix = f"l{li}_{bi}"
                for name, conv, bn in (("c1", block.conv1, block.bn1), ("c2", block.conv2, block.bn2)):
                    arrays[f"{prefix}_{name}_w"] = conv.w
                    arrays[f"{prefix}_{name}_b"] = conv.bias
                    arrays[f"{prefix}_{name}_bn_s"] = bn.scale
                    arrays[f"{prefix}_{name}_bn_b"] = bn.bias
                    arrays[f"{prefix}_{name}_bn_m"] = bn.mean
                    arrays[f"{prefix}_{name}_bn_v"] = bn.var
                if block.shortcut is not None:
                    arrays[f"{prefix}_sc_w"] = block.shortcut.w
                    arrays[f"{prefix}_sc_b"] = block.shortcut.bias
                    arrays[f"{prefix}_sc_bn_s"] = block.shortcut_bn.scale
                    arrays[f"{prefix}_sc_bn_b"] = block.shortcut_bn.bias
                    arrays[f"{prefix}_sc_bn_m"] = block.shortcut_bn.mean
                    arrays[f"{prefix}_sc_bn_v"] = block.shortcut_bn.var
        return arrays

    def load(self, path):
        with np.load(path) as checkpoint:
            for name, array in self.state().items():
                array[...] = checkpoint[name]


class AdamW:
    def __init__(self):
        self.step_number = 0
        self.moments = {}

    def step(self, params, lr):
        self.step_number += 1
        for array, grad, decay in params:
            key = id(array)
            if key not in self.moments:
                self.moments[key] = np.zeros_like(array), np.zeros_like(array)
            first, second = self.moments[key]
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad**2
            if decay:
                array *= 1 - lr * 1e-4
            m = first / (1 - 0.9**self.step_number)
            v = second / (1 - 0.999**self.step_number)
            array -= lr * m / (np.sqrt(v) + 1e-8)


def cross_entropy(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    denom = exp.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = np.mean(np.log(denom[:, 0]) - shifted[rows, labels])
    probs = exp / denom
    probs[rows, labels] -= 1
    return float(loss), probs / len(labels)


def normalize(images, mean, std):
    return (images.astype(np.float32) / 255 - mean) / std


def augment(images, rng):
    padded = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
    output = np.empty_like(images)
    offsets = rng.integers(0, 9, size=(len(images), 2))
    flips = rng.random(len(images)) < 0.5
    for i, (row, col) in enumerate(offsets):
        crop = padded[i, row:row + IMAGE_SIZE, col:col + IMAGE_SIZE]
        output[i] = crop[:, ::-1] if flips[i] else crop
    return output


def evaluate(model, images, labels, batch_size, mean, std):
    guesses, features = [], []
    losses = []
    for start in range(0, len(labels), batch_size):
        end = start + batch_size
        y = labels[start:end]
        logits, vecs = model.forward(normalize(images[start:end], mean, std))
        guesses.append(logits.argmax(axis=1))
        features.append(vecs)
        losses.append(cross_entropy(logits, y)[0] * len(y))
    return np.concatenate(guesses), np.concatenate(features), sum(losses) / len(labels)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def metrics(y, pred, names):
    mat = confusion_matrix(y, pred, labels=np.arange(len(names)))
    return {
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "correct": int(np.trace(mat)),
        "n": len(y),
        "confusion": mat.tolist(),
    }


def run(args, root):
    out = args.output / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    names, splits = get_split(root, args.dataset)
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", "path", "label"))
        for subset, entries in splits.items():
            writer.writerows((subset, path, names[label]) for path, label in entries)
    data = materialize_split(root, splits)
    train_x, train_y = data["train"]
    mean = (train_x.mean(axis=(0, 1, 2)) / 255).astype(np.float32)
    std = (train_x.std(axis=(0, 1, 2)) / 255).astype(np.float32)
    print(args.dataset, {key: len(rows) for key, rows in splits.items()}, flush=True)
    rng = np.random.default_rng(SEED)
    model = CNN(rng, len(names)) if args.model == "cnn" else ResNet18(rng, len(names))
    optimizer = AdamW()
    best = (-1, float("-inf"))
    history = []
    checkpoint = out / f"{args.model}.npz"
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        order = rng.permutation(len(train_y))
        rate = 0.0015 * (0.2 + 0.8 * (1 + np.cos(np.pi * (epoch - 1) / max(1, args.epochs - 1))) / 2)
        train_loss = 0
        correct = 0
        for start in range(0, len(order), args.batch_size):
            selected = order[start:start + args.batch_size]
            y = train_y[selected]
            x = normalize(augment(train_x[selected], rng), mean, std)
            logits, _ = model.forward(x, training=True)
            loss, grad = cross_entropy(logits, y)
            if not np.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.step(model.backward(grad), rate)
            train_loss += loss * len(y)
            correct += int(np.sum(logits.argmax(axis=1) == y))
        val_x, val_y = data["val"]
        val_pred, _, val_loss = evaluate(model, val_x, val_y, args.batch_size, mean, std)
        val_correct = int(np.sum(val_pred == val_y))
        record = {
            "epoch": epoch, "train_accuracy": correct / len(train_y),
            "train_loss": train_loss / len(train_y), "val_accuracy": val_correct / len(val_y),
            "val_loss": val_loss, "seconds": round(time.monotonic() - started, 2),
        }
        history.append(record)
        if (val_correct, -val_loss) > best:
            best = val_correct, -val_loss
            best_epoch = epoch
            np.savez_compressed(checkpoint, **model.state(), mean=mean, std=std)
        print(json.dumps(record), flush=True)
        save_json(out / "history.json", history)

    model.load(checkpoint)
    _, train_features, _ = evaluate(model, train_x, train_y, args.batch_size, mean, std)
    val_x, val_y = data["val"]
    _, val_features, _ = evaluate(model, val_x, val_y, args.batch_size, mean, std)
    candidates = []
    for c in (0.001, 0.01, 0.1, 1.0):
        svm = make_pipeline(StandardScaler(), LinearSVC(C=c, dual=False, random_state=SEED))
        svm.fit(train_features, train_y)
        candidates.append((float(svm.score(val_features, val_y)), c, svm))
    val_accuracy, best_c, classifier = max(candidates, key=lambda item: (item[0], -item[1]))
    test_x, test_y = data["test"]
    net_pred, test_features, _ = evaluate(model, test_x, test_y, args.batch_size, mean, std)
    svm_pred = classifier.predict(test_features)
    np.savez_compressed(
        out / "svm.npz",
        mean=classifier[0].mean_, scale=classifier[0].scale_,
        weights=classifier[1].coef_, bias=classifier[1].intercept_, classes=classifier[1].classes_,
    )
    if args.save_features:
        np.savez_compressed(
            out / "features.npz", train=train_features, val=val_features, test=test_features
        )
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "true_label", args.model, "frozen_svm"))
        writer.writerows(
            (path, names[y], names[p], names[q])
            for (path, y), p, q in zip(splits["test"], net_pred, svm_pred)
        )
    save_json(out / "metrics.json", {
        "dataset": args.dataset, "model": args.model, "class_order": names, "seed": SEED,
        "counts": {key: len(rows) for key, rows in splits.items()},
        "batch_size": args.batch_size, "epochs": args.epochs, "best_epoch": best_epoch,
        "feature_size": int(train_features.shape[1]),
        f"{args.model}_val_accuracy": best[0] / len(val_y),
        args.model: metrics(test_y, net_pred, names),
        "svm_c": best_c, "svm_val_accuracy": val_accuracy,
        "svm_validation": {str(c): score for score, c, _ in candidates},
        "frozen_svm": metrics(test_y, svm_pred, names),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--model", choices=("cnn", "resnet18"), default="cnn",
                        help="Feature extractor: five-layer CNN or ResNet-18")
    parser.add_argument("--data", type=Path, required=True, help="Root containing extracted datasets")
    parser.add_argument("--archives", type=Path, help="Read the course archives from this directory")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--save-features", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch-size and threads must be positive")
    archive, directory = DATASETS[args.dataset]
    root = args.data / directory
    if not root.exists() and args.archives:
        args.data.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.archives / archive) as source:
            source.extractall(args.data, filter="data")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=args.threads):
        run(args, root)


if __name__ == "__main__":
    main()
