"""CuPy backend for project3.ResNet18. No autograd or pretrained layers."""
import cupy as cp
import numpy as np

import project3 as pj


# One thread gathers all contributions to a single input pixel. This sums
# overlapping windows without atomic adds, preserving C, kernel-y, kernel-x order.
_col2im = cp.ElementwiseKernel(
    "raw float32 patches, int32 h, int32 w, int32 channels, int32 oh, "
    "int32 ow, int32 kernel, int32 stride, int32 padding",
    "float32 dx",
    """
    int c = i % channels;
    int x = (i / channels) % w + padding;
    int y = (i / channels / w) % h + padding;
    int b = i / channels / w / h;
    float acc = 0.0f;
    for (int ky = y % stride; ky < kernel; ky += stride) {
        int oy = (y - ky) / stride;
        if (oy < 0 || oy >= oh) continue;
        for (int kx = x % stride; kx < kernel; kx += stride) {
            int ox = (x - kx) / stride;
            if (ox < 0 || ox >= ow) continue;
            int index = ((b * oh + oy) * ow + ox) * channels + c;
            acc += patches[(index * kernel + ky) * kernel + kx];
        }
    }
    dx = acc;
    """,
    "pj3_fold",
)


def windows(x, kernel, stride, padding, fill=0):
    if padding:
        pad = (padding, padding)
        x = cp.pad(x, ((0, 0), pad, pad, (0, 0)), constant_values=fill)
    n, height, width, channels = x.shape
    oh = (height - kernel) // stride + 1
    ow = (width - kernel) // stride + 1
    sn, sh, sw, sc = x.strides
    return cp.lib.stride_tricks.as_strided(
        x,
        shape=(n, oh, ow, channels, kernel, kernel),
        strides=(sn, sh * stride, sw * stride, sc, sh, sw),
    )


def fold(patches, shape, kernel, stride, padding):
    n, h, w, channels = shape
    oh, ow = patches.shape[1:3]
    flat = _col2im(
        cp.ascontiguousarray(patches), h, w, channels, oh, ow,
        kernel, stride, padding, size=n * h * w * channels,
    )
    return flat.reshape(shape)


class Conv2d:
    def __init__(self, layer):
        self.kernel = layer.kernel
        self.stride = layer.stride
        self.padding = layer.padding
        self.w = cp.asarray(layer.w)
        self.bias = cp.asarray(layer.bias)

    def forward(self, x, training):
        view = windows(x, self.kernel, self.stride, self.padding)
        cols = cp.ascontiguousarray(view).reshape(-1, self.w.shape[0])
        if training:
            self.cache = cols, x.shape
        return (cols @ self.w + self.bias).reshape(*view.shape[:3], -1)

    def backward(self, grad):
        cols, shape = self.cache
        n, oh, ow, channels = grad.shape
        flat = grad.reshape(-1, channels)
        dw = cols.T @ flat
        db = flat.sum(axis=0)
        patches = (flat @ self.w.T).reshape(n, oh, ow, -1)
        dx = fold(patches, shape, self.kernel, self.stride, self.padding)
        return dx, (dw, db)


class MaxPool2d(pj.MaxPool2d):
    def forward(self, x, training):
        view = windows(x, self.kernel, self.stride, self.padding, -cp.inf)
        pooled = view.max(axis=(4, 5))
        if training:
            self.cache = view == pooled[..., None, None], x.shape
        return pooled

    def backward(self, grad):
        mask, shape = self.cache
        patches = mask * grad[..., None, None]
        return fold(patches, shape, self.kernel, self.stride, self.padding)


def to_gpu_bn(layer):
    for attr in ("scale", "bias", "mean", "var"):
        setattr(layer, attr, cp.asarray(getattr(layer, attr)))
    return layer


class ResNet18(pj.ResNet18):
    """Reuse original residual blocks, BN math, forward, backward and state keys."""

    def __init__(self, rng, classes):
        super().__init__(rng, classes)
        self.stem = Conv2d(self.stem)
        self.stem_bn = to_gpu_bn(self.stem_bn)
        self.maxpool = MaxPool2d(3, 2, 1)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in layer:
                block.conv1 = Conv2d(block.conv1)
                block.conv2 = Conv2d(block.conv2)
                block.bn1 = to_gpu_bn(block.bn1)
                block.bn2 = to_gpu_bn(block.bn2)
                if block.shortcut is not None:
                    block.shortcut = Conv2d(block.shortcut)
                    block.shortcut_bn = to_gpu_bn(block.shortcut_bn)
        self.fc_w = cp.asarray(self.fc_w, dtype=cp.float32)
        self.fc_bias = cp.asarray(self.fc_bias)

    def save(self, path, mean, std):
        state = {key: arr.get() for key, arr in self.state().items()}
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, mean=mean, std=std, **state)
        temp.replace(path)

    def load(self, path):
        with np.load(path) as state:
            for name, array in self.state().items():
                array.set(state[name])


_update = cp.ElementwiseKernel(
    "float32 grad, float32 rate, float32 d, float32 corr1, float32 corr2",
    "float32 param, float32 m, float32 v",
    """
    m = 0.9f * m + 0.1f * grad;
    v = 0.999f * v + 0.001f * grad * grad;
    param = (1.0f - rate * d) * param
          - rate * (m / corr1) / (sqrtf(v / corr2) + 1e-8f);
    """,
    "pj3_adamw",
)


class AdamW(pj.AdamW):
    def step(self, params, lr):
        self.step_number += 1
        corr1 = 1 - 0.9 ** self.step_number
        corr2 = 1 - 0.999 ** self.step_number
        for array, grad, decay in params:
            key = id(array)
            if key not in self.moments:
                self.moments[key] = cp.zeros_like(array), cp.zeros_like(array)
            m, v = self.moments[key]
            _update(grad, lr, 1e-4 if decay else 0, corr1, corr2, array, m, v)


def cross_entropy(logits, y):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = cp.exp(shifted)
    total = exp.sum(axis=1, keepdims=True)
    idx = cp.arange(len(y))
    loss = (cp.log(total[:, 0]) - shifted[idx, y]).mean()
    grad = exp / total
    grad[idx, y] -= 1
    return loss, grad / len(y)
