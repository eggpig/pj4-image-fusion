"""Small deterministic forward, gradient, pooling and optimizer parity checks."""
import json
from pathlib import Path

import cupy as cp
import numpy as np

import gpu
import project3 as pj


def relative_error(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-8))


def main():
    rng = np.random.default_rng(13)
    report = {}
    for kernel, stride, padding in [(7, 2, 3), (3, 2, 1), (3, 1, 1), (1, 2, 0)]:
        cpu = pj.Conv2d(rng, 4, 8, kernel, stride, padding)
        cuda = gpu.Conv2d(cpu)
        x = rng.normal(size=(3, 11, 12, 4)).astype(np.float32)
        y = cpu.forward(x, True)
        z = cuda.forward(cp.asarray(x), True)
        np.testing.assert_allclose(y, z.get(), atol=5e-6, rtol=1e-5)
        dy = rng.normal(size=y.shape).astype(np.float32)
        dx, (dw, db) = cpu.backward(dy)
        gx, (gw, gb) = cuda.backward(cp.asarray(dy))
        for a, b in [(dx, gx), (dw, gw), (db, gb)]:
            np.testing.assert_allclose(a, b.get(), atol=4e-5, rtol=2e-5)
    report["convolution_cases"] = 4
    cpu_pool = pj.MaxPool2d(3, 2, 1)
    cuda_pool = gpu.MaxPool2d(3, 2, 1)
    x = np.maximum(x, 0)
    y = cpu_pool.forward(x, True)
    z = cuda_pool.forward(cp.asarray(x), True)
    np.testing.assert_array_equal(y, z.get())
    dy = np.ones_like(y)
    np.testing.assert_array_equal(
        cpu_pool.backward(dy), cuda_pool.backward(cp.asarray(dy)).get()
    )
    report["pooling_including_ties"] = "pass"
    cpu = pj.ResNet18(np.random.default_rng(42), 6)
    cpu.fc_w = cpu.fc_w.astype(np.float32)
    cuda = gpu.ResNet18(np.random.default_rng(42), 6)
    x = rng.normal(size=(8, 64, 64, 3)).astype(np.float32)
    labels = np.arange(len(x)) % 6
    for training in (False, True):
        y, features = cpu.forward(x, training)
        z, vectors = cuda.forward(cp.asarray(x), training)
        phase = "train" if training else "eval"
        report[phase + "_feature_relative_l2"] = relative_error(features, vectors.get())
        report[phase + "_logit_relative_l2"] = relative_error(y, z.get())
        assert report[phase + "_logit_relative_l2"] < 0.001
        assert report[phase + "_feature_relative_l2"] < 0.001
    loss, grad = pj.cross_entropy(y, labels)
    value, deriv = gpu.cross_entropy(z, cp.asarray(labels))
    np.testing.assert_allclose(loss, float(value), atol=1e-4)
    left = cpu.backward(grad)
    right = cuda.backward(deriv)
    assert len(left) == len(right) == 82
    diff, total = 0.0, 0.0
    for (p, dp, decay), (q, dq, regularize) in zip(left, right):
        np.testing.assert_array_equal(p, q.get())
        assert decay == regularize
        diff += float(np.sum((dp - dq.get()) ** 2))
        total += float(np.sum(dp ** 2))
    report["parameter_gradient_relative_l2"] = float(np.sqrt(diff / total))
    print(json.dumps(report, indent=2))
    assert report["parameter_gradient_relative_l2"] < 0.01
    # Use identical gradients to isolate the optimizer from convolution rounding.
    opt = pj.AdamW()
    cuda_opt = gpu.AdamW()
    a = rng.normal(size=(16, 7)).astype(np.float32)
    b = cp.asarray(a)
    for step in range(5):
        g = rng.normal(size=a.shape).astype(np.float32)
        opt.step([(a, g, step % 2 == 0)], 0.0015)
        cuda_opt.step([(b, cp.asarray(g), step % 2 == 0)], 0.0015)
        np.testing.assert_allclose(a, b.get(), atol=2e-6)
    report["adamw_steps"] = 5
    report["status"] = "pass"
    parser = pj.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.save:
        pj.save_json(args.save, report)


if __name__ == "__main__":
    main()
