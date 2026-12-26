"""Audit decoded duplicates and candidate near duplicates across every split. Run in PJ4/."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from src.data import COUNTS, Dataset
from src.evaluate import write_csv

cv2.setNumThreads(1)


def code(x):
    return np.packbits(x).tobytes()


def finger(file):
    raw = file.read_bytes()
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    t = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

    def phash(gray):
        p = cv2.dct(gray)[:8, :8]
        return code(p > np.median(p))

    ret = dict(
        raw=hashlib.sha256(raw).hexdigest(),
        pixels=hashlib.sha256(im).hexdigest(),
        w=im.shape[1],
        h=im.shape[0],
    )
    ret.update({c: float(m) for c, m in zip("rgb", cv2.mean(im)[:3][::-1])})
    return ret, code(small[:, 1:] > small[:, :-1]), phash(t), phash(t[:, ::-1])


def thumbnail(path):
    image = cv2.imread(str(path))
    return cv2.resize(image, (134, 114), interpolation=cv2.INTER_AREA)


def describe(file, flipped=False):
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    scale = min(1.0, 320 / max(gray.shape))
    img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kp, z = cv2.SIFT_create(nfeatures=220).detectAndCompute(cv2.flip(img, 1) if flipped else img, None)
    return np.float32([p.pt for p in kp]), z


def geometry(x, y):
    px, dx = x
    py, dy = y
    if dx is None or dy is None or len(dy) < 2:
        return 0, 0
    pairs = [
        (a.queryIdx, a.trainIdx)
        for a, b in cv2.BFMatcher().knnMatch(dx, dy, k=2)
        if a.distance < 0.72 * b.distance
    ]
    if len(pairs) < 6:
        return len(pairs), 0
    p, q = zip(*pairs)
    _, mask = cv2.estimateAffinePartial2D(px[list(p)], py[list(q)], ransacReprojThreshold=3.0)
    return len(pairs), int(mask.sum()) if mask is not None else 0


def compute_geometry(db, nearest, candidates, out):
    pairs = {(r["i"], r["j"]): r for r in candidates}
    todo = sorted(nearest | set(pairs))
    ids = sorted({i for pair in todo for i in pair})
    with ThreadPoolExecutor(5) as pool:
        desc = dict(zip(ids, pool.map(lambda i: describe(db.paths[i]), ids)))
        print(db.name, "described", len(desc), "checking", len(todo), flush=True)

        def work(t):
            i, j = t
            n, good = geometry(desc[i], desc[j])
            if t in pairs and pairs[t]["mirror"] <= 8:
                n2, g2 = geometry(desc[i], describe(db.paths[j], True))
                if g2 > good:
                    n, good = n2, g2
            return dict(
                i=i,
                j=j,
                path=db.rel[i],
                other=db.rel[j],
                first=db.split[j],
                second=db.split[i],
                nearest=int(t in nearest),
                ratio_pass=n,
                inliers=good,
            )

        matches = list(pool.map(work, todo))
    write_csv(out / (db.name + "_geometry.csv"), matches)
    for r in matches:
        t = (r["i"], r["j"])
        if t not in pairs and r["inliers"] >= 8:
            pairs[t] = dict(
                i=t[0],
                j=t[1],
                first=r["first"],
                second=r["second"],
                path=r["path"],
                other=r["other"],
                same_bytes=0,
                same_pixels=0,
                dhash="",
                phash="",
                mirror="",
                dino="",
                siglip="",
            )
            candidates.append(pairs[t])
        if t in pairs:
            pairs[t]["inliers"] = r["inliers"]
    candidates.sort(key=lambda r: -r["inliers"])


def check(ds, data, out):
    db = Dataset(ds, data)
    with ThreadPoolExecutor(5) as pool:
        rows, dh, ph, mirror = zip(*pool.map(finger, db.paths))
    write_csv(
        out / (ds + "_files.csv"),
        [dict(split=sp, path=p, **r) for sp, p, r in zip(db.split, db.rel, rows)],
    )
    dh, ph, mirror = [np.frombuffer(b"".join(x), np.uint64) for x in [dh, ph, mirror]]
    features = []
    for k in ["dino", "siglip"]:
        x = np.load(f"extension/transfer/{ds}/{k}.npz")["x"].astype("float32")
        x -= x[db.split == "train"].mean(0)
        features.append(x / np.linalg.norm(x, axis=1, keepdims=True))
    candidates = []
    nearest = set()
    for first, second in combinations(("train", "val", "test"), 2):
        left, right = [np.flatnonzero(db.split == sp) for sp in [first, second]]
        seen = {tuple(rows[i][f] for f in ("w", "h", "pixels")): i for i in left}
        for start in range(0, len(right), 64):
            idx = right[start : start + 64]
            d, p, m = [
                np.bitwise_count(a[idx, None] ^ b[left]) for a, b in [(dh, dh), (ph, ph), (mirror, ph)]
            ]
            u, v = [a[idx] @ a[left].T for a in features]
            screen = (d <= 4) | (p <= 8) | (m <= 8) | (u >= 0.95) | (v >= 0.95)
            for sim in (u, v):
                for a, b in enumerate(sim.argmax(1)):
                    nearest.add((idx[a], left[b]))
            for a, i in enumerate(idx):
                key = tuple(rows[i][f] for f in ("w", "h", "pixels"))
                if key in seen:
                    screen[a, seen[key] - left[0]] = True
            for a, b in np.transpose(np.nonzero(screen)):
                i, j = idx[a], left[b]
                exact = all(rows[i][f] == rows[j][f] for f in ("w", "h", "pixels"))
                candidates.append(
                    dict(
                        i=i,
                        j=j,
                        first=first,
                        second=second,
                        path=db.rel[i],
                        other=db.rel[j],
                        same_bytes=int(rows[i]["raw"] == rows[j]["raw"]),
                        same_pixels=int(exact),
                        dhash=d[a, b],
                        phash=p[a, b],
                        mirror=m[a, b],
                        dino=float(u[a, b]),
                        siglip=float(v[a, b]),
                    )
                )
    compute_geometry(db, nearest, candidates, out)
    write_csv(out / (ds + "_pairs.csv"), candidates)
    print(ds, len(candidates), sum(r["same_pixels"] for r in candidates), flush=True)
    for start in range(0, len(candidates), 32):
        canvas = np.full((8 * 136, 4 * 284, 3), 255, np.uint8)
        for l, r in enumerate(candidates[start : start + 32]):
            x, y = (l % 4) * 284, (l // 4) * 136
            cv2.putText(
                canvas,
                str(start + l),
                (x + 2, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
            for k, t in enumerate(["i", "j"]):
                ox = x + 2 + k * 136
                canvas[y + 17 : y + 131, ox : ox + 134] = thumbnail(db.paths[r[t]])
        cv2.imwrite(str(out / f"{ds}_{start:04}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 81])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    for ds in COUNTS:
        check(ds, opt.data, opt.out)
