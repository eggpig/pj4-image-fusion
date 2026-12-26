"""Check registered pixel correlations for nearest and hashed candidates with >=8 SIFT inliers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from src.data import COUNTS, Dataset
from src.evaluate import read_csv, write_csv

cv2.setNumThreads(1)


def gray(path):
    im = cv2.imread(str(path), 0)
    s = min(1.0, 480 / max(im.shape))
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def correlate(a, b):
    sift = cv2.SIFT_create(nfeatures=550)
    p, u = sift.detectAndCompute(a, None)
    q, v = sift.detectAndCompute(b, None)
    if u is None or v is None or len(v) < 2:
        return {}
    pts = [
        (p[i.queryIdx].pt, q[i.trainIdx].pt)
        for i, j in cv2.BFMatcher().knnMatch(u, v, k=2)
        if i.distance < 0.72 * j.distance
    ]
    if len(pts) < 8:
        return {}
    pts = np.float32(pts)
    M, mask = cv2.estimateAffinePartial2D(
        pts[:, 0].copy(), pts[:, 1].copy(), ransacReprojThreshold=3.0
    )
    if M is None or mask.sum() < 8:
        return {}
    if not 0.25 < np.linalg.det(M[:, :2]) < 4:
        return {}

    def warp(x):
        return cv2.warpAffine(x, M, b.shape[::-1])

    m = cv2.erode(warp(np.ones_like(a) * 255), np.ones((7, 7), np.uint8)) == 255
    if m.mean() < 0.5:
        return {}
    x = warp(a)

    def high(t):
        return t.astype(float) - cv2.GaussianBlur(t, (0, 0), 2)

    if min(mat[m].std() for mat in (x, b, high(x), high(b))) < 1e-6:
        return {}
    return dict(
        inliers=int(mask.sum()),
        coverage=round(float(m.mean()), 4),
        corr=round(float(np.corrcoef(x[m], b[m])[0, 1]), 5),
        detail=round(float(np.corrcoef(high(x)[m], high(b)[m])[0, 1]), 5),
    )


def check(ds, args):
    db = Dataset(ds, args.data)
    pairs = read_csv(args.out / "centered" / f"{ds}_pairs.csv")

    def work(row):
        a, b = [gray(db.paths[int(row[t])]) for t in ("i", "j")]
        same = correlate(a, b)
        flip = correlate(a[:, ::-1], b) if row["mirror"] and int(row["mirror"]) <= 8 else {}
        best = max([same, flip], key=lambda r: r.get("detail", -1))
        if best:
            return dict(
                path=row["path"], other=row["other"], first=row["first"], second=row["second"], **best
            )

    with ThreadPoolExecutor(5) as pool:
        matches = [r for r in pool.map(work, [r for r in pairs if int(r["inliers"]) >= 8]) if r]
    matches.sort(key=lambda r: -r["detail"])
    write_csv(args.out / (ds + "_align.csv"), matches)
    print(ds, len(matches), flush=True)
    for r in matches[:4]:
        print(r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for ds in COUNTS:
        check(ds, args)
