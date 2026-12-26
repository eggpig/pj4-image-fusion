"""Generate two editable SVG figures from the validation summaries."""

import argparse
import csv
import math
from pathlib import Path

SETS = ("food101", "imagenette")
NAMES = ("Food-101 六类", "Imagenette")
INK, BLUE, ORANGE = "#152b46", "#155ea6", "#a14422"
CONTRASTS = {
    "fixed128_to_full": "固定 128 → 渐进",
    "fixed160_to_full": "固定 160 → 渐进",
    "fixed192_to_full": "固定 192 → 渐进",
    "previous_to_full": "旧增强 → 新增强",
    "ema": "即时 → EMA（各自选轮）",
    "ema_last": "即时 → EMA（末轮）",
}


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def svg(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" '
        f'viewBox="0 0 900 {height}" font-family="Arial, PingFang SC, Microsoft YaHei, '
        f'Noto Sans CJK SC, sans-serif" font-size="18" fill="{INK}" role="img">'
        f'<title>{title}</title><rect width="100%" height="100%" fill="white"/>'
    ]


def label(x, y, value, anchor="middle", color=INK):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}">{value}</text>'


def segment(x1, y1, x2, y2, color, width=1.5):
    return f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>'


def signed(value):
    return (f"{value:+.2f}" if abs(value) > 1e-9 else "0.00").replace("-", "−")


def effects(folder):
    records = {
        (r["dataset"], r["effect"]): r for r in read(folder / "effects.csv") if r["effect"] in CONTRASTS
    }
    span = max(abs(float(r[k])) for r in records.values() for k in ("low", "high"))
    limit = max(2, 2 * math.ceil((span - 1e-9) / 2))
    lines = svg("统一 192 推理时，训练策略带来的验证准确率变化（百分点）", 369)
    lines.append(label(5, 26, "验证集差值（百分点）", "start"))
    for i, text in enumerate(CONTRASTS.values()):
        lines.append(label(5, 69 + i * 40, text, "start"))
    for j, ds in enumerate(SETS):
        x = 340 + j * 337
        lines.append(label(x, 26, NAMES[j]))
        for step in (-2, -1, 0, 1, 2):
            xx = x + 59 * step
            lines.append(segment(xx, 40, xx, 287, "#889bb3" if not step else "#d5e0ed", 1))
            lines.append(label(xx, 310, int(limit * step / 2)))
        for i, key in enumerate(CONTRASTS):
            rec = records[ds, key]
            y = 63 + 40 * i
            gain = float(rec["gain_pp"])
            color = BLUE if gain >= 0 else ORANGE
            lo, mid, hi = (x + float(rec[k]) * 118 / limit for k in ("low", "gain_pp", "high"))
            lines.append(segment(lo, y, hi, y, color, 2.6))
            for xx in (lo, hi):
                lines.append(segment(xx, y - 6, xx, y + 6, color))
            lines.append(f'<circle cx="{mid:.2f}" cy="{y}" r="5" fill="{color}"/>')
            lines.append(label(x + 161, y + 6, signed(gain), color=color))
    lines.append(
        label(
            5, 353, "点为三个种子的平均差。横线为按类别配对重采样的 95% 区间，向右表示改善。", "start"
        )
    )
    return lines


def inference(folder):
    data = {(r["dataset"], r["view"]): r for r in read(folder / "inference.csv") if r["source"] == "v3"}
    lines = svg("v3 验证集单模型平均准确率与三模型分数融合准确率", 298)
    lines.append(label(4, 24, "推理尺寸", "start"))
    for j, ds in enumerate(SETS):
        left = 120 + 377 * j
        lines.append(label(left + 130, 24, NAMES[j] + "（%）"))
        origin = (84, 94)[j]
        for tick in range(5):
            xx = left + tick * 62
            lines.append(segment(xx, 41, xx, 221, "#e0e7f1", 1))
            lines.append(label(xx, 245, origin + tick))
        for i, view in enumerate(["160", "192", "224", "multi"]):
            y = 61 + i * 45
            if j == 0:
                lines.append(label(4, y + 6, "三尺度" if view == "multi" else view, "start"))
            rec = data[ds, view]
            a, b = (left + (float(rec[k]) - origin) * 62 for k in ("mean_single", "ensemble"))
            assert left <= min(a, b) and max(a, b) <= left + 248
            lines.append(segment(a, y, b, y, "#8e9fb5", 2.6))
            lines.append(
                f'<circle cx="{a:.2f}" cy="{y}" r="6" fill="white" stroke="{INK}" stroke-width="2"/>'
            )
            lines.append(f'<rect x="{b - 5:.2f}" y="{y - 5}" width="10" height="10" fill="{BLUE}"/>')
            gain = float(rec["gain_pp"])
            lines.append(label(left + 300, y + 6, signed(gain), color=BLUE if gain >= 0 else ORANGE))
    lines.append(
        label(
            4, 285, "空心圆为单模型准确率均值，蓝方块为三模型分数融合。右列为差值（百分点）。", "start"
        )
    )
    return lines


def draw(folder):
    for name, plot in [("effects", effects), ("inference", inference)]:
        (folder / f"{name}.svg").write_text("\n".join(plot(folder) + ["</svg>", ""]), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent / "results")
    draw(parser.parse_args().folder)
