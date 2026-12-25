"""A GitHub-friendly vector table. All numbers come from the exported CSVs."""
from .evaluate import read_csv


def draw_table(out):
    folder = out / "results" / "summary"
    scores = read_csv(folder / "scores.csv")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="626" viewBox="0 0 940 626">',
           '<title>两套数据的测试准确率与宏 F1，分别加粗传统、深度组内最高值</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, Helvetica, PingFang SC, Microsoft YaHei, sans-serif" font-size="21">']

    def label(x, y, text, align="middle", bold=False):
        weight = "bold" if bold else "normal"
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}">{text}</text>')

    def rule(y, width=1):
        svg.append(f'<path d="M14 {y}H926" stroke="black" stroke-width="{width}"/>')

    rule(10, 2)
    for x, name in [(500, "Food-101 六类"), (780, "Imagenette")]:
        label(x, 43, name)
        label(x - 65, 81, "准确率")
        label(x + 65, 81, "宏 F1")
    label(24, 81, "方法", "start")
    rule(95)
    y = 127
    for step, title in [(1, "传统特征"), (2, "深度网络")]:
        for i, row in enumerate(read_csv(folder / f"step{step}.csv")):
            if i == 0:
                label(24, y, title, "start")
            m = row["id"]
            label(139, y, m)
            name = row["operator"] if step == 2 else (
                ["分区颜色", "SIFT 空间词袋", "双块早期融合", "五块早期融合",
                 "两路名次融合", "两路 + 双块", "两路 + 五块"][i])
            label(180, y, name, "start")
            for x, dataset in [(500, "food101"), (780, "imagenette")]:
                group = [r for r in scores if r["split"] == "test" and r["dataset"] == dataset
                         and r["id"][0] == m[0]]
                for dx, key, spec in [(-65, "accuracy", ".2%"), (65, "macro_f1", ".4f")]:
                    value = float(row[f"{dataset}_{key}"])
                    label(x + dx, y, format(value, spec), bold=value == max(float(r[key]) for r in group))
            y += 39
        rule(y - 22, step)
        y += 11
    svg.append("</g></svg>")
    (out / "figures" / "results.svg").write_text("\n".join(svg), encoding="utf-8")
