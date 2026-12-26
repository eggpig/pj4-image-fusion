"""Turn the frozen evaluation summary into a standalone, printable Chinese report."""

import argparse
import json
from html import escape
from math import ceil
from pathlib import Path

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edf0f4;color:#111;font:17px/1.62 Arial,"PingFang SC",
  "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
section{max-width:880px;background:white;margin:1.4em auto;padding:2.5em 3.4em}
header{display:flex;justify-content:space-between;border-bottom:1px solid #111;
  padding-bottom:.45em;font-size:.88em;letter-spacing:.04em}
h1{margin:.8em 0 .48em;font-size:1.85em;line-height:1.25}
h2{margin:1.35em 0 .4em;font-size:1.17em}
p{margin:.55em 0}b{color:#483e8c}
figure{margin:.85em 0 0;break-inside:avoid}
figcaption,aside{font-size:.9em;line-height:1.55;margin-top:.55em}
aside{border-left:3px solid #483e8c;padding-left:.85em;margin-top:1.1em}
.scroller{overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:540px;font-size:.94em;
  line-height:1.38;table-layout:fixed;border-block:1.6px solid #111}
th,td{padding:.38em .2em;text-align:center;font-weight:400}
th{border-bottom:1px solid #111}
th:first-child,td:first-child{text-align:left;width:25%;overflow-wrap:anywhere}
.divider{border-top:1px solid #a9adbb}
svg{display:block;width:100%;font-family:inherit}
.paired{min-width:540px}
.candidates :is(th,td):first-child{width:48%}
.candidates :is(th,td){padding-block:.25em}
.classes :is(th,td):first-child{width:22%}
.classes th:last-child{width:33%}
.change{display:grid;grid-template-columns:1fr 4em;align-items:center}
.change span{text-align:right}
@media(max-width:740px){section{padding:1.25em;margin:.6em auto}body{font-size:15px}}
@page{size:A4;margin:15mm 16mm}
@media print{
  body{background:white;font-size:11pt;print-color-adjust:exact}
  section{max-width:none;padding:0;margin:0;break-after:page}
  section:nth-child(2),section:nth-child(3){font-size:10.5pt;line-height:1.55}
  section:nth-child(3) :is(td,th){padding-block:.31em}
  section:last-child{break-after:auto}
  .scroller{overflow:visible}
  h2{break-after:avoid;margin-top:1.1em}
}
"""


def page(number, heading, content):
    return f"""<section><header>智能信息处理的统计方法　·　PJ4 图像分类
    <span>{number} / 3</span></header><h1>{heading}</h1>{content}</section>"""


def table(headings, rows, caption="", style=""):
    head = "".join(f'<th scope="col">{h}</th>' for h in headings)
    note = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f"""<figure><div class="scroller"><table class="{style}"><thead><tr>{head}</tr>
    </thead><tbody>{''.join(rows)}</tbody></table></div>{note}</figure>"""


def signed(value):
    return f"{value:+.2f}" if value else "0.00"


def changes(data):
    """Use one count scale on either side of zero and on both rows."""
    unit = 158 / max(1, *(max(d['broken'], d['fixed']) for d in data))
    parts = ['<path d="M390 35V144" stroke="black"/>']
    for x, title in [(290, "新增错误"), (490, "纠正错误"), (690, "净增判对数")]:
        parts.append(f'<text x="{x}" y="21" text-anchor="middle">{title}</text>')
    for y, d in zip((63, 117), data):
        parts.append(f'<text x="0" y="{y+6}">{escape(d["name"])}</text>')
        for n, sign, color in [(d["broken"], -1, "#dc8969"), (d["fixed"], 1, "#1b76d2")]:
            w = n * unit
            x, anchor = (390-w, "end") if sign < 0 else (390, "start")
            parts.append(f'<rect x="{x}" y="{y-12}" width="{w}" height="24" fill="{color}"/>'
                         f'<text x="{390+sign*(w+9)}" y="{y+6}" text-anchor="{anchor}">{n}</text>')
        net = d["fixed"] - d["broken"]
        parts.append(f'<text x="690" y="{y+6}" text-anchor="middle">{net:+d}</text>')
    return f"""<figure><div class="scroller"><svg class="paired" viewBox="0 0 760 148"
    xmlns="http://www.w3.org/2000/svg" font-size="17" role="img">
    <title>逐张比较入选方案与 DeepAvg 的预测，单位为张</title>{''.join(parts)}</svg></div>
    <figcaption>左侧为原来判对、现在判错的图片，右侧为原来判错、现在判对的图片。两侧共用同一计数尺度。</figcaption></figure>"""


def results(data):
    rows, stats, lead = [], [], []
    for d in data:
        name, n = escape(d["name"]), d["total"]
        old, new = d["baseline"], d["selected"]
        delta = 100 * (new["correct"] - old["correct"]) / n
        trend = "提高" if delta > 0 else "下降"
        outcome = f"{trend} {abs(delta):.2f} 个百分点" if delta else "与原方案持平"
        lead.append(f'{name} 选用{escape(new["name"])}，准确率为 <b>{new["correct"]/n:.2%}</b>，{outcome}。')
        for label, m in [("DeepAvg", old), ("入选方案", new)]:
            tag = ' class="divider"' if m is old and rows else ""
            cells = []
            for key, value in [("correct", f'{m["correct"]/n:.2%}'), ("macro_f1", f'{m["macro_f1"]:.4f}')]:
                best = m[key] == max(old[key], new[key])
                cells.append(f'<td>{"<b>"+value+"</b>" if best else value}</td>')
            rows.append(f'<tr{tag}><td>{name if m is old else ""}</td><td>{label}</td>'
                        f'<td>{m["correct"]:,} / {n:,}</td>{"".join(cells)}</tr>')
        lo, hi = d["ci"]
        p = "&lt;0.0001" if d["p"] < 0.0001 else f'{d["p"]:.4f}'
        stats.append(f"<tr><td>{name}</td><td>{signed(delta)}</td>"
                     f"<td>[{lo:.2f}, {hi:.2f}]</td><td>{p}</td></tr>")
    main = table(["测试集", "模型", "判对数 / 总数", "准确率", "宏 F1"], rows,
                 "DeepAvg 是上一轮的深度融合基线。两轮均从随机权重开始训练，只用课程图片。宏 F1 对各类等权。")
    paired = table(["测试集", "差值（百分点）", "95% 区间", "McNemar p 值"], stats,
                   "差值为入选方案减 DeepAvg。按真实类别成对重采样 10,000 次，区间反映固定模型下的测试样本波动。双侧精确 McNemar 检验只用两种方向的改判数。")
    uncertain = [escape(d["name"]) for d in data if d["ci"][0] <= 0 <= d["ci"][1]]
    conclusion = ("、".join(uncertain) + "的区间包含零，单次差值还不足以确认稳定提升。") if uncertain else (
        "两组区间都在零以上，说明按图片重采样后，两套数据上的提升仍较稳定。"
        if all(d["ci"][0]>0 for d in data) else "区间描述本次固定预测的成对差异。")
    both_new = all(d["selected"]["name"] != "原 DeepAvg" and "旧" not in d["selected"]["name"] for d in data)
    detail = ("<p>两个入选方案都使用三个从头训练的 D5 模型。验证集选择了不同的推理尺寸，都没有加入旧网络。"
              "两轮的差异来自整套训练和推理改动，不能单独归因于提高分辨率。</p>" if both_new else "")
    return page(1, "只用课程图像，分类准确率如何变化？",
                f"<p>{''.join(lead)}</p>{main}{detail}<h2>纠正了多少错误，又引入了多少？</h2>{changes(data)}"
                f"<h2>准确率差值有多大不确定性？</h2>{paired}"
                f"<aside>{conclusion}本轮沿用以往实验的测试集，只在验证集上选方案，冻结后再测试。区间不包含重新训练带来的波动。</aside>")


def selection(summary):
    data = summary["datasets"]
    split = table(["数据集", "训练", "验证", "测试"], [
        f'<tr><td>{escape(d["name"])}</td><td>{d["train"]:,}</td><td>{d["val"]:,}</td>'
        f'<td>{d["total"]:,}</td></tr>' for d in data
    ])
    content = f'<p>{escape(summary["method"])}</p>{split}<h2>沿用 PJ3 划分，仅用验证集选型</h2>'
    content += f'<p>{escape(summary["rule"])}</p>'
    content += ("<p>多尺度取 160、192、224 像素整图的平均。五裁切取四角和中心，裁切组与整图组各占一半。"
                "两个验证集都出现了判对数并列，表中用交叉熵区分同分方案。</p>" if
                all(sum(r["correct"]==max(q["correct"] for q in d["candidates"]) for r in d["candidates"])>1
                    for d in data) else "<p>多尺度取 160、192、224 像素整图的平均。五裁切取四角和中心。</p>")
    for d in data:
        chosen = d["selected"]["name"]
        ranked = sorted(d["candidates"], key=lambda r: (-r["correct"], r["nll"]))
        rows, shown = [], ranked[:5]
        if not any(r["name"] == chosen for r in shown):
            shown[-1] = next(r for r in ranked if r["name"] == chosen)
        for r in shown:
            label = escape(r["name"]) + ("（入选）" if r["name"] == chosen else "")
            if r["name"] == chosen:
                label=f"<b>{label}</b>"
            rows.append(f'<tr><td>{label}</td><td>{r["correct"]:,}</td>'
                        f'<td>{r["correct"]/d["val"]:.2%}</td><td>{r["nll"]:.4f}</td></tr>')
        content += f'<h2>{escape(d["name"])}　·　共 {len(ranked)} 个候选</h2>'
        content += table(["候选方案", "验证判对数", "验证准确率", "交叉熵 ↓"], rows, style="candidates")
    content += ("<aside>展示验证排名前五。每项用验证集拟合一个正的分数缩放系数，不改变类别排序。"
                "校准后的交叉熵越低，模型分给真实类别的概率的几何平均值越高。"
                "验证集同时用于选轮次和选方案，最终评价见第 1 页。</aside>")
    return page(2, "如何选出最终方案？", content)


def by_class(data):
    def gain(r):
        return 100 * (r["new"] - r["old"]) / r["total"]

    bound = max(1, ceil(max(abs(gain(r)) for d in data for r in d["classes"])))
    content = f"""<p>召回率是该类测试图中判对的比例。按变化从高到低排序，蓝条向右表示提高，橙条向左表示下降。
    两组横轴的范围均为 ±{bound} 个百分点。</p>"""
    positive = all(gain(r)>=0 for d in data for r in d["classes"])
    if positive:
        content = (f"<p>召回率是该类测试图中判对的比例。下表按增幅从高到低排列，"
                   f"蓝条表示相对 DeepAvg 的变化，横轴统一为 0 至 {bound} 个百分点。</p>")
    for d in data:
        rows = []
        classes = sorted(d["classes"], key=gain, reverse=True)
        for r in classes:
            n, delta = r["total"], gain(r)
            w = abs(delta) * (180 if positive else 90) / bound
            x, color = (90, "#1b76d2") if delta >= 0 else (90-w, "#dc8969")
            if positive:
                x = 0
            rows.append(f"""<tr><td>{escape(r["name"])}</td><td>{n}</td>
                <td>{r["old"]/n:.2%}</td><td>{r["new"]/n:.2%}</td><td>
                <div class="change"><svg viewBox="0 0 180 18" xmlns="http://www.w3.org/2000/svg">
                <title>判对数从 {r["old"]} 张变为 {r["new"]} 张</title>
                <rect x="{x}" width="{w}" height="14" y="2" fill="{color}"/>
                <path d="M{0 if positive else 90} 0V18" stroke="black"/></svg><span>{signed(delta)}</span></div></td></tr>""")
        up, down = sum(gain(r)>0 for r in classes), sum(gain(r)<0 for r in classes)
        content += f'<h2>{escape(d["name"])}　·　{up} 类提高，{len(classes)-up-down} 类持平，{down} 类下降</h2>'
        caption = "".join(
            f'{escape(r["name"])}共 {r["total"]} 张，判对数由 {r["old"]} 张变为 {r["new"]} 张。'
            for r in (classes[0], classes[-1]) if gain(r)
        )
        content += table(["类别", "张数", "DeepAvg", "入选方案", "变化（百分点）"], rows, caption, "classes")
    content += "<h2>排除跨分区相似候选，结果如何？</h2>"
    extra = []
    for d in data:
        a = d["without_candidates"]
        n = a["total"]
        extra.append(f'<tr><td>{escape(d["name"])}</td><td>{n:,}</td>'
                     f'<td>{a["old"]/n:.2%}</td><td>{a["new"]/n:.2%}</td>'
                     f'<td>{signed((a["new"]-a["old"])*100/n)}</td></tr>')
    content += table(["数据集","剩余张数","DeepAvg","入选方案","差值（百分点）"],extra,
                     "只对固定预测重新计分。上轮宽松标记曾参考外部模型的近邻，可能包含同类不同图。这些标记未参与本轮训练、选型或主表计分。")
    return page(3, "哪些类别的召回率变化最大？", content)


def render(summary):
    data = summary["datasets"]
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PJ4 图像分类 · 从头训练的实验结果</title><style>{STYLE}</style></head>
    <body>{results(data)}{selection(summary)}{by_class(data)}</body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    root = parser.parse_args().run_directory
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    (root / "report.html").write_text(render(summary), encoding="utf-8")
