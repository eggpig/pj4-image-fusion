"""Build an offline presentation of paired test predictions. Contains private thumbnails."""
import argparse
import base64
import json
from pathlib import Path
from random import Random

import cv2

from .data import COUNTS, NAMES, Dataset
from .evaluate import read_csv

# Rows paired with the 16×16 spatial maps. Lead with the chain saw in Imagenette.
PINNED = {"food101": (5290, 4809), "imagenette": (10802, 13388)}


def thumbnail(path):
    image = cv2.imread(str(path))
    ratio = min(1, 540 / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError(path)
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


def comparison(data, out, rows, baseline, fusion, photos):
    evidence = read_csv(out / "evidence" / data.name / f"{fusion}.csv")
    if baseline == "D5_s42":
        refined = read_csv(out / "attribution/refined" / f"{data.name}.csv")
    branches = [key for key in evidence[0] if key not in {"path", "winner", "runner", "margin"}]
    names = dict(zip(data.classes, NAMES[data.name], strict=True))
    groups = {key: [] for key in ("改正", "新增错误", "均正确", "均错误")}
    offset = len(data.rel) - COUNTS[data.name][-1]
    for i, row, ev in zip(range(offset, len(data.rel)), rows, evidence, strict=True):
        assert data.rel[i] == row["path"] == ev["path"]
        assert row["true"] == data.classes[data.y[i]] and row[fusion] == ev["winner"]
        terms = [float(ev[key]) for key in branches]
        assert abs(sum(terms) - float(ev["margin"])) < 1e-9
        old = row[baseline] == row["true"]
        new = row[fusion] == row["true"]
        group = ("均正确" if old else "改正") if new else ("新增错误" if old else "均错误")
        groups[group].append(dict(row=i, path=data.rel[i], truth=names[row["true"]],
                                  old=names[row[baseline]], winner=names[ev["winner"]],
                                  runner=names[ev["runner"]], terms=terms, margin=float(ev["margin"])))
    rng = Random(42)
    selected = []
    pinned = PINNED[data.name]
    for group, records in groups.items():
        examples = [r for i in pinned for r in records if r["row"] == i]
        pool = [r for r in records if r["row"] not in pinned]
        examples += rng.sample(pool, min(6 - len(examples), len(pool)))
        for record in examples:
            i = record["row"]
            if i not in photos:
                photos[i] = thumbnail(data.paths[i])
            record["pinned"] = i in pinned
            if baseline == "D5_s42":
                ref = refined[i - offset]
                assert int(ref["row"]) == i and ref["path"] == record["path"]
                assert names[ref["winner"]] == record["old"]
                parts = {k: float(ref[k]) for k in ("mean", "product", "bias")}
                assert abs(sum(parts.values()) - float(ref["margin"])) <= 1e-5
                record["internal"] = dict(parts, runner=names[ref["runner"]], margin=float(ref["margin"]))
        selected.append(dict(label=group, count=len(records), examples=examples))
    return dict(baseline=baseline, fusion=fusion, total=len(rows), branches=branches, groups=selected)


def collect(data, out):
    rows = read_csv(out / "analysis" / data.name / "predictions.csv")
    photos = {}
    result = {"photos": photos, "Course": comparison(data, out, rows, "D5_s42", "Course", photos)}
    if "CourseAvg" in rows[0]:
        result["CourseAvg"] = comparison(data, out, rows, "D5_avg", "CourseAvg", photos)
    return result


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>融合怎样改变分类结果</title>
<style>
*{box-sizing:border-box}
:root{--ink:#132538;--muted:#53677a;--line:#cfd9e2;--blue:#1461a6;--orange:#b94a10}
body{margin:0 auto;padding:3vh 3vw;max-width:1160px;color:var(--ink);background:white;
 font:16px/1.55 Arial,Helvetica,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,nav,.row,footer{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{flex-wrap:wrap}h1{margin-right:auto}
h1,h2,p,figure{margin:0} h1{font-size:clamp(23px,3vw,32px)} h2{font-size:19px}
button,select{font:inherit;color:inherit;cursor:pointer;border:1px solid var(--line);border-radius:5px;
 padding:6px 12px;background:white} button:hover,select:hover{border-color:var(--blue)}
button[aria-pressed=true]{background:#eaf3fc;color:#0c4c87;border-color:var(--blue)}
button:disabled{cursor:default;opacity:.55} :focus-visible{outline:3px solid #78afe0}
#summary{margin:9px 0 16px} nav button{flex:1} nav b{margin-left:10px}
main{display:grid;grid-template-columns:37% 1fr;gap:4%;margin:24px 0 18px}
img{width:100%;height:clamp(235px,40vh,375px);object-fit:contain;display:block;background:#f2f5f7}
figcaption{margin-top:12px} #path{overflow-wrap:anywhere;font-size:14px;margin:4px 0 14px;color:var(--muted)}
#internal{margin-top:16px;padding:11px 13px;background:#f2f5f7;font-size:15px;line-height:1.7}
.pred{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;border-top:2px solid var(--ink);
 border-bottom:1px solid var(--line);padding:10px 0 14px;margin-bottom:16px}
.pred b{display:block;font-size:18px} .pred div,small,footer{font-size:14px;color:var(--muted)}
.pred b{color:var(--ink)} #winner,.pos{color:var(--blue)} #runner,.neg{color:var(--orange)}
.axis,.term{display:grid;grid-template-columns:145px 1fr 75px;gap:8px;align-items:center}
.axis{font-size:14px;margin:9px 0 3px}.axis span:nth-child(2){display:flex;justify-content:space-between}
.term{min-height:32px;font-size:15px}.value{text-align:right}
.track{position:relative;height:100%;background:linear-gradient(to right,transparent calc(50% - .5px),
 #8294a4 calc(50% - .5px),#8294a4 calc(50% + .5px),transparent calc(50% + .5px))}
.bar{position:absolute;top:25%;height:50%;background:currentColor}
.total{border-top:1px solid var(--ink);padding-top:8px;margin-top:5px} footer{border-top:1px solid var(--line);padding:12px 0}
[hidden]{display:none!important}
@media(max-width:780px){main{display:block}figure{margin-bottom:24px}select{max-width:100%}nav{display:grid;
 grid-template-columns:1fr 1fr;gap:6px}nav button{padding:6px} .pred b{font-size:15px}
 .axis,.term{grid-template-columns:110px 1fr 62px;gap:4px;font-size:13px}.axis{font-size:12px}}
</style>
<header><h1>融合怎样改变分类结果</h1>
<select id="dataset" aria-label="数据集"><option value="imagenette">Imagenette</option>
<option value="food101">Food-101 六类</option></select>
<select id="mode" aria-label="对照方法"><option value="Course">D5_s42 → Course · 种子 42</option>
<option value="CourseAvg">D5_avg → CourseAvg · 三个种子</option></select></header>
<p id="summary"></p>
<nav id="groups" aria-label="比较结果"></nav>
<main>
<figure><img id="photo" alt=""><figcaption>
<div class="row"><h2 id="truth"></h2><small id="number"></small></div>
<p id="path"></p>
<div class="row"><button id="prev">上一张</button><span id="index" aria-live="polite"></span>
<button id="next">下一张</button></div><p id="internal" hidden></p></figcaption></figure>
<section>
<div class="pred"><div>融合前 · <span id="baseline"></span><b id="old"></b></div>
<div>融合后 · <span id="fusion"></span><b id="winner"></b></div>
<div>融合后第二名<b id="runner"></b></div></div>
<h2>融合后，第一名的优势来自哪些分支？</h2>
<div class="axis"><span>分支</span><span><span class="neg">← 支持第二名</span>
<span class="pos">支持第一名 →</span></span><span class="value">贡献</span></div>
<div id="chart"></div>
<div class="row total"><b>合计 · 第一名减第二名</b><b id="margin"></b></div>
<small><span id="average" hidden>D1_avg 和 D5_avg 分别取三个随机种子的平均得分。</span>每项贡献等于分支权重乘以这两个类别的得分差。条长按当前图片的最大绝对贡献缩放，合计使用未舍入值。</small>
</section></main>
<footer>四组计数覆盖整个测试集。每组先选入 16×16 贡献图中的案例，再用种子 42 随机补至最多 6 张。行号从划分清单首条样本的 0 开始。</footer>
<script>
const data = __DATA__;
const el = id => document.getElementById(id);
const labels = {D1:'末层', D2:'平均', D3:'注意力', D4:'乘积', D5:'双路径', T8:'传统特征'};
const signed = v => (v > 0 ? '+' : '') + v.toFixed(4);
let ds, photos, cases, pos;
function show(i) {
  pos = (i + cases.length) % cases.length;
  const c = cases[pos], max = Math.max(1e-12, ...c.terms.map(Math.abs));
  el('photo').src = photos[c.row];
  el('photo').alt = c.truth;
  el('truth').textContent = '真类 · ' + c.truth;
  el('number').textContent = '行号 ' + c.row + (c.pinned ? ' · 16×16 贡献图' : '');
  el('index').textContent = '案例 ' + (pos + 1) + ' / ' + cases.length;
  for (const key of ['old','winner','runner','path']) el(key).textContent = c[key];
  const d = c.internal;
  el('internal').hidden = !d;
  el('internal').textContent = d ?
      `D5_s42 的分差为 ${signed(d.margin)}（第一名 ${c.old} − 第二名 ${d.runner}），` +
      `其中平均分支 ${signed(d.mean)}，乘积分支 ${signed(d.product)}，偏置 ${signed(d.bias)}。` : '';
  el('margin').textContent = signed(c.margin);
  el('chart').replaceChildren(...c.terms.map((v,j) => {
    const row = document.createElement('div'), name = ds.branches[j];
    row.className = 'term';
    row.innerHTML = '<span></span><div class="track"><div class="bar"></div></div><span class="value"></span>';
    row.firstChild.textContent = name + ' ' + (labels[name] || (name.startsWith('D5_') ? '新双路径' : '新末层'));
    const bar = row.querySelector('.bar'), color = v < 0 ? 'neg' : 'pos';
    bar.classList.add(color);
    bar.style[v < 0 ? 'right' : 'left'] = '50%';
    bar.style.width = 50 * Math.abs(v) / max + '%';
    row.lastChild.textContent = signed(v);
    if (v) row.lastChild.classList.add(color);
    return row;
  }));
}
function choose(i) {
  cases = ds.groups[i].examples;
  [...el('groups').children].forEach((btn,j) => btn.setAttribute('aria-pressed', i === j));
  el('next').disabled = el('prev').disabled = cases.length < 2;
  show(0);
}
function load() {
  const dataset = data[el('dataset').value];
  el('mode').hidden = !dataset.CourseAvg;
  ds = dataset[el('mode').value] || dataset.Course;
  photos = dataset.photos;
  el('baseline').textContent = ds.baseline;
  el('fusion').textContent = ds.fusion;
  el('average').hidden = ds.fusion !== 'CourseAvg';
  const [fixed, broken, good] = ds.groups.map(g => g.count);
  const pct = n => (100 * n / ds.total).toFixed(2) + '%';
  el('summary').textContent = '测试集 ' + ds.total.toLocaleString() + ' 张　准确率 ' +
      pct(good + broken) + ' → ' + pct(good + fixed) + '　净增正确 ' +
      (fixed > broken ? '+' : '') + (fixed - broken) + ' 张';
  el('groups').replaceChildren(...ds.groups.map((g,i) => {
    const btn = document.createElement('button');
    btn.innerHTML = g.label + '<b>' + g.count.toLocaleString() + '</b>';
    btn.disabled = !g.count;
    btn.onclick = () => choose(i);
    return btn;
  }));
  choose(ds.groups.findIndex(g => g.count));
}
el('dataset').onchange = el('mode').onchange = load;
el('next').onclick = () => show(pos + 1);
el('prev').onclick = () => show(pos - 1);
load();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    content = {ds: collect(Dataset(ds, args.data), args.out) for ds in COUNTS}
    encoded = json.dumps(content, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    dest = args.out / "attribution/private/explorer.html"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")
    print(dest)
