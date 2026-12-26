# 从头训练的双路径融合

[实验简报 PDF](results/report.pdf) · [离线 HTML](results/report.html) · [选型与评价规则](PROTOCOL.md) · [冻结记录](results/locked.json) · [完整统计](results/summary.json)

**先看简报。** 第 1 页是与 DeepAvg 的成对比较，第 2 页看验证集如何选出方案，第 3 页定位具体类别。报告保留原测试划分。两个测试集在旧版本中已经评估过，本轮用验证集独立选型，不能把旧测试集称为全新盲测集。

## 为什么两套数据选了不同的方案

| 验证集 | 入选方案 | 判对 | 同分方案 | 校准后交叉熵 |
|---|---|---:|---|---:|
| Food 六类 | 三尺度整图平均 | 391 / 450 | 192 单尺度 | **0.4108** 对 0.4238 |
| Imagenette | 224 单尺度 | 917 / 947 | 多尺度加五裁切 | **0.1278** 对 0.1310 |

两套都按同一条规则打破平局。Food 的多尺度加五裁切虽然交叉熵更低，但只判对 389 张。旧 DeepAvg 在两个验证集分别判对 376 和 881 张。两个入选方案都只使用新训练的三个 D5，未混入旧网络。测试前的选择可查[冻结提交](https://github.com/eggpig/pj4-image-fusion/commit/f08509958768f185f555570457c39cef1321794a)。

## 改了什么

沿用 D5 的跨层相加和逐位置相乘。中层特征提供更细的空间网格，末层特征提供类别信息。相加分支保留两层信息，乘积分支强调对齐位置的共同响应。两路分别池化、归一化，再相加送入线性分类头。

训练时保留一份 224 像素的图像缓存，每批从中随机取景，降低反复缩放的损耗。80 轮按 40 / 28 / 12 分为三个阶段，输入边长从 128 增至 160 和 192。最后十轮停用 CutMix，让模型重新适应完整图像。分别训练三次，按种子 42、7、2026 等权平均。测试差值反映整套训练与推理流程的变化，不能单独归因于某一项增强。

多尺度取 160、192、224 三个整图的平均。五裁切取四角和中心，整图与裁切两组各占一半。所有视角均纳入水平翻转。组合名称中的“旧”表示旧版 DeepAvg 在按验证集标准差统一尺度后的权重。旧模型的 11 份逐图分类分数在仓库中，全部来自随机初始化的课程模型，不需要下载任何外部预训练权重。

## 复算公开结果

在仓库根目录使用 Python 3.11。第一条命令安装基础依赖。第二条命令从验证集原始分数重做选型，并从入选方案的分数复算逐图测试预测、宏 F1、配对区间和改判数。无需原图。

```bash
python -m pip install -r requirements.txt
python -m experiment.verify
```

[本轮完整包](https://github.com/eggpig/pj4-image-fusion/releases/tag/v3.0)额外带有六个最优检查点和隐藏特征。解压后进入 PJ4 目录，执行 `python -m experiment.verify --full` 还能用分类头从隐藏特征还原验证和测试分数。特征按 split.csv 各分区内的行序存放，前两维为种子、图片，末维是 128 维表示。训练集额外导出 192 像素整图表示备查，验证集包含全部候选视角，测试集只记录入选视角。

## 在 CUDA 服务器上重跑

DATA 下放 `food-101/images` 和 `imagenette2-320/{train,val}`。显卡需要支持 BF16。从训练到选型只读取训练和验证图片。每次重跑使用新的 OUT 目录。

```bash
DATA=/path/to/data
OUT=runs/progressive
python -m experiment.train food101 --data "$DATA" --out "$OUT"
python -m experiment.train imagenette --data "$DATA" --out "$OUT"
python -m experiment.select --data "$DATA" --out "$OUT"
```

先保存程序输出的 locked.json 及其 SHA-256。两套数据的入选方案、基线权重、模型与源文件摘要都在这份文件中。固定后执行一次最终评价，下方命令从已保存的冻结文件读取摘要。

```bash
SHA=$(python -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$OUT/locked.json")
python -m experiment.evaluate --data "$DATA" --out "$OUT" --sha256 "$SHA"
python -m experiment.verify --out "$OUT" --full
python -m experiment.report "$OUT"
```

重算已有结果使用 verify。重新训练会因 GPU 数值运算出现差异。每个种子的 history.json 记录每轮输入尺寸、训练损失与验证结果。验证集既用于选轮次，也用于方案比较。测试集只计算固定基线与入选方法。predictions.csv 中的 candidate 是上一轮图像审计的宽松相似标记。该标记曾参考外部特征近邻，仅读取它做固定预测的附加复算，不影响训练、校准、选型或原测试分数。

[Food 逐图判别](results/food101/predictions.csv) · [Imagenette 逐图判别](results/imagenette/predictions.csv) · [课程数据重叠核查](../audit/README.md)
