# 图像分类中的特征融合

只用课程图像从头训练，Food-101 六类和 Imagenette 320 的测试准确率分别达到 **91.40%** 和 **94.78%**。沿用 [PJ3 的划分](splits)，只在验证集选轮次和推理方案。

[完整实验报告 PDF](report/PJ4.pdf) · [验证集消融](ablation/README.md) · [v3 选型与复现](experiment/README.md) · [代码、权重与特征](https://github.com/eggpig/pj4-image-fusion/releases/tag/v3.0)

| 测试准确率 | Food-101 六类 | Imagenette |
|---|---:|---:|
| 五块特征早期融合 T4 | 72.13% | 79.06% |
| 三路名次融合 T7 | 72.13% | 79.31% |
| 改进的双路径网络 D5，种子 42 | 83.47% | 89.43% |
| 按种子 42 训练的新网络参与融合 Course | 84.27% | 89.94% |
| 三次训练的分数均值与原网络融合 DeepAvg | 84.93% | 90.78% |
| 在上述深度分支中加入传统特征 CourseAvg | 84.80% | 90.75% |
| 逐步提高训练分辨率的 D5，三个种子等权平均 | **91.40%** | **94.78%** |

相较 DeepAvg，Food 多判对 97 张（+6.47 个百分点），Imagenette 多判对 157 张（+4.00 个百分点）。Food 选用 160、192、224 三种整图尺寸，Imagenette 选用 224。两套方案都在本轮测试前[一起锁定](https://github.com/eggpig/pj4-image-fusion/commit/f08509958768f185f555570457c39cef1321794a)。这次比较沿用旧版已评估的测试集。

## 提升来自哪里？

在原验证集上补跑七组对照，每组使用三个种子。统一以 192 推理，Food 从固定 128 改成渐进训练，平均提高 2.22 个百分点。Imagenette 的增强策略升级提高 1.09 个百分点。EMA 的优势集中在训练前期。原测试成绩保持不变。

![训练设置对验证准确率的影响](ablation/results/effects.svg)

[42 次训练与复算命令](ablation/README.md) · [各组准确率和时间](ablation/results/training.csv) · [训练前固定的比较规则](ablation/PROTOCOL.md) · [报告 HTML 源文件](report/index.html)

## 复算 v3.0

在仓库根目录使用 Python 3.11。以下命令会从保存的分类分数重做验证集选型，复算测试集逐图预测、宏 F1 和准确率差的区间。

```bash
python -m pip install -r requirements.txt
python -m experiment.verify
```

下载 v3.0 压缩包并进入 `PJ4/` 后，用 `python -m experiment.verify --full` 可进一步核对六份权重和隐藏特征。

## 基础实验与对照

[数据重叠核查](audit/README.md)显示，Imagenette 测试图中有 2,649 / 3,925 张命中 DINOv2 上游 ImageNet-22K 的历史索引。冻结编码器的高分和少样本曲线仅作探索性对照。

[提升与解释](docs/extension.md) · [早期、后期和跨层融合](docs/methods.md) · [基础实验分析](docs/results.md) · [全部扩展指标](extension/analysis/summary.csv) · [PJ2 和 PJ3](legacy/README.md)

![八路分类器如何得到预测，以及每路怎样改变第一名和第二名的分差](docs/fusion.svg)

## 复算 v2.0 基础实验

下载 [PJ2、PJ3 和 PJ4 基础实验的代码、特征与权重](https://github.com/eggpig/pj4-image-fusion/releases/download/v2.0/PJ4-6-2-Code-v2.zip)，解压后进入 `PJ4/`。Git 仓库可直接查看代码、图表和逐图结果。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_results.py
python verify_extension.py
```

第一条验证命令检查归档和 24 组基础实验。第二条用缓存特征复算新分类头、融合、逐图预测和配对比较。无需下载原图或预训练模型。

## 从原图训练 v2.0

在 CUDA 服务器上运行。把 `DATA` 设为包含 [food-101](https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz) 和 [imagenette2-320](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) 的目录。Food 也支持课程版 `food-101-coursework-6classes/images/`。Imagenette 的 `val/` 是测试集。

```bash
DATA=/path/to/data
python run_full.py --data "$DATA" --device cuda --out runs/base
python -m src.refine --data "$DATA" --out runs/new
python run_extension.py --base runs/base --out runs/new --encoders
```

输出写入新目录。最后一条命令的空 `--encoders` 只运行课程数据实验。[预训练对照、作图与离线案例页](docs/extension.md#复现实验)
