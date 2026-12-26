# 图像分类中的特征融合

在 Food-101 六类和 Imagenette 320 上，先比较颜色与局部结构的早期、后期融合，再检验 ResNet-18 跨层融合能否进一步减少错误。所有实验沿用 [PJ3 的划分](splits)。

| 测试准确率 | Food-101 六类 | Imagenette |
|---|---:|---:|
| 五块特征早期融合 T4 | 72.13% | 79.06% |
| 三路名次融合 T7 | 72.13% | 79.31% |
| 改进的双路径网络 D5，种子 42 | 83.47% | 89.43% |
| 按种子 42 训练的新网络参与融合 Course | 84.27% | 89.94% |
| 三次训练的分数均值与原网络融合 DeepAvg | **84.93%** | **90.78%** |
| 在上述深度分支中加入传统特征 CourseAvg | 84.80% | 90.75% |

以上实验只使用课程图像。每套数据独立训练三对末层与双路径网络，六次对照中双路径全部领先。排除跨分区相似候选后，六次对照方向不变。

[数据重叠核查](audit/README.md)显示，Imagenette 测试图中有 2,649 / 3,925 张命中 DINOv2 上游 ImageNet-22K 的历史索引。冻结编码器的高分和少样本曲线仅作探索性对照。

[提升与解释](docs/extension.md) · [早期、后期和跨层融合](docs/methods.md) · [基础实验分析](docs/results.md) · [全部扩展指标](extension/analysis/summary.csv) · [PJ2 和 PJ3](legacy/README.md)

![八路分类器如何得到预测，以及每路怎样改变第一名和第二名的分差](docs/fusion.svg)

## 复算结果

下载 [完整代码、特征和权重](https://github.com/eggpig/pj4-image-fusion/releases/download/v2.0/PJ4-6-2-Code-v2.zip)，解压后进入 `PJ4/`。Git 仓库可直接查看代码、图表和逐图结果。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_results.py
python verify_extension.py
```

第一条验证命令检查归档和 24 组基础实验。第二条用缓存特征复算新分类头、融合、逐图预测和配对比较。无需下载原图或预训练模型。

## 从原图训练

在 CUDA 服务器上运行。把 `DATA` 设为包含 [food-101](https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz) 和 [imagenette2-320](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) 的目录。Food 也支持课程版 `food-101-coursework-6classes/images/`。Imagenette 的 `val/` 是测试集。

```bash
DATA=/path/to/data
python run_full.py --data "$DATA" --device cuda --out runs/base
python -m src.refine --data "$DATA" --out runs/new
python run_extension.py --base runs/base --out runs/new --encoders
```

输出写入新目录。最后一条命令的空 `--encoders` 只运行课程数据实验。[预训练对照、作图与离线案例页](docs/extension.md#复现实验)
