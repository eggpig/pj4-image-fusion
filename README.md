# 图像分类中的特征融合

在 Food-101 六类和 Imagenette 320 上，比较两种做法。T1–T7 研究颜色与局部结构在分类前合并，还是在分类后合并名次。D1–D5 比较同一条 ResNet-18 中的末层、跨层平均、注意力、乘积和双路径。

![两套测试集上的准确率与宏 F1，各组列内最高值加粗](figures/results.svg)

Food 六类的五块早期融合和名次融合并列最高（72.13%），Imagenette 的跨层乘积最高（83.44%）。表中加粗各组测试最高值。选模依次比较验证准确率、宏 F1，仍同分取编号靠前者。

[实验分析](docs/results.md) · [方法与公式](docs/methods.md) · [逐图改判](results/summary/paired_changes.csv) · [逐类变化](figures/fig3.svg) · [PJ2 和 PJ3](legacy/README.md)

## 复算已有结果

下载 [PJ4-6-2-Code.zip](https://github.com/eggpig/pj4-image-fusion/releases/download/v1.0/PJ4-6-2-Code.zip) 后解压，进入 `PJ4/`。完整包附带特征、词典和权重。Git 仓库保留源码、划分、逐图预测和汇总表。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_results.py
```

验证程序在 CPU 上用保存的特征和分类器复算 24 组结果，核对逐图分数、类别、混淆矩阵和汇总表。单独复算两组并保留输出可用以下命令。

```bash
python run_cached.py --dataset food101 --ids T7 D5 --out replay
```

## 从原图训练

把 `DATA` 设为两套图像的上级目录。程序沿用 [PJ3 的划分清单](splits)，只读取清单中的文件。

```text
data/
├── food-101/images/<类别>/*.jpg
└── imagenette2-320/{train,val}/<类别>/*.JPEG
```

[Food-101](https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz) 也可用课程目录 `food-101-coursework-6classes/images/`。[Imagenette](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) 的 `val/` 是测试集。

```bash
DATA=/path/to/data
python run_full.py --data "$DATA" --device cuda --out runs/all
python run_full.py --data "$DATA" --dataset imagenette --ids D5 --device cuda --out runs/d5
```

每条命令写入新目录。完整运行会生成 `features/`、`encoders/`、`models/`、`results/` 和 `figures/`。完整包可另用 `python verify_results.py --data "$DATA"` 在训练设备上抽查原图到特征的计算。

实测环境为 Python 3.11、PyTorch 2.7.1、CUDA 12.8 和 RTX 4090。两套数据的传统方法共计约 8 分钟，10 个深度模型的训练时间相加约 24 分钟。每次完整运行预留 2 GB 输出空间，原图和 Python 环境另计。[逐模型耗时](results/summary/training.csv)
