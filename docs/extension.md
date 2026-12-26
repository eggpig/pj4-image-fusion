# 跨层融合在哪些情况下有效？

两套数据沿用相同的实验规则。Food 六类使用 4,050 张训练、450 张验证、1,500 张测试图。Imagenette 使用 8,522、947、3,925 张。以下主实验均从头训练，外部预训练单列。

正文结论以从头训练的对照为准。排除跨分区的宽松相似候选后，双路径相对末层网络的三种子平均增益仍为 Food +3.24、Imagenette +1.37 个百分点。原划分、排除规则及模型复算见[数据重叠核查](../audit/README.md)。

## 1　先看整体变化

**只对三次双路径预测取平均，D5_avg 就有 84.73% 和 90.75%。** 再加入其他深度模型，Food 只多判对 3 张，Imagenette 只多判对 1 张。若重点是解释融合，CourseAvg 同时保留了传统分支及其逐图贡献。

[主表 PDF](../extension/figures/scores.pdf) · [全部指标](../extension/analysis/summary.csv)

| 方法 | Food 准确率 | 宏 F1 | Imagenette 准确率 | 宏 F1 |
|---|---:|---:|---:|---:|
| 五块早期融合 T4 | 72.13% | 0.7215 | 79.06% | 0.7903 |
| 原乘积 D4 | 69.33% | 0.6944 | 83.44% | 0.8330 |
| 原双路径 D5 | 70.53% | 0.7046 | 82.60% | 0.8247 |
| 原网络与传统特征 BaseMix | 77.40% | 0.7738 | 86.22% | 0.8618 |
| 新双路径 D5_s42 | 83.47% | 0.8347 | 89.43% | 0.8944 |
| 原网络与新网络 DeepMix | 83.67% | 0.8368 | 90.19% | 0.9018 |
| 再加入传统特征 Course | 84.27% | 0.8426 | 89.94% | 0.8995 |
| 三次新双路径的分数均值 D5_avg | 84.73% | 0.8474 | 90.75% | 0.9076 |
| 三次均值与原网络 DeepAvg | 84.93% | 0.8494 | 90.78% | 0.9077 |
| 再加入传统特征 CourseAvg | 84.80% | 0.8481 | 90.75% | 0.9075 |

旧版测试最高值为 Food 的 T4、T7（并列）和 Imagenette 的 D4。以 T4 和 D4 为历史参照，Course 分别改正 241 和 338 张，同时新增 59 和 83 个错误，净增 **182 和 255 张**。把新网络的三次分数取平均后，CourseAvg 相对各自历史参照的净变化为 Food +190 张（+12.67 [10.47, 14.87] 个百分点）、Imagenette +287 张（+7.31 [6.32, 8.33] 个百分点）。历史最高值仅用于回顾。两套数据采用同一套融合流程。

[逐图比较](../extension/analysis/paired.csv) 中的差值以百分点计。对固定的两套预测，在真类内成对重采样 10,000 次，取第 2.5 和第 97.5 百分位。双侧精确 McNemar 检验仅用改正与新增错误数。各项比较为探索性分析。区间反映测试图片的抽样波动，训练波动另按三个种子报告。

## 2　提升来自训练方法，还是跨层融合？

原始 D5 把中层和末层对齐到 8×8，分别取平均与逐位置乘积，再将两路归一化并相加。新网络去掉首个最大池化，保留 16×16 中层网格。输入仍为 128×128。采用缩放裁剪、翻转、亮度与对比度扰动、CutMix 和标签平滑。AdamW 配合单周期学习率训练 40 轮，批量 64。用指数滑动平均权重在验证集选轮次，准确率并列时取交叉熵较低者。推断取原图和水平翻转图的 128 维向量均值。

整套改进把 D5 的测试准确率从 70.53% 提到 83.47%，从 82.60% 提到 89.43%（种子 42）。这同时改变了空间分辨率、训练和推断。为分离跨层结构的作用，另用相同训练设置对照只读末层的 D1 与双路径 D5。

| 数据集 | 种子 | 新 D1 | 新 D5 | D5 − D1（百分点） |
|---|---:|---:|---:|---:|
| Food 六类 | 42 | 78.80% | 83.47% | +4.67 |
| Food 六类 | 7 | 81.00% | 83.27% | +2.27 |
| Food 六类 | 2026 | 81.27% | 83.87% | +2.60 |
| Imagenette | 42 | 88.41% | 89.43% | +1.02 |
| Imagenette | 7 | 89.02% | 90.04% | +1.02 |
| Imagenette | 2026 | 88.15% | 90.27% | +2.11 |

三个种子的配对增益按均值 ± 样本标准差报告，Food 六类为 +3.18 ± 1.30，Imagenette 为 +1.38 ± 0.63 个百分点。种子 42 时，Food 上改正 114 张、新增错误 44 张，增益的 95% 区间为 [3.07, 6.33]。Imagenette 对应 132 张、92 张和 [0.28, 1.76]。上表按次计算准确率，D1_avg、D5_avg 则先对三次训练的类别分数取均值，再预测类别。

![不同组件对同一批测试图的影响](../extension/figures/paired.svg)

## 3　传统特征什么时候值得加入？

四个 SVM 的原始多类分数包含票数和压缩后的分类间隔。令 δ = s − round(s)，可恢复间隔和 t = 3δ / (1 − 3|δ|)。在训练集三折折外预测上，用四组 s 和四组 t 拟合非负权重，得到 T8。T8 单独使用时只取得 71.53% 和 78.70%，两套数据均略低于 T4。

融合时，每个分支先减去本图各类得分的均值，再除以其在校准集上的标准差。以多类交叉熵加 0.001 ‖w‖² 为目标，使用 L-BFGS-B 求非负系数。输出权重已折算回原始得分尺度。逐图中心化只减去所有类别共享的常数，不改变分类和分差。网络融合用验证集校准，该集合也用于选择训练轮次。

| 对照 | 增加 T8 后 Food 变化 | Imagenette 变化 |
|---|---:|---:|
| 原始五网络 Cal5 → BaseMix | +4.60 [3.07, 6.20] | +1.50 [0.87, 2.14] |
| 加入新网络 DeepMix → Course | +0.60 [−0.27, 1.47] | −0.25 [−0.61, 0.10] |
| 三次得分平均 DeepAvg → CourseAvg | −0.13 [−1.07, 0.80] | −0.03 [−0.31, 0.25] |

原始网络的错误与传统特征有明显互补性。换用更强的网络后，T8 在 Food 上改正 27 张、又改错 18 张，在 Imagenette 上改正 21 张、又改错 31 张。两组区间都跨过零。只看准确率还会漏掉一处差异，Imagenette 的平均负对数似然从 0.307 降至 0.300，说明真实类别获得的对数概率平均有所提高。

三次训练平均后，T8 加入 DeepAvg 再校准，Food 和 Imagenette 分别少判对 2 张和 1 张，但负对数似然从 0.446、0.291 降至 0.432、0.286。这说明正确类别的平均对数概率提高，未必能让更多图片的第一名发生正确翻转。

上述对照每次都重新拟合权重。`_dropT8` 另做固定权重的检查，只从已训练的总分中减去 T8。固定权重时，加入 T8 在 Food 和 Imagenette 的净增正确数依次为 BaseMix 的 +71、+63 张，Course 的 +9、−8 张，CourseAvg 的 +1、−5 张。其中，Imagenette 的 CourseAvg 去掉 T8 后得到 90.88%，比完整方案多对 5 张。这是解释已训练模型的消融结果。

## 4　从一张图解释到全部判断

对总分最高的类别 a 与第二名 b，每路贡献等于 **权重 × 该路对 a、b 的得分差**。正值支持 a，负值支持 b。所有贡献之和严格对应最终分差。分支的原始量纲不同，直接比较权重大小会误读它们的作用。

**链锯为何被纠正？** Imagenette 清单第 10802 行（从 0 开始）是真实链锯。新 D5 把录音机排在链锯前面。按“录音机减链锯”计，平均路径贡献 +0.7455，乘积路径贡献 −0.8055，偏置 +0.1977，录音机仍领先 0.1376。把平均路径关掉，预测变回链锯。

换到 Course，比较方向变为“链锯减录音机”。D4 贡献 +0.4738，T8 贡献 +0.2003，其他分支合计 −0.4634。最终链锯领先 0.2107 分。**反例**是 Food 第 4809 行的塔可。T8 支持塔可，但新 D5 给金枪鱼塔塔的正贡献达到 1.0478，融合仍然判错。

**空间贡献怎样计算？** 设归一化的平均、乘积向量为 u、v，分类器前两行之差为 q（按预测排名取行），偏置差为 b。单视角分差为 g × [qᵀu / ‖u+v‖ + qᵀv / ‖u+v‖ + b]。原模型 g = 1，新模型 g = 6。把全局均值展开到每个位置，保留两次归一化的分母，即可得到有符号贡献图。新模型先将翻转视角映射回原坐标，再取两个视角的均值。5,425 张新 D5 测试图的分差重建最大绝对误差为 1.91 × 10⁻⁶。

![固定模型，比较遮掉平均路径和乘积路径造成的准确率损失](../extension/figures/paths.svg)

**路径依赖发生了变化。** Imagenette 上，原 D5 去掉平均路径损失 7.62 个百分点，去掉乘积路径损失 4.08 个百分点。新 D5 的对应损失变为 3.54 和 18.50 个百分点。新 D5 的两路在 988 张 Imagenette、353 张 Food 图上支持相反的类别。这里固定模型、重新归一化剩余路径，衡量推断时对某一路的依赖。独立训练的结构差异见第 2 节。

[逐路贡献](../extension/evidence) · [新双路径逐图分解](../extension/attribution/refined) · [原版分解](../extension/attribution/summary.csv)

## 5　探索性对照 · 冻结外部编码器

**上游数据存在重叠风险。** 3,925 张 Imagenette 测试图中有 2,649 张的类别和文件名命中 ImageNet-22K 历史索引，其中 2,646 张的宽高比和平均颜色也相符。[DINOv2 论文表 15](https://arxiv.org/pdf/2304.07193#page=30)列出直接纳入的 ImageNet-22K。[SigLIP 2 的 WebLI](https://huggingface.co/google/siglip2-base-patch16-224#training-data) 缺少可核查的逐图训练清单。以下分数仅描述冻结表征的迁移表现，少样本数只统计下游使用的标签。

冻结 [DINOv2-B](https://huggingface.co/facebook/dinov2-base) 和 [SigLIP 2-B](https://huggingface.co/google/siglip2-base-patch16-224) 的图像编码器，分别输入 336 和 224 像素图像。拼接归一化的全局向量与平均图块向量，合并原图和水平翻转图，再归一化。保留相同训练、验证、测试清单。

| 冻结编码器与分类头 | Food 六类 | Imagenette |
|---|---:|---:|
| DINOv2 与类均值原型 | 98.00% | 99.24% |
| DINOv2 与核岭回归 | 99.53% | 99.80% |
| SigLIP 2 与类均值原型 | 98.60% | 99.41% |
| SigLIP 2 与核岭回归 | 99.27% | 99.77% |
| 两个核岭分类器等权平均 | 99.47% | 99.87% |
| 两个核岭分类器经验证集校准 | 99.47% | 99.87% |

用训练均值中心化并归一化特征。原型法选择余弦相似度最高的类别中心。核岭回归使用 K(x,y) = exp(2(xᵀy − 1))，解线性方程 (K + 0.25 I) A = Y，预测为 K(测试, 训练) A。Y 是训练类别的独热编码。等权与校准两种融合的准确率相同。与 DINOv2 单独使用相比，校准融合在 Food 少判对 1 张，Imagenette 多判对 3 张。进一步加入 Course 后，两套测试集的正确数都没变。

![标注量曲线，阴影为五次抽样的一个样本标准差](../extension/figures/labels.svg)

每类随机抽 1、4、16、64 张，使用相互嵌套的训练子集。只用抽中的图片估计均值并拟合分类头，等权融合不使用验证标签。五次抽样中，每类从 1 张增到 4 张，Food 的平均准确率从 **90.27% 提至 98.76%**，标准差从 7.19 降至 0.12 个百分点。Imagenette 从 **95.45% 提至 99.34%**。五次抽样中，增加下游标注后波动减小。

**复核结果。** 两套冻结编码器均从原图按分区打乱重提特征。独立重算的四组预测全部与归档相符。Food 发现一对跨训练与测试的像素重复，以及一对高度吻合的裁切图。移除训练及验证侧的宽松相似候选后，重新拟合两个核岭分类器和融合权重，Transfer 仍判对 1,492/1,500 和 3,920/3,925 张。这个检查只覆盖课程内的重叠。详见[核查记录](../audit/README.md)。

[逐次抽样](../extension/analysis/shots.csv) · [乱标与重排](../extension/analysis/controls.csv) · [像素重复](../extension/analysis/duplicates.csv) · [剔除后的结果](../extension/analysis/sensitivity.csv)

## 参考工作与对应实验

- [Bendou 等，ProKeR，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Bendou_ProKeR_A_Kernel_Perspective_on_Few-Shot_Adaptation_of_Large_Vision-Language_CVPR_2025_paper.pdf)。参考 §3.5 的核方法，用零先验核岭分类器研究标注量，省去原文的零样本预测先验。
- [Yang 等，Verbalized Representation Learning，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_Verbalized_Representation_Learning_for_Interpretable_Few-Shot_Generalization_ICCV_2025_paper.pdf)。取多分类器软投票作为对照，比较等权和验证集校准，再对每张图分解分差。
- [Zhu 等，Interpretable Image Classification，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Interpretable_Image_Classification_via_Non-parametric_Part_Prototype_Learning_CVPR_2025_paper.pdf)。原文学习局部部件原型。本实验保留更简单的整图类别原型和最近训练图作为参照，位置解释直接从双路径判别分数计算。

[三篇文献的 BibTeX](extension.bib) · [CCF 人工智能会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)

## 复现实验

使用 Python 3.11、PyTorch 2.7.1，在支持 BF16 的 CUDA 设备上训练。先执行 README 中的原图训练命令。以下命令沿用同一个 `DATA`、`runs/base` 和 `runs/new`。提取迁移特征时会下载固定版本的公开权重并核对 SHA-256。

```bash
python -m pip install -r requirements-transfer.txt
python -m src.transfer --data "$DATA" --out runs/new
python -m src.study --data "$DATA" --out runs/new --encoders
python run_extension.py --base runs/base --out runs/new
python -m src.study --out runs/new
python -m src.attribution --data "$DATA" --base runs/base --extension runs/new
python -m src.attribution --data "$DATA" --refined --extension runs/new
python -m src.extension_plots --out runs/new
python -m src.explorer --data "$DATA" --out runs/new
```

`analysis/` 存放准确率、宏 F1、负对数似然、十个等宽区间的校准误差、逐类召回率和逐图预测。原始 SVM 与核岭得分的尺度不同，概率指标按各行原分数做 softmax。拟合权重见各数据集的 `weights.json`。`evidence/` 保存每个分类器的分差贡献和迁移特征的最近邻。`attribution/` 保存路径分解。含缩略图的离线页在 `attribution/private/explorer.html`。
