# 图像分类中的两种融合

先比较在什么阶段合并颜色和局部结构，再比较神经网络中的两层特征如何交互。每套数据独立完成 12 个实验，所有方法按同一张图片、同一个标签比较。

| 数据集 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| Food-101 六类 | 4,050 | 450 | 1,500 |
| Imagenette 320 px | 8,522 | 947 | 3,925 |

PJ3 的 CNN 和 ResNet-18 清单逐行一致。沿用原有训练池内的分层验证集，Imagenette 的 `val/` 是测试集。模型拟合只用训练行。每一步按验证准确率、验证宏 F1 依次选代表。宏 F1 是先逐类算 F1 再取算术平均。准确率差按两个正确数之差除以测试总数，乘 100 后以百分点报告。

## 1　先合并特征，还是先分类？

![早期融合与名次融合](../figures/fig1.svg)

**T1 颜色 G**。HSV 按 16 × 4 × 4 分箱，统计整图与四个象限。每区除以该区像素数，整图权重为 0.5，每个象限为 0.125。拼接后逐元素开方，得到 1,280 维向量。

**T2 局部结构 L**。灰度图长边最多 320 像素。SIFT 用关键点附近的梯度方向分布描述局部形状，每张图保留最多 300 个描述子。训练图每张至多抽 16 个描述子，用 MiniBatchKMeans 分批更新 256 个词中心。每个描述子投给最近的中心。整图与四象限各计一次，除以两倍的关键点总数后开方。无关键点的图用零向量。

**T3 与 T4** 在分类前合并信息。每块特征乘以距离权重的平方根后拼接，等价于在核里把各块平方距离加权相加。对训练矩阵 $U$ 的全部元素求方差，$d$ 是总列数。每套配置和每一折分别求 $\gamma$。

$$
K(i,j)=\exp\left[-\gamma\sum_b w_b\lVert f_{ib}-f_{jb}\rVert^2\right],
\qquad \gamma=1/(d\,\mathrm{Var}(U)).
$$

| 方法 | 特征块与距离权重 | 维度 | SVM 的 C |
|---|---|---:|---:|
| T1 | G 1.00 | 1,280 | 16 |
| T2 | L 1.00 | 1,280 | 16 |
| T3 | G 0.65、L 0.35 | 2,560 | 16 |
| T4 Food | G 0.25、L 0.20、HOG 0.20、中心颜色 0.25、LBP 0.10 | 9,884 | 4 |
| T4 Imagenette | G 0.55、L 0.10、密集词袋 0.15、HOG 0.10、VLAD 0.10 | 12,388 | 16 |

HOG 在 64 × 64 灰度图上统计局部梯度方向并进行块归一化，最后对整图向量做 L2 归一化。Food 加入六区 Lab 和中心 HSV，还用半径 1、3 的八邻域比较灰度，统计六区均匀 LBP。Imagenette 在 192 × 192 灰度图的规则网格采两种尺度的 SIFT，做 L1 归一化和开方得到 RootSIFT。每图抽 32 个学习 384 词的密集词袋和 48 中心的 VLAD。VLAD 对每个中心累加描述子与中心的差，分中心归一化，拼接后做带符号开方及整体 L2 归一化。

SVM 在每对类别之间学习最大间隔边界。代码用 `SVC.decision_function` 的 OVR 分数，将一对一投票加上有界的置信度修正。各分支独立排序，最高分排第一，同分取平均名次。

**T5–T7 在分类后合并名次**。T5 读 T1、T2，T6 读 T1、T2、T3，T7 读 T1、T2、T4。即使颜色和局部结构的首选相同，第三路仍然参与。对每个非空分支子集，取该子集给候选类别 $c$ 的最好名次。按 [Mixed Group Ranks](https://doi.org/10.1109/TPAMI.2004.48) 的式（6）计算代价，取代价最小的类。最终并列时按类别序取第一个。

$$
J(c)=\sum_{\emptyset\ne A\subseteq B} w_A\min_{j\in A} r_j(c),\qquad w_A\ge 0.
$$

1. 固定种子 42，把训练集分成分层三折。每轮只在两折上学习词典、核参数和四个 SVM，给剩下的一折打分。
2. 用折外分数生成名次。每张图与每个候选类配成一行，真类为 1，其余为 0。以 $-J$ 为 logit，最小化无截距二元交叉熵。L-BFGS-B 限定系数非负。三个组合器各自拟合 3、7、7 个系数。
3. 用全部训练行重建词典和四个 SVM，应用固定的名次权重。T7 对 T4 衡量增加两路判断的效果。T7 对 T6 同时更换第三个分类器、重估组合权重。

## 2　两层特征怎样交互？

![跨层融合与双路径分类头](../figures/fig2.svg)

每组从相同的随机初始化训练一条 ResNet-18。128 × 128 的输入经 layer3 得到 256 × 8 × 8，经 layer4 得到 512 × 4 × 4。两层各用 1 × 1 卷积混合通道并做批归一化，深层再双线性上采样，得到同为 128 × 8 × 8 的 $X,Y$。D1 只用深层投影。

记 $P$ 为全局平均池化，$N(v)=v/\max(\lVert v\rVert_2,10^{-8})$。设 $A=(X+Y)/2$，$B=X\odot Y$，$a=N(P(A))$，$b=N(P(B))$。每组分类器都接收 128 维的 $h=N(z)$，输出 $Wh+b_{cls}$。

| 方法 | 表示 z | 比较的问题 |
|---|---|---|
| D1 末层 | $P(Y)$ | 保持同样的分辨率和分类头，给出单层基线 |
| D2 平均 | $a$ | 直接保留中层信息是否有益 |
| D3 注意力 | $P(M\odot X+(1-M)\odot Y)$ | 学习权重能否超过等权 |
| D4 乘积 | $b$ | 相同位置的共同响应是否有用 |
| D5 双路径 | $a+b$ | 直接信息和乘法交互能否互补 |

D3 按 [AFF](https://doi.org/10.1109/WACV48630.2021.00360) 式（4），将 $X+Y$ 分别送入局部通路和先池化的全局通路。各经 128 → 32 → 128 的两层投影，中间用 ReLU，响应相加后经 Sigmoid 得到门控 $M$。固定为 0.5 时得到 D2 的平均特征图。

D4 取 [HBP](https://doi.org/10.1007/978-3-030-01270-0_35) 的两层交互，先在每个位置逐通道相乘，再做池化。D5 参考 [Rewrite the Stars](https://doi.org/10.1109/CVPR52733.2024.00544) 的乘法与残差连接，用同一次前向的 $X,Y$ 生成两条路径，各自池化归一化后相加，最后只分类一次。D2、D4 各自独立训练。

**训练与选模**。每张图转为 RGB，用训练集统计的通道均值和标准差归一化。训练时反射填充 8 像素，随机裁回 128，按 0.5 概率水平翻转。固定种子 42，五组复用相同的样本顺序和增强序列。每次 32 张，交叉熵损失，AdamW 训练 24 轮。学习率按余弦从 0.0015 降到 0.0003，权重衰减 0.0001，偏置和批归一化参数免衰减。训练使用 CUDA BF16 混合精度，验证和导出使用 FP32。验证准确率最高的轮次入选，同分取验证损失更低的轮次。重载最佳权重，关闭增强后导出特征。

## 3　如何读结果

`results/<数据集>/<编号>/` 下，`val.csv` 和 `test.csv` 每张图一行。列号从 0 开始，顺序见 `splits/<数据集>/classes.json`。T1–T4 的 `s_*` 为决策分数，`r_*` 为对应名次。T5–T7 的 `s_*` 为正代价，越小越好。D1–D5 的 `s_*` 为 logits，越大越好。混淆矩阵的行是真类，列是预测类。

`results/summary/pairs.csv` 按路径记录每张图的变化。改正数减去新增错误数，就是净增正确数。D5 的两张响应图来自同一次前向，分别在 A、B 的 128 个通道上求均方根，再将 8 × 8 的图双线性插值回原尺寸。每张图单独标明量程。判断哪条路径有用时，查看同一张图上 D2、D4、D5 的预测。

## 4　从样本行到模型

`splits/<数据集>/split.csv` 按训练、验证、测试顺序排列，数据行从 0 编号。训练行的三折编号在 `folds.csv`。下面的路径省略数据集名。

| 入口 | 可复用的数据 |
|---|---|
| `src/features.py` | `features/…/traditional/{train,val,test}.npz` 按各分区原顺序保存 float32 特征块。训练词典在 `encoders/…/centers.npz` |
| `src/traditional.py` | `models/…/traditional/fit.json` 给出各折与最终配置。`T1.npz` 至 `T4.npz` 保存训练行号、类别、核参数、按训练行展开的对偶系数和偏置 |
| `src/mgr.py` | `models/…/mgr/oof.csv` 一行对应一张训练图，T5–T7 的 JSON 按相同顺序列出子集和权重 |
| `src/models.py`、`src/deep.py` | `models/…/deep/<编号>/best.pt` 为完整模型。`features/…/deep/<编号>/features.npz` 中的 row 对应原行号，h 为分类输入，D5 另含 a、b 和两组 8 × 8 响应 A_rms、B_rms |
| `src/evaluate.py`、`src/summary.py` | 根据逐图预测统计指标、配对变化与优选方法。`src/plots.py` 生成逐类差值图和改判案例 |

`features/…/archive/` 单独保存历史特征。PJ2 的 `pj2.npz` 和 `pj2_centers.npz` 按旧方法用训练池（训练和验证）重建，特征按原清单全量排列。PJ3 的 `pj3_cnn.npz` 和 `pj3_resnet18.npz` 来自旧项目，各按 train、val、test 存储 384、512 维向量。PJ4 拟合使用独立的训练行和新词典。

### 实验流程

```text
for (fit, held) in stratified_folds(train, 3):
    codebook = fit_centers(fit)
    oof[held] = train_four_svms(fit, codebook).score(held)
weights = fit_rank_fusion(oof, train.labels)
svms = train_four_svms(train, fit_centers(train))
for split in [val, test]:
    scores = svms.score(split)
    rank_predictions = argmin(rank_cost(scores, weights))

for rule in [last, mean, attention, product, both]:
    model = initialize_resnet18(seed=42, rule=rule)
    for epoch in 1..24:
        train_one_epoch(model, train)
        keep_best(model, val)
    export_features_and_scores(load_best(), augmentation=False)
```
