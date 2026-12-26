# 复现核查

基于 [PJ4 v2.0](https://github.com/eggpig/pj4-image-fusion/tree/86e72abd1c64e104933c3d118e0163a7053b2716)。当次检查中，代码包清单内的 554 个文件全部通过大小和 SHA-256 核对。

## 只核对表格

在本目录执行 `python3 scripts/check.py` 即可。脚本只用 Python 标准库，从逐图记录重算关键分子、分母，检查来源分组与归档复算记录，按三个种子统计 D5 相对 D1 的平均增益和样本标准差。

## 从原图复核

在支持 BF16 的 CUDA 服务器上解压 [完整代码包](https://github.com/eggpig/pj4-image-fusion/releases/download/v2.0/PJ4-6-2-Code-v2.zip)。进入解压后的 PJ4，使用 Python 3.11。DATA 下放 food-101 或 food-101-coursework-6classes 其中一个目录，以及 imagenette2-320。将下列脚本路径指向核查包。

```bash
python -m pip install -r requirements-transfer.txt
export DATA=/path/to/data
export OUT="$PWD/runs/audit"
bash /path/to/audit/scripts/run.sh
```

脚本为本次重算单独建立输出目录。它会下载并校验公开清单，流式读取 22K 的两个 CSV，只保留十类相关行。支持指定 WEIGHTS 目录，使用其中的 facebook/dinov2-base 和 google/siglip2-base-patch16-224。省略时从 Hugging Face 下载固定版本，权重与版本见 [transfer.py](https://github.com/eggpig/pj4-image-fusion/blob/v2.0/src/transfer.py#L15-L38)。预训练模型保持冻结，重新拟合下游分类头及校准权重。若只看现成结果，直接读 results 即可。

## 证据与字段

- [source_check.py](scripts/source_check.py) 重建分区并比对类别及完整图片编号。[ilsvrc.py](scripts/ilsvrc.py) 只读取 Caffe 的三个文本成员。[index22.py](scripts/index22.py) 核验原始文件哈希。source_ids.csv 的 fall11_index 空白表示未命中，原始验证集标记用 ilsvrc_val。mean_rgb_abs_diff 以每通道 0–255 计算，aspect_ratio_rel_diff 为两者宽高比之商与 1 的绝对差。
- [pairs.py](scripts/pairs.py) 比较跨分区的文件字节、解码像素和尺寸。候选条件为像素相同、dHash 汉明距离 ≤4、原图或镜像 pHash 距离 ≤8、任一中心化特征余弦 ≥0.95，或在候选及两种特征各自的最近邻中找到至少 8 个局部几何匹配内点。第一轮 SIFT 最长边 320，Lowe 比率 0.72，RANSAC 重投影阈值 3 像素。centered 目录下的 files、geometry、pairs 分别为逐图指纹、几何筛查、入选候选对。i 与 j 是从 0 开始的全局行号，i 在较晚分区，j 在较早分区。
- [align.py](scripts/align.py) 对第一轮内点 ≥8 的候选放大检查尺度至最长边 480，计算相似变换后能覆盖的区域、灰度相关与高频细节相关。strong 表示像素相同，或内点 ≥20、覆盖 ≥50%、灰度相关 ≥0.90 且细节相关 ≥0.85。geometry40 另纳入第一轮内点 ≥40 的候选。规则有漏检和误检，按图去重计数，不能把筛出的张数等同于重复张数。
- [sensitivity.py](scripts/sensitivity.py) 使用固定预测，minus 前缀表示从测试侧排除，full 表示原测试集。accuracy 和 Wilson 区间以 0–1 表示。区间只描述二项抽样波动，未包含模型选择和来源相关性。[prune.py](scripts/prune.py) 保持测试集，用候选对的 j 列排除较早分区样本后重新拟合。changed 表示相对归档的改判数。分数变化以本次未排除样本的复算为基准。
- [course.py](scripts/course.py) 核对模型选择和检查点。[blind.py](scripts/blind.py) 打乱各分区并重新编码。[replay.py](scripts/replay.py) 独立复算核岭和校准，并以种子 0–4 打乱训练标签。原归档 controls.csv 使用缓存特征和原有实现，数值与本次重提后的负对照有百分之一个百分点左右的差别。

原训练代码可定位到 [传统特征及折外拟合](https://github.com/eggpig/pj4-image-fusion/blob/v2.0/src/traditional.py#L131-L201)、[随机初始化](https://github.com/eggpig/pj4-image-fusion/blob/v2.0/src/models.py#L37-L47)、[训练及验证选轮](https://github.com/eggpig/pj4-image-fusion/blob/v2.0/src/refine.py#L63-L118)、[核岭与验证集融合](https://github.com/eggpig/pj4-image-fusion/blob/v2.0/src/combine.py#L130-L188)。
