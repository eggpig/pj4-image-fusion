# PJ2 和 PJ3 原实验

这里保留前两次作业的程序。两者使用各自的依赖文件，建议分别创建环境。PJ4 的训练和缓存重算直接从仓库根目录运行。

### PJ2

从 `legacy/PJ2` 执行，`DATA` 指向两套课程数据的上一级目录。Food 课程目录应包含 `meta/train.txt`、`meta/test.txt` 和 `images/`。

```bash
python -m pip install -r requirements.txt
python src/image_hsv.py --dataset food101 --data-dir "$DATA/food-101-coursework-6classes"
python src/image_sift.py --dataset imagenette --data-dir "$DATA/imagenette2-320"
python src/image_food_refine.py --data-dir "$DATA/food-101-coursework-6classes"
python src/image_fusion.py --dataset imagenette --data-dir "$DATA/imagenette2-320"
```

### PJ3

从 `legacy/PJ3` 执行。原程序使用 CUDA 12 和 CuPy。保留了重放五层 CNN 所需的检查点、预测和清单，脚本会训练 ResNet-18。传入课程数据目录和一个新的输出目录，两者均为绝对路径。若使用 fast.ai 的 Food 镜像，先运行 `python prepare_food.py --data "$DATA"` 生成课程目录。

```bash
python -m pip install -r requirements.txt
bash reproduce.sh "$DATA" "$OUT"
```

历次测试结果见 [history.csv](../results/history.csv)。完整包的 `features/<数据集>/archive/` 保存两次作业的特征。PJ2 用历史训练池重建，PJ3 直接取自旧包。
