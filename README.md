# IA-CNN · CIFAR-10 长尾分类实验

IA-CNN 按类计算训练样本的交叉熵，从少数类的高损失样本中抽取增强来源，同时对多数类做无放回下采样。可比较随机增强、难例增强和类别加权训练。历史图表保存在 `图像/`，仅记录早期实验，未在本次离线测试中复现精度。

## 安装与运行

Python 3.11 或 3.12。以下命令从仓库根目录执行，虚拟环境放在仓库外。依赖可预先放入本地 wheel 目录，用 pip 的 `--no-index --find-links` 安装。

```bash
python3 -m venv ../ia-cnn-env
. ../ia-cnn-env/bin/activate
python -m pip install -e '.[dev]'
ia-cnn --help
```

核心依赖为 NumPy 和 Pillow。`.[train]` 提供 TensorFlow，`.[plot]` 提供 Matplotlib，`.[demo]` 用于随机欠采样演示，`.[stl,plot]` 用于已有的本地 STL-10。训练或显示图表可安装 `.[train,plot]`。脚本不会下载数据。

## 数据约定

准备本地数值 NPZ。标准训练键为 `x_train_lt/y_train_lt`，也接受 `x_train/y_train`、`X_train_subset/y_train_subset` 或 `x/y`。可附加 `x_val/y_val` 及 `x_test/y_test`（兼容 `X_test`）。每个分区仅使用一组键。

图像形状为 `(N,32,32,3)`。uint8 按 255 归一化一次，浮点输入须已在 [0,1] 内。标签为 0–9 的整数、单列或严格独热编码。缺类可评估，按十类采样要求每类有样本，分层切分要求每类至少两个。目标每类最多 10000 张。请用原始数据重新生成旧版混合像素尺度的增强集。

仅用合成数据即可试跑首个流程。

```bash
python - <<'PY'
import numpy as np
rng = np.random.default_rng(7)
x = rng.integers(0, 256, (100, 32, 32, 3), dtype=np.uint8)
np.savez("sample.npz", x_train=x, y_train=np.repeat(np.arange(10), 10))
PY
ia-cnn long-tail --data sample.npz --sizes 10 10 10 10 10 8 6 5 4 2 --output outputs/lt.npz
ia-cnn balance --data outputs/lt.npz --target 8 --seed 42 --output outputs/random.npz
ia-cnn inspect --data outputs/random.npz
```

长尾默认上限为前五类各 8000，其后各 200、100、50、20、10，按实际库存截断。默认从训练数据重新分出 20% 验证集，并保留测试集。先切分再增强，避免同一来源的图片进入不同分区。所有输出需使用新文件名。

## CNN 与难例采样

```bash
ia-cnn train --data outputs/lt.npz --epochs 1 --output outputs/base.npz
ia-cnn balance --data outputs/lt.npz --weights outputs/base.npz --top-k 2 --target 8 --output outputs/hard.npz
ia-cnn train --data outputs/hard.npz --weights outputs/base.npz --epochs 1 --output outputs/tuned.npz
ia-cnn evaluate --data outputs/hard.npz --split val --weights outputs/tuned.npz
```

- 基线使用 32、64、128 通道的三组卷积与最大池化、128 单元全连接层和十类 softmax，优化器为 Adam。`--regularized` 加入 BatchNorm 与 Dropout，加载权重时需保持一致。`--weighted` 按训练类频数反比加权。新权重不保存优化器状态。
- `balance` 也接受 `--predictions scores.npz`，其中 `probs` 是与训练行一一对应的十类概率矩阵。默认选同类损失最大的两个候选，样本不足则取全部。无预测时从本类随机抽取。增强使用旋转、翻转、亮度、对比度、饱和度和色相变换。`--legacy` 使用小角度旋转、翻转、模糊和亮度调整。Pillow 插值与原框架的逐像素结果可能不同。
- `train --entropy-target N` 先用最小类规模的平衡子集预训练，再按损失增强并训练，每阶段各运行指定轮数。优先评估测试集，无测试集则使用验证集。报告中的逐类交叉熵使用 0.1 标签平滑，缺类为 null，零分母的指标记为 0。随机种子默认 42，跨硬件训练结果可能有差异。

## 旧脚本与迁移

保留 `源代码/` 下原脚本名。可运行 `python 源代码/main.py --help` 或 `python 源代码/balanced.py --data sample.npz --output outputs/example.npz`。路径相对启动目录，可由 CLI 覆盖。早期自动下载改为提供本地 `cifar10.npz`。实验二外部验证集使用独立来源的 `x/y`，切勿用训练子集作为独立评估依据。

禁用 PKL。原 H5 转换脚本改为导出数值权重，例如 `ia-cnn convert --trust-h5 --weights trusted.h5 --output outputs/weights.npz`。仅使用来源可信且层结构匹配的权重，详见 [安全说明](SECURITY.md)。

## 离线测试

```bash
ruff check
ruff format --check
mypy
pytest -W error --cov
```

测试以合成图像和模拟模型验证数据、采样、指标与调用流程，无需 GPU、外部数据或 TensorFlow。覆盖率统计包含分支，门槛 90%。CI 在安装依赖后运行相同命令。

代码使用 [MIT 许可证](LICENSE)。外部数据集依各自授权使用。
