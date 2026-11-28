# Noisy Label Learning

基于 COMP5328 A2 团队代码的噪声标签鲁棒学习实验。包含噪声转移矩阵估计、温度校准、Forward Correction、CE warm-up 与 Symmetric Cross Entropy，以及 FNN/CNN 和交叉验证流程。

## 核心方法

- 对干净类概率 p(y|x) 右乘行随机矩阵 T，得到噪声标签概率 p(noisy y|x)，再计算负对数似然。
- 通过 CNN 后验、温度校准与 anchor 样本估计转移矩阵，再将每一行投影到带对角下限的概率单纯形。
- CE warm-up 后切换 SCE，结合验证集早停；比较鲁棒损失与显式转移校正的取舍。
- FNN 的 StandardScaler 仅在各折训练子集上拟合；该折的验证和测试输入使用同一个 scaler。

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --synthetic --epochs 2
python train.py --data data/training.npz --epochs 20
```

便携 CLI 是 CPU 上的 CE warm-up/SCE 训练入口，输出 checkpoint；NPZ 包含 `Xtr` 图像及 `Str` 噪声标签。完整转移矩阵估计与实验配置保留在 `notebooks/experiments.ipynb`，可从 `robust.py` 导入对应函数。数据及权重不分发。

## 本次修复

1. 温度改用 log-temperature 参数化及有界指数，确保正温度，避免直接优化温度穿过零。
2. 修复 FNN 的预处理不一致：原实现各折训练使用 fold scaler，测试却使用全训练集 scaler。现在每折携带自己的 `X_test`，CV 运行器优先使用该折的测试变换。
3. 校验转移矩阵必须为有限、非负、方阵且各行和为 1；避免错误矩阵被静默接受。
4. SCE 训练显式接受 device，避免依赖 Notebook 的全局设备状态。
5. 修正展平 RGB 图像的形状推断，并支持无通道维的灰度批次；不再把未知长度静默当作 28×28。

`make_kfold_splits` 的第二个返回值仍保留全训练集变换用于兼容；折模型评估必须使用各折字典的 `X_test`。已通过测试验证不同折保留各自预处理。

## Evaluation scope

7 项测试通过：图像形状、单位矩阵下 Forward Correction 等价于 CE、无效矩阵拒绝、单纯形投影、正温度、SCE 有限梯度、折间预处理隔离。另运行合成小样本两轮训练。见 [release checks](results/release_checks.json)。

历史 Notebook 多次在同一固定测试集上评估折模型，不应描述为十个独立测试集；修复后未重跑完整课程实验，旧准确率不能作为新版本性能。矩阵估计若参与交叉验证，必须在每折允许使用的训练数据内拟合，不能用验证/测试标签调参。

## 来源与贡献

原课程团队：Jiatao Li、Jingliang Wei、Xueke Ding。保留团队语境，不推定个人独立实现全部算法。发布重构和测试使用 Codex 辅助。详见 [PROVENANCE](PROVENANCE.md)。
