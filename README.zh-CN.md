# 噪声标签下的鲁棒图像分类

[English](README.md)  ·  [作品集中的本项目](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p4)

## 训练标签被污染后，修正损失能否改善分类？

在 Fashion-MNIST 的 **1,000 张训练图像**上注入 30% 对称标签噪声，使用固定种子对比交叉熵基线、前向损失修正和双网络互教，在 500 张标签未污染的测试图像上记录每轮准确率。

第 3 轮准确率分别为 **40.8%、39.6%、39.0%**。互教法记录的是两网中较高的测试准确率，存在选择偏乐观的问题。单次短训练只用于验证流程，不能据此判定方法优劣。

![第 3 轮测试准确率](assets/results.png)

[噪声生成](src/noise.py) · [训练策略](src/training.py) · [Streamlit](app.py) · [测试](tests/)

本次运行的图表来源（运行后在本地生成）：`results/fashion_mnist_{baseline,forward,coteaching}_noise_0.30.json`

独立复刻，仅沿用课程研究主题。项目使用公开数据，不包含课程题目、已提交作业、团队原始材料或个人资料。

## 项目问题

当训练标签被人为污染、测试标签保持干净时，图像分类性能会如何变化？以下三种训练策略的表现有什么差异？

- **Baseline：** 对带噪观测标签直接使用交叉熵。
- **Forward Loss Correction：** 已知干净标签到观测标签的转移矩阵时，优化观测标签似然。
- **Co-teaching：** 两个模型相互交换各自的小损失样本。

## 公开数据与使用边界

本项目通过 `torchvision` 从官方来源重新下载数据，下载文件只保存在被 Git 忽略的本地目录：

| 数据集 | 项目用途 | 来源与条件 |
| --- | --- | --- |
| Fashion-MNIST | 默认的灰度图像基准 | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist)，MIT License |
| CIFAR-10 | 可选 RGB 图像基准 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html)，使用时引用 Krizhevsky (2009) |

课程提供的带噪 `.npz` 文件不会使用。本项目会独立注入固定随机种子的对称标签噪声，记录理论和经验转移矩阵，并且不将原始下载或实验日志提交到 Git。

## 本地运行

建议使用 Python 3.11 或 3.12，在本仓库根目录下使用独立虚拟环境。首次获取数据需要联网。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

# 图中三组实验的配置
python run_experiment.py --dataset fashion_mnist --method baseline --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500
python run_experiment.py --dataset fashion_mnist --method forward --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500
python run_experiment.py --dataset fashion_mnist --method coteaching --seed 42 --noise-rate 0.3 --epochs 3 --max-train 1000 --max-test 500

python -m streamlit run app.py
python -m pytest
```

快速试跑：仅运行第一条训练命令，将 `--epochs 3` 改为 `--epochs 1`。相同数据集、方法和噪声率会写入同一结果文件。完整比较时请重新运行以上三条命令。

## 页面示例

![完成的本地 Fashion-MNIST 对比](assets/dashboard.png)

截图来自同一配置下三次简短的 Fashion-MNIST 本地实验，使用 30% 合成对称标签噪声。它仅用于展示应用流程，不代表最终性能结论。

## 可复现性

- 一个命令统一控制数据集、方法、噪声率、样本量、训练轮数和随机种子。
- 对称噪声不会把标签翻转为原类别。
- 实验结果会保存种子、每轮干净测试集准确率，以及理论/经验标签转移矩阵。
- 原始下载和 JSON 结果均位于 Git 忽略的 `data/`、`results/` 中。
