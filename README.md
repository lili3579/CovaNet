# CovaNet

本仓库提供 CovaNet 多光谱图像融合方法的 PyTorch 实现，包括模型代码、训练与测试脚本、预训练权重以及 MATLAB 评测工具。

## 1. 方法简介（Overview）

CovaNet 是一种基于共享-特异信息建模与协方差解耦的深度展开网络，用于全色图像与多光谱图像融合（Pansharpening）。该方法通过显式建模共享与特异信息，结合非对称局部协方差解耦（ALCD）和跨阶段梯度动量（CSGM），实现跨模态互补信息的有效利用，提升空间细节重建质量与光谱保真度。

![Architecture](assets/CovaNet_architecture.png)

[高清网络结构图（PDF）](assets/CovaNet_architecture.pdf)

## 2. 环境与数据准备（Preparation）

**环境依赖**

- Python
- PyTorch
- NumPy
- SciPy
- h5py
- PyYAML
- MATLAB（用于评测）

请根据本地 CUDA 环境安装对应版本的 PyTorch，并安装其他依赖：

```bash
pip install numpy scipy h5py pyyaml
```

**数据准备**

本项目使用 WorldView-3（WV3）、QuickBird（QB）和 GaoFen-2（GF2）三个遥感数据集。建议将数据集放置在与本仓库同级的 `datasets/` 目录下：

```text
datasets/
├── pan_train/
│   ├── train_wv3.h5
│   ├── train_qb.h5
│   └── train_gf2.h5
├── pan_test/
│   ├── test_wv3_multiExm1.h5
│   ├── test_qb_multiExm1.h5
│   └── test_gf2_multiExm1.h5
└── GT/
    ├── GT_WV3_batch.mat
    ├── GT_QB_batch.mat
    └── GT_GF2_batch.mat
```

H5 数据文件应包含 `pan`、`ms`、`lms` 和 `gt` 四个字段。用户可根据实际数据存放位置修改相应路径。

## 3. 使用方法（Usage）

本仓库中的训练、测试和评测脚本均以 WV3 数据集为配置示例。使用其他数据集时，请根据实际需求及代码注释修改相应路径和参数设置。

**训练（Training）**

训练超参数配置文件位于 `configs/` 目录下。用户可根据实验需求调整配置文件中的训练超参数、`models/CovaNet.py` 中的模型参数，以及 `train_and_test.py` 中的学习率衰减策略、梯度裁剪设置和相关路径。

在项目根目录下运行：

```bash
python train_and_test.py
```

**测试（Testing）**

三个数据集的预训练权重均位于 `checkpoints/` 目录下。修改 `test_only.py` 中对应的数据集、权重及结果保存路径后，在项目根目录下运行：

```bash
python test_only.py
```

生成的 MAT 格式融合结果将保存至 `results/` 下的对应目录。

本仓库提供的预训练模型采用以下参数配置：

| 数据集 | 步长类型 | 固定步长 η | α 初始化值 | β 初始化值 |
|---|---|---:|---:|---:|
| WV3 | 固定步长 | 1.18 | 0.5 | 0.5 |
| QB | 固定步长 | 1.25 | 0.5 | 0.5 |
| GF2 | 可学习步长 | — | 0.5 | 1.0 |

上述配置对应本仓库提供的预训练模型，并非模型训练的固定限制，用户可根据实际实验需求进行调整。其中，α 和 β 为 Softplus 转换前的参数初始化值。

为复现预训练模型的结果，请在 `models/CovaNet.py` 中启用对应的步长类型，并设置相应的固定步长（如适用），具体修改位置已在代码中标注。可学习参数将从预训练权重中自动恢复，无需手动设置其初始化值。

**评测（Evaluation）**

在 MATLAB 中进入 `evaluation/` 目录，修改相应的数据集配置及路径后，运行 `Copy_of_Demo_Reduced_Resolution.m`，计算 PSNR、Q2n、SAM 和 ERGAS 指标。

详细说明请参阅 [Evaluation README](evaluation/README.md)。

## 4. 实验结果（Results）

**预训练模型测试结果**

| 数据集 | PSNR ↑ | Q2n ↑ | SAM ↓ | ERGAS ↓ |
|---|---:|---:|---:|---:|
| WV3 | 39.313 | 0.921 | 2.843 | 2.096 |
| QB | 38.762 | 0.939 | 4.340 | 3.512 |
| GF2 | 44.098 | 0.985 | 0.657 | 0.567 |

**可视化结果（Visual Results）**

WV3：

![WV3 Visual Results](assets/wv3.png)

QB：

![QB Visual Results](assets/qb.png)

GF2：

![GF2 Visual Results](assets/gf2.png)

**步长敏感性分析（Step-size Sensitivity Analysis）**

![Step-size Sensitivity Analysis](assets/eta_psnr_sam_three_panels.png)

## 5. 致谢与许可证（Acknowledgements and License）

本项目的 MATLAB 评测工具基于 [DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox)。感谢相关作者提供的开源代码和评测工具。

本项目的许可证请参阅根目录下的 [LICENSE](LICENSE) 文件。第三方评测工具的许可证请参阅 [evaluation/LICENSE](evaluation/LICENSE)。
