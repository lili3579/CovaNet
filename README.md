# CovaNet

This repository provides the PyTorch implementation of CovaNet for pansharpening, including the model implementation, training and testing scripts, pretrained weights, and MATLAB evaluation tools.

## 1. Overview

CovaNet is a deep unfolding network based on shared-specific information modeling and covariance decoupling for pansharpening. By explicitly modeling shared and specific information and incorporating Asymmetric Local Covariance Decoupling (ALCD) and Cross-Stage Gradient Momentum (CSGM), CovaNet effectively exploits complementary cross-modal information to improve spatial detail reconstruction and spectral fidelity.

![CovaNet Architecture](assets/CovaNet_architecture.png)

## 2. Preparation

**Dependencies**

- Python
- PyTorch
- NumPy
- SciPy
- h5py
- PyYAML
- MATLAB (for evaluation)

Install the appropriate version of PyTorch according to your CUDA environment, and install the remaining dependencies:

```bash
pip install numpy scipy h5py pyyaml
```

**Data Preparation**

Three remote sensing datasets are used in this project: WorldView-3 (WV3), QuickBird (QB), and GaoFen-2 (GF2). We recommend placing the datasets in a `datasets/` directory alongside this repository, organized as follows:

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

The H5 data files should contain four fields: `pan`, `ms`, `lms`, and `gt`. Modify the corresponding paths according to your dataset location.

## 3. Usage

The training, testing, and evaluation scripts are configured for the WV3 dataset by default. For other datasets, modify the corresponding paths and configurations according to the code comments.

**Training**

The training configuration files are located in `configs/`. Before training, modify the corresponding configurations and data paths for the selected dataset.

Run the following command from the repository root:

```bash
python train_and_test.py
```

**Testing**

Pretrained weights for all three datasets are provided in `checkpoints/`. Before testing, modify the model configuration, data path, checkpoint path, and output path according to the selected dataset and code comments.

Run the following command from the repository root:

```bash
python test_only.py
```

The fused images are saved as MAT files in the corresponding subdirectories of `results/`.

**Evaluation**

In MATLAB, navigate to the `evaluation/` directory, modify the corresponding dataset configuration and paths, and run `Copy_of_Demo_Reduced_Resolution.m` to calculate PSNR, Q2n, SAM, and ERGAS.

For more details, please refer to the [Evaluation README](evaluation/README.md).

## 4. Results

**Pretrained Model Results**

| Dataset | PSNR ↑ | Q2n ↑ | SAM ↓ | ERGAS ↓ |
|---|---:|---:|---:|---:|
| WV3 | 39.313 | 0.921 | 2.843 | 2.096 |
| QB | 38.762 | 0.939 | 4.340 | 3.512 |
| GF2 | 44.098 | 0.985 | 0.657 | 0.567 |

## 5. Acknowledgements and License

The MATLAB evaluation tools in this repository are based on [DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox). We thank the authors for making their code and evaluation tools publicly available.

For the license of this project, please refer to the [LICENSE](LICENSE) file in the repository root. The license of the third-party evaluation tools is available in [evaluation/LICENSE](evaluation/LICENSE).