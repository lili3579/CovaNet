# Evaluation

## Overview

The MATLAB evaluation code is adapted from [DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox) for standardized reduced-resolution pansharpening evaluation.

The evaluation metrics include PSNR, Q2n, SAM, and ERGAS.

## Usage

1. Generate the fused images using CovaNet and save the results as `.mat` files in the corresponding directory under `results/`.
2. Prepare the corresponding ground-truth (GT) `.mat` file.
3. Set the current MATLAB working directory to `evaluation/`.
4. Modify `sr_dir`, `gt_mat`, `sensor`, and `L` in `Copy_of_Demo_Reduced_Resolution.m` according to the selected dataset.
5. Run `Copy_of_Demo_Reduced_Resolution.m` in MATLAB.

The dataset-specific settings are summarized below:

| Dataset | Result directory | Bit depth (L) | Scale ratio |
|---|---|---:|---:|
| WorldView-3 (WV3) | `../results/wv3/` | 11 | 4 |
| QuickBird (QB) | `../results/qb/` | 11 | 4 |
| GaoFen-2 (GF2) | `../results/gf2/` | 10 | 4 |

The fused images are stored under the variable name `sr`, and the ground-truth images are stored under the variable name `GT` in BCHW format.

The script reports the evaluation metrics for each image and their averages over the entire test set.

## Acknowledgements

The evaluation functions in `Quality_Indices/` and `Tools/` are obtained from DLPan-Toolbox. The evaluation script has been adapted for batch evaluation of CovaNet.

We thank the original authors for their valuable contributions.

## References

- L.-J. Deng et al., "Machine Learning in Pansharpening: A Benchmark, from Shallow to Deep Networks," IEEE Geoscience and Remote Sensing Magazine, 2022.
- G. Vivone et al., "A New Benchmark Based on Recent Advances in Multispectral Pansharpening: Revisiting Pansharpening With Classical and Emerging Pansharpening Methods," IEEE Geoscience and Remote Sensing Magazine, 2021.

## License

The third-party MATLAB evaluation code is distributed under the GNU General Public License v3.0 (GPL-3.0). See [LICENSE](LICENSE) for details.