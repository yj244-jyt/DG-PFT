<div align="center">

# Diffusion-Guided Progressive Focused Transformer

**DG-PFT · Diffusion reference guidance for ×4 image super-resolution**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Super--Resolution-%C3%974-2563EB)](#benchmark-results)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-50K-059669)](https://github.com/yj244-jyt/DG-PFT/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/Code-Apache--2.0-64748B)](LICENSE)

[Architecture](#architecture) · [Results](#benchmark-results) · [Quick Start](#quick-start) · [Training](#training) · [Ablations](#ablation-studies) · [Downloads](#checkpoints-and-test-data)

</div>

DG-PFT augments a Progressive Focused Transformer with a frozen, single-step SinSR diffusion reference. A compact reference encoder and windowed cross-attention adapter inject complementary information into the shallow Transformer features through a learnable residual gate. The PFT backbone, reference encoder, and fusion adapter are optimized jointly; SinSR remains frozen.

This repository provides the DG-PFT implementation, training and inference entry points, the **DG-PFT 50K** and **PFT-light 50K** checkpoints, the SinSR weights used by the main experiment, and the exact test inputs behind the reported comparison.

## Architecture

<div align="center">
<img src="docs/assets/architecture.png" alt="DG-PFT architecture: frozen SinSR reference, trainable reference encoder, gated cross-attention, and progressive focused Transformer" width="680">
</div>

For LR input $x$, the frozen diffusion model produces $y_D=D(x)$. The shallow PFT features $F=E_s(x)$ query the encoded reference $R=E_r(\operatorname{stopgrad}(y_D))$ within local windows:

$$
U = W_O\,\operatorname{Attention}\!\left(W_Q\operatorname{LN}(F),\;W_K\operatorname{LN}(R),\;W_V\operatorname{LN}(R)\right),
\qquad F_{\mathrm{fused}}=F+\gamma U.
$$

The fused features pass through the original progressive focused attention trunk and ×4 reconstruction head. The released model uses 52 feature channels, four attention heads, 8 × 8 fusion windows, and a learnable scalar initialized to $\gamma_0=0.25$.

## Benchmark Results

**Average performance on 219 paired test images at ×4.** Bold indicates the better value. The table is reproduced from the archived `A025_scratch50K_B0_50K_package` experiment.

| Method | Scale | Params¹ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Ori MAE ↓ |
|:--|:--:|--:|--:|--:|--:|--:|
| PFT-light 50K | ×4 | 792.4K | 26.4923 | 0.7533 | 0.3029 | 0.03645 |
| **DG-PFT 50K** | ×4 | 822.1K | **26.5307** | **0.7547** | **0.3001** | **0.03630** |

Metrics are averaged **per image** across Set5 (5), Set14 (14), B100 (100), and Urban100 (100), rather than equally across datasets. All four metrics exclude a four-pixel border. PSNR/SSIM use rounded uint8 images on the Y channel; LPIPS uses AlexNet with continuous RGB inputs; Ori MAE is RGB mean absolute error in [0, 1]. Manga109 is not part of this benchmark package.

¹ Parameter counts describe the reconstruction network only: 792,416 for PFT-light and 822,109 for DG-PFT. The frozen SinSR generator and VQ autoencoder are **additional inference components** and are excluded from these counts.

<details>
<summary><strong>Per-dataset results</strong></summary>

| Dataset | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Ori MAE ↓ |
|:--|:--|--:|--:|--:|--:|
| Set5 | PFT-light 50K | 32.1808 | 0.893962 | **0.169757** | 0.018821 |
| Set5 | DG-PFT 50K | **32.2215** | **0.894421** | 0.169931 | **0.018789** |
| Set14 | PFT-light 50K | 27.4551 | 0.751099 | 0.289441 | 0.035634 |
| Set14 | DG-PFT 50K | **27.4557** | **0.751363** | **0.288433** | **0.035588** |
| B100 | PFT-light 50K | 26.3357 | 0.710933 | 0.379204 | 0.036479 |
| B100 | DG-PFT 50K | **26.3498** | **0.711602** | **0.376865** | **0.036413** |
| Urban100 | PFT-light 50K | 26.2298 | 0.788934 | 0.235183 | 0.037423 |
| Urban100 | DG-PFT 50K | **26.2976** | **0.791339** | **0.231479** | **0.037156** |

</details>

[Machine-readable summary](results/benchmark/summary.json) · [Per-image metrics](results/benchmark/per_image.csv) · [Input hashes](results/benchmark/input_manifest.json) · [Reproducibility notes](docs/REPRODUCIBILITY.md)

These are results for the released experiment checkpoints. Their historical sparse-backward implementations differ; the comparison is not a controlled attribution of every gain to diffusion guidance. See the reproducibility notes for the training history and matched-control recipe.

## Quick Start

The source experiment used Linux, Python 3.12, PyTorch 2.7.1 with CUDA 12.6, and NVIDIA H20 GPUs. A CUDA toolkit and C++ compiler are required to build PFT's sparse matrix multiplication extension.

```bash
git clone https://github.com/yj244-jyt/DG-PFT.git
cd DG-PFT

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e . --no-deps
pip install --no-build-isolation ./ops_smm

# Downloads weights, four test datasets, and the exact cached SinSR references.
python scripts/download_assets.py
```

Run DG-PFT on the bundled Set5 inputs:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --input datasets/TestDataSR/LR/LRBI/Set5/x4 \
  --reference datasets/references/Set5 \
  --output outputs/dg_pft/Set5
```

For a new input folder, first generate its diffusion references, then run DG-PFT:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/generate_references.py \
  --input inputs --output outputs/references --dataset custom
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --input inputs --reference outputs/references --output outputs/dg_pft
```

The reference generator uses the final VQ-decoded SinSR v2 RGB image, one diffusion step, FP16, 256-pixel LR tiles with stride 224, and a deterministic per-image seed. It reads LR images only. Select one GPU for each command; native PFT inference uses full images and requires sufficient VRAM.

## Checkpoints and Test Data

All large files are hosted in the repository's [v1.0.0 Release](https://github.com/yj244-jyt/DG-PFT/releases/tag/v1.0.0), keeping the source checkout lightweight. The downloader verifies every file against [assets.json](assets.json).

| Asset | Contents | Download |
|:--|:--|:--|
| DG-PFT 50K | Scratch-trained DG-PFT, original `params` and `params_ema` | [Checkpoint](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/dg_pft_x4_50k.pth) |
| PFT-light 50K | Original B0 baseline, `params` and `params_ema` | [Checkpoint](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/pft_x4_50k.pth) |
| SinSR v2 | Frozen reference generator used by DG-PFT | [Checkpoint](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/SinSR_v2.pth) |
| VQ autoencoder | Required SinSR image encoder/decoder | [Checkpoint](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/autoencoder_vq_f4.pth) |
| Test datasets | Set5, Set14, B100, Urban100; 219 LR/HR pairs | [Archive](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/test_datasets_x4.tar.gz) |
| SinSR test references | The exact 219 RGB reference images used in the table | [Archive](https://github.com/yj244-jyt/DG-PFT/releases/download/v1.0.0/sinsr_v2_test_references.tar.gz) |

To download only selected groups:

```bash
python scripts/download_assets.py --groups weights
python scripts/download_assets.py --groups tests references
```

Training images, training reference caches, detailed ablation runs, and ablation checkpoints are not distributed. Dataset sources and attribution are listed in [DATASETS.md](docs/DATASETS.md).

## Evaluation

```bash
# Evaluate both released EMA checkpoints on identical, hash-verified inputs.
CUDA_VISIBLE_DEVICES=0 python evaluate.py --output outputs/benchmark

# Smaller subset; still uses the same metric and input conventions.
CUDA_VISIBLE_DEVICES=0 python evaluate.py --datasets Set5 --output outputs/set5

# PFT-only image inference.
CUDA_VISIBLE_DEVICES=0 python inference.py --model pft \
  --input datasets/TestDataSR/LR/LRBI/Set5/x4 --output outputs/pft/Set5
```

The evaluator writes full-resolution outputs, per-image CSV results, dataset averages, checkpoint hashes, and the input-manifest hash. LPIPS is mandatory; its AlexNet weights may be downloaded by the LPIPS package on first use. Floating-point GPU differences can affect the final digits; use the released reference cache for the reported protocol.

## Training

Download the **800-image DIV2K training set** from the [official DIV2K website](https://data.vision.ee.ethz.ch/cvl/DIV2K/): [HR images](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) and [bicubic ×4 LR images](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X4.zip). Training data is not uploaded to this repository.

```text
datasets/DIV2K/
├── DIV2K_train_HR/                 # 0001.png ... 0800.png
└── DIV2K_train_LR_bicubic/X4/       # 0001x4.png ... 0800x4.png
```

```bash
# Cache the frozen diffusion outputs for training.
CUDA_VISIBLE_DEVICES=0 python scripts/generate_references.py \
  --input datasets/DIV2K/DIV2K_train_LR_bicubic/X4 \
  --output datasets/references/DIV2K --dataset DIV2K

# DG-PFT: 50K joint updates from random initialization.
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/train/dg_pft_x4_50k.yml

# PFT baseline: historical 50K recipe.
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/train/pft_x4_50k.yml
```

The main DG-PFT recipe uses batch size 8, 64 × 64 LR crops, matched reference/GT augmentation, AdamW at 2 × 10⁻⁴, a 10K-step warmup, L1 reconstruction loss, and EMA decay 0.999. Checkpoints are written every 5K steps. Training outputs are created under `experiments/`; `--auto_resume` resumes a run from its latest saved state. The release weights preserve the original historical run; a fresh training run is not promised to be bitwise identical.

## Ablation Studies

Only reusable configurations and programs are included. Each study changes the indicated design choice; detailed run artifacts and ablation weights are excluded.

- **Fixed output fusion.** Blend $y=(1-\alpha)y_{PFT}+\alpha y_D$ with $\alpha=0.1$ (SinSR:PFT = 1:9); also retain the original high-frequency luminance variant, whose sweep favored 0.1. [Config](configs/ablation/fixed_blend.yml)
- **Gate initialization.** Compare learnable residual gates initialized with $\gamma_0\in\{0,0.25,0.5\}$ while retaining the same cross-attention architecture. [Configs](configs/ablation)
- **Reverse cross-attention.** Exchange the feature roles: $Q\leftarrow R$ and $K,V\leftarrow F$, then inject the resulting update into the PFT features. [Config](configs/ablation/reverse_cross_attention.yml)
- **Scratch vs. 25K initialization.** Compare 50K joint updates from scratch with 25K PFT pretraining followed by 25K DG-PFT fine-tuning, at equal total progress. [Config](configs/ablation/finetune_from_25k.yml)
- **PFT-guided diffusion.** Use the frozen PFT output as SinSR's reference through a windowed residual adapter; train the adapter while freezing both backbones. [Config](configs/ablation/pft_guided_diffusion.yml)

[Commands and implementation details →](docs/ABLATIONS.md)

## Repository Structure

```text
DG-PFT/
├── inference.py                  # DG-PFT / PFT inference
├── train.py                      # Config-driven training
├── evaluate.py                   # Paired four-metric benchmark
├── dg_pft/                       # Runtime, metrics, diffusion-side ablation
├── basicsr/archs/dg_pft_arch.py   # DG-PFT and reverse attention
├── configs/{train,ablation}/     # Main recipes and ablation settings
├── scripts/                      # Asset download, SinSR references, fusion
├── ops_smm/                      # PFT sparse CUDA operator sources
├── third_party/SinSR/            # Pinned SinSR runtime and original license
├── results/benchmark/           # Main comparison and input checksums
└── docs/                         # Architecture, datasets, reproducibility
```

## Acknowledgements and License

Built on [PFT-SR](https://github.com/CVL-UESTC/PFT-SR), [BasicSR](https://github.com/XPixelGroup/BasicSR), and [SinSR](https://github.com/wyf0912/SinSR). This is an independent DG-PFT experimental implementation, not the official PFT or SinSR repository.

The main PFT/BasicSR-derived code is distributed under [Apache-2.0](LICENSE). The vendored SinSR code, its weights, and SinSR-derived adapter components retain the upstream [CC BY-NC-SA 4.0 research-use terms](third_party/SinSR/LICENSE). Dataset images retain their original owners' rights. See [NOTICE](NOTICE) for component attribution.

Please cite the underlying methods when using this repository:

```bibtex
@inproceedings{long2025progressive,
  title={Progressive Focused Transformer for Single Image Super-Resolution},
  author={Long, Wei and Zhou, Xingyu and Zhang, Leheng and Gu, Shuhang},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={2279--2288},
  year={2025}
}

@inproceedings{wang2024sinsr,
  title={SinSR: Diffusion-Based Image Super-Resolution in a Single Step},
  author={Wang, Yufei and Yang, Wenhan and Chen, Xinyuan and Wang, Yaohui and Guo, Lanqing and Chau, Lap-Pui and Liu, Ziwei and Qiao, Yu and Kot, Alex C. and Wen, Bihan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```
