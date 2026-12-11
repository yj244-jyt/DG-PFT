# Ablation Configurations

This folder of recipes accompanies the DG-PFT implementation. It contains no ablation checkpoints, per-run logs, or detailed ablation result tables. Run all commands from the repository root after installing dependencies and preparing DIV2K and its SinSR references.

## Fixed output fusion

For RGB fusion, `y = (1 - alpha) * y_PFT + alpha * y_SinSR`; `alpha=0.1` corresponds to SinSR:PFT = 1:9.

```bash
python scripts/blend_outputs.py --pft outputs/pft/Set5 \
  --sinsr datasets/references/Set5 --output outputs/blend/Set5 --alpha 0.1
```

The original local sweep used a related luminance high-frequency residual, rather than direct full-RGB mixing: `y = y_PFT + alpha * (H(Y_SinSR) - H(Y_PFT))`, broadcast over RGB. Here `Y` uses weights (0.299, 0.587, 0.114), and `H` subtracts a normalized 5 × 5 Gaussian blur with sigma 1 and reflected borders. The exploratory 19-image sweep favored 0.1 for Y-PSNR. This observation should not be interpreted as a universal optimum for direct RGB fusion.

```bash
python scripts/blend_outputs.py --pft outputs/pft/Set5 \
  --sinsr datasets/references/Set5 --output outputs/blend_hf/Set5 --alpha 0.1 --mode luma-hf
```

[fixed_blend.yml](../configs/ablation/fixed_blend.yml) records the basic sweep values. The fusion program never reads HR targets or chooses a weight per test image.

## Residual-gate initialization

```bash
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/gamma_0p0.yml
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/gamma_0p25.yml
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/gamma_0p5.yml
```

These reusable configurations use 25K updates, the same model/data/optimizer settings, and gamma initialization 0, 0.25, or 0.5. Gamma is a trainable feature-residual scale, not a fixed percentage of output pixels. The zero-initialized variant is provided as a common control; the main released checkpoint uses 0.25 and 50K updates.

## Reverse cross-attention

```bash
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/reverse_cross_attention.yml
```

Only the attention roles change: the diffusion reference supplies queries and the PFT shallow feature supplies keys and values. The residual is still added to the PFT feature before the unchanged PFA trunk.

## Scratch vs. initialization from 25K

```bash
# Scratch: 50K joint updates.
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/train/dg_pft_x4_50k.yml

# Two phases: 25K PFT updates, then 25K joint fusion updates.
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/pft_pretrain_25k.yml
CUDA_VISIBLE_DEVICES=0 python train.py -opt configs/ablation/finetune_from_25k.yml
```

The second phase loads the locally trained 25K PFT `params` and initializes the new reference/attention weights. A fresh optimizer is used; the global iteration continues at 25K. No pretraining checkpoint is distributed for this ablation.

## PFT reference for diffusion

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_diffusion_adapter.py \
  --config configs/ablation/pft_guided_diffusion.yml
```

The portable **image-reference** recipe computes frozen PFT's RGB reconstruction, applies `PixelUnshuffle(4)` to obtain 48 channels at LR resolution, and projects it into a 160-channel SinSR feature. A single 8 × 8, four-head attention adapter updates `SinSR.input_blocks[0]`; its query comes from SinSR and its keys/values from the PFT reference. The SinSR/PFT backbones and VQ autoencoder are frozen, while decoder operations remain differentiable for the adapter's L1 loss.

The original exploratory implementation used PFT's 52-channel pre-upsampling residual feature instead of its final RGB image. That path is retained as `reference_mode: features` with `reference_channels: 52`. The supplied image-mode recipe makes the requested output-image variant explicit; it is not claimed to reproduce the historical feature-reference run or to have a completed result. Both modes leave the original one-step diffusion schedule unchanged. The basic recipe uses the released PFT 50K and SinSR v2 weights; historical runs using other teacher checkpoints are not silently substituted.
