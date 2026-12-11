# Reproducibility

## Released experiment identity

| Public label | Original experiment | Checkpoint key | Updates | Parameters |
|---|---|---|---:|---:|
| DG-PFT 50K | `A_gamma025_scratch_50k` | `params_ema` | 50,000 | 822,109 |
| PFT-light 50K | `104_PFT_light_SRx4_B0` | `params_ema` | 50,000 | 792,416 |

The checkpoint files are copied byte-for-byte from the original experiments. Their complete SHA-256 digests are in [assets.json](../assets.json). The original `PFTCrossAttention` class is exposed as `DGPFT`; parameter and buffer names are preserved, and both released EMA states load strictly. The learned DG-PFT EMA gate is 0.1929011643.

DG-PFT was trained from random initialization for 25K updates and continued to 50K with network, EMA, optimizer, and scheduler state restored. The source continuation reset seed 0 and resumed at the next sampler epoch; the legacy state did not store worker RNG state. The portable main recipe runs continuously for 50K updates and preserves the architecture and optimization settings, but does not promise the same stochastic trajectory.

## Sparse backward history

The DG-PFT training path uses the corrected sparse backward implementation in `basicsr/archs/pft_safe_smm.py`: native sparse CUDA forward, with scatter/GEMM vector-Jacobian products. The original sparse CUDA backward contains colliding non-atomic updates. The historical B0 checkpoint predates this correction and retains that training history.

Accordingly, the README table is a comparison of the released checkpoints, not a strict single-factor proof that the adapter alone causes the difference. `configs/train/pft_x4_50k.yml` retains `smm_backward: legacy` to identify the historical recipe. For a new controlled experiment, set this field to `safe` and use the same seed, data order, training budget, and preprocessing as DG-PFT. `configs/ablation/pft_pretrain_25k.yml` already selects the corrected backward.

## Evaluation protocol

- Full-image reconstruction with ×4 output and the original mirror-padding convention; no PFT tiling or test-time augmentation.
- Same 219 LR/HR pairs and SinSR reference PNGs for both models; exact hashes verified before inference.
- Crop four pixels from every side before **all four** metrics. Clamp predicted and target RGB to [0, 1].
- PSNR/SSIM: round to uint8, convert RGB to BGR for BasicSR's Y-channel utility, and evaluate Y with no additional border crop.
- LPIPS: AlexNet, cropped continuous RGB mapped to [-1, 1].
- Ori MAE: cropped continuous RGB mean absolute error in [0, 1]. It is not computed from the rounded output PNG.
- Average each metric per image; the combined table uses 219 equal image weights.

The included PNG reference cache is necessary for byte-identical benchmark inputs. Re-generating SinSR references on a different GPU/software stack can change pixels even with the same seed. Inference uses one step, final VQ decoding, FP16, LR tile size 256, stride 224, and seed `(12345 + int(SHA256(dataset/name)[:8], 16)) mod 2**32`.

The test data came from alternative benchmark mirrors and was not verified byte-identical to the original PFT Google Drive distribution. Manga109 is excluded. See [dataset provenance](DATASETS.md).

## Training and resume

Run commands from the repository root. DG-PFT trains all reconstruction-network parameters with a detached reference image. Its frozen diffusion model is used offline to generate the training cache. Dataset crops and geometric augmentations apply jointly to LR, HR, and reference.

`python train.py -opt configs/train/dg_pft_x4_50k.yml --auto_resume` reloads the latest BasicSR state under the named experiment directory. The original BasicSR format restores model/EMA and optimizer/scheduler state, but not complete worker RNG state. Start a new experiment name when changing a recipe.

The 25K fine-tuning ablation uses a freshly initialized optimizer/scheduler and `start_iter: 25000`; it adds 25K fusion updates. The 10K warmup is indexed by the global iteration, so it is not restarted in the second phase, matching the source fine-tuning convention.

## Validation of this release

The publication checks include source compilation, CLI parsing, strict CPU checkpoint loading, parameter counts, archived metric recomputation, dataset/reference hashes, and attention/gradient semantic tests. These checks do not replace a new full GPU benchmark. The published performance numbers remain the archived, supplied experiment results.
