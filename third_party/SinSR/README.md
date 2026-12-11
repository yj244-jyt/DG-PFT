# SinSR Runtime for DG-PFT

This directory vendors the necessary model, VQ autoencoder, utility, and image-only sampler code from [SinSR](https://github.com/wyf0912/SinSR), revision `f1735490e980162435391162ddd18c0642327c5b`, with the local experiment's compatibility changes.

It is a runtime subset, not a full SinSR training distribution. Weights are obtained by the root `scripts/download_assets.py` command. Use the root `scripts/generate_references.py` entry point, which fixes one-step final decoded RGB inference and deterministic per-image seeds.

The original [LICENSE](LICENSE) is retained. Refer to the upstream project for full diffusion-model training and author documentation. SinSR builds on [ResShift](https://github.com/zsyOAOA/ResShift).
