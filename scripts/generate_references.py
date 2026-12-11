#!/usr/bin/env python3
"""Generate final decoded SinSR v2 RGB references from LR images only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', required=True, help='Seed namespace: DIV2K, Set5, Set14, B100, Urban100, or a custom name.')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/SinSR_v2.pth')
    parser.add_argument('--autoencoder', type=Path, default=ROOT / 'checkpoints/autoencoder_vq_f4.pth')
    args = parser.parse_args()
    import torch
    from omegaconf import OmegaConf
    from dg_pft.runtime import sha256
    sys.path.insert(0, str(ROOT / 'third_party/SinSR'))
    from sampler import Sampler
    config = OmegaConf.load(ROOT / 'third_party/SinSR/configs/SinSR.yaml')
    config.model.ckpt_path = str(args.checkpoint.resolve())
    config.autoencoder.ckpt_path = str(args.autoencoder.resolve())
    config.diffusion.params.timestep_respacing = 15
    torch.set_num_threads(4)
    sampler = Sampler(config, chop_size=256, chop_stride=224, chop_bs=1,
                      use_fp16=True, seed=12345, ddim=False)
    sampler.model.requires_grad_(False)
    sampler.autoencoder.requires_grad_(False)
    files = [args.input] if args.input.is_file() else sorted(args.input.glob('*.png'))
    if not files:
        raise FileNotFoundError(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for path in files:
        target = args.output / path.name
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite reference: {target}')
        seed = (12345 + int(hashlib.sha256(f'{args.dataset}/{path.name}'.encode()).hexdigest()[:8], 16)) % 2**32
        sampler.setup_seed(seed)
        with torch.inference_mode():
            outputs = sampler.inference(path, args.output, bs=1, noise_repeat=False,
                                        one_step=True, return_tensor=True, apply_decoder=True)
        if not torch.isfinite(outputs[path.stem]).all():
            raise ValueError(f'Non-finite SinSR output: {path.name}')
        records.append(dict(name=path.name, seed=seed, input_sha256=sha256(path), output_sha256=sha256(target)))
        print(f'{len(records)}/{len(files)} {path.name}', flush=True)
    manifest = dict(dataset=args.dataset, checkpoint_sha256=sha256(args.checkpoint),
                    autoencoder_sha256=sha256(args.autoencoder), one_step=True,
                    final_rgb=True, gt_opened=False, chop_size=256, chop_stride=224,
                    precision='fp16', images=records)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
