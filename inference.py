#!/usr/bin/env python3
"""Full-image x4 inference with the released EMA checkpoint."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--model', choices=['dg-pft', 'pft'], default='dg-pft')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--reference', type=Path, help='Matching SinSR RGB image or folder; required for DG-PFT.')
    args = parser.parse_args()
    if args.model == 'dg-pft' and args.reference is None:
        parser.error('--reference is required for DG-PFT; use scripts/generate_references.py first.')
    import torch
    from dg_pft.runtime import load_model, load_rgb, save_rgb, require_cuda
    require_cuda()
    torch.set_num_threads(4)
    model = load_model(args.model, args.checkpoint)
    files = [args.input] if args.input.is_file() else sorted(args.input.glob('*.png'))
    if not files:
        raise FileNotFoundError(f'No PNG images found in {args.input}')
    with torch.inference_mode():
        for path in files:
            low = load_rgb(path).cuda()
            if min(low.shape[-2:]) < 16:
                raise ValueError('LR height and width must be at least 16 pixels for native mirror padding.')
            if args.model == 'dg-pft':
                ref_path = args.reference / path.name if args.reference.is_dir() else args.reference
                if not args.input.is_file() and not args.reference.is_dir():
                    raise ValueError('Folder inputs require a reference folder.')
                reference = load_rgb(ref_path).cuda()
                if reference.shape[-2:] != tuple(4 * s for s in low.shape[-2:]):
                    raise ValueError(f'Reference must be exactly 4x LR: {ref_path}')
                output = model(low, reference)
            else:
                output = model(low)
            save_rgb(output, args.output / f'{path.stem}.png')
            print(f'Saved {args.output / (path.stem + ".png")}', flush=True)


if __name__ == '__main__':
    main()
