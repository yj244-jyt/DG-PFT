#!/usr/bin/env python3
"""Fixed RGB fusion: (1-alpha) PFT + alpha SinSR; no GT-based selection."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pft', type=Path, required=True)
    parser.add_argument('--sinsr', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--mode', choices=['rgb', 'luma-hf'], default='rgb')
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must lie in [0, 1]')
    files = sorted(args.pft.glob('*.png'))
    if not files:
        raise FileNotFoundError(args.pft)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in files:
        with Image.open(path) as image:
            pft = np.array(image.convert('RGB'), dtype=np.float64)
        with Image.open(args.sinsr / path.name) as image:
            sinsr = np.array(image.convert('RGB'), dtype=np.float64)
        if pft.shape != sinsr.shape:
            raise ValueError(f'Mismatched image size: {path.name}')
        if args.mode == 'luma-hf':
            import cv2
            kernel = np.exp(-np.arange(-2, 3, dtype=np.float64)**2 / 2)
            kernel /= kernel.sum()
            kernel = np.outer(kernel, kernel)
            yp = pft @ np.array([0.299, 0.587, 0.114])
            ys = sinsr @ np.array([0.299, 0.587, 0.114])
            hp = yp - cv2.filter2D(yp, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
            hs = ys - cv2.filter2D(ys, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
            fused = pft + args.alpha * (hs - hp)[..., None]
        else:
            fused = (1 - args.alpha) * pft + args.alpha * sinsr
        result = np.rint(np.clip(fused, 0, 255)).astype(np.uint8)
        Image.fromarray(result).save(args.output / path.name)


if __name__ == '__main__':
    main()
