#!/usr/bin/env python3
"""Paired evaluation reproducing the four-metric release protocol."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    parser.add_argument('--datasets', nargs='+', default=['Set5', 'Set14', 'B100', 'Urban100'])
    parser.add_argument('--models', nargs='+', choices=['dg-pft', 'pft'], default=['dg-pft', 'pft'])
    parser.add_argument('--dg-checkpoint', type=Path, default=Path('checkpoints/dg_pft_x4_50k.pth'))
    parser.add_argument('--pft-checkpoint', type=Path, default=Path('checkpoints/pft_x4_50k.pth'))
    args = parser.parse_args()
    import numpy as np
    import torch
    import lpips
    from dg_pft.runtime import ROOT, load_model, load_rgb, save_rgb, sha256, require_cuda
    from dg_pft.metrics import compute_metrics
    require_cuda()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    manifest = json.loads((ROOT / 'results/benchmark/input_manifest.json').read_text())
    invalid = set(args.datasets) - set(manifest['datasets'])
    if invalid:
        parser.error(f'Unknown benchmark datasets: {sorted(invalid)}')
    checkpoints = {'dg-pft': args.dg_checkpoint, 'pft': args.pft_checkpoint}
    models = {name: load_model(name, checkpoints[name]) for name in args.models}
    perceptual = lpips.LPIPS(net='alex').cuda().eval()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for record in manifest['records']:
            if record['dataset'] not in args.datasets:
                continue
            paths = {key: args.data_root / record[key] for key in ('lr', 'gt', 'reference')}
            for key, path in paths.items():
                if sha256(path) != record['hashes'][key]:
                    raise ValueError(f'Benchmark input hash mismatch: {path}')
            low, target, reference = [load_rgb(paths[key]).cuda() for key in ('lr', 'gt', 'reference')]
            for name, model in models.items():
                prediction = model(low, reference) if name == 'dg-pft' else model(low)
                metrics = compute_metrics(prediction, target, perceptual)
                rows.append(dict(model=name, dataset=record['dataset'], image=record['name'], **metrics))
                save_rgb(prediction, args.output / name / record['dataset'] / record['name'])
            print(f'{record["dataset"]}/{record["name"]}', flush=True)
    results = {}
    for name in models:
        for dataset in [*args.datasets, 'all']:
            subset = [row for row in rows if row['model'] == name and (dataset == 'all' or row['dataset'] == dataset)]
            results[f'{name}/{dataset}'] = dict(count=len(subset), **{
                key: float(np.mean([row[key] for row in subset])) for key in ('psnr', 'ssim', 'lpips', 'ori_mae')})
    summary = dict(protocol='crop4; uint8 Y PSNR/SSIM; continuous RGB LPIPS-Alex/MAE',
                   checkpoint_sha256={k: sha256(checkpoints[k]) for k in models},
                   input_manifest_sha256=sha256(ROOT / 'results/benchmark/input_manifest.json'), results=results)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (args.output / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
