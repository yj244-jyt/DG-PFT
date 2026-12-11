#!/usr/bin/env python3
"""Basic PFT-output-guided SinSR ablation; only the attention adapter is trained."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/ablation/pft_guided_diffusion.yml')
    args = parser.parse_args()
    import random
    import numpy as np
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from basicsr.data.paired_image_dataset import PairedImageDataset
    from dg_pft.diffusion_adapter import load_official_components, SinSRPFTAdapter, WindowCrossAttentionAdapter
    from dg_pft.runtime import require_cuda
    require_cuda()
    cfg = yaml.safe_load(args.config.read_text())
    seed = cfg['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    sin, pft, diffusion, auto = load_official_components(
        ROOT / 'third_party/SinSR', ROOT / cfg['sinsr_checkpoint'],
        ROOT / cfg['pft_checkpoint'], torch.device('cuda'))
    channels = 48 if cfg['reference_mode'] == 'image' else 52
    if cfg['reference_channels'] != channels:
        raise ValueError('reference_channels does not match the representation')
    adapter = WindowCrossAttentionAdapter(160, channels, cfg['window_size'], cfg['heads'], cfg['gamma_init']).cuda()
    model = SinSRPFTAdapter(sin, pft, adapter, diffusion, auto, torch.device('cuda'), cfg['reference_mode'])
    dataset = PairedImageDataset(dict(
        dataroot_gt=str(ROOT / cfg['train_hr']), dataroot_lq=str(ROOT / cfg['train_lr']),
        filename_tmpl='{}x4', io_backend={'type': 'disk'}, phase='train', scale=4,
        gt_size=cfg['lr_crop'] * 4, use_hflip=True, use_rot=True))
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, drop_last=True,
                        num_workers=8, pin_memory=True)
    if len(loader) == 0:
        raise ValueError('Training data is smaller than one batch')
    optimizer = torch.optim.Adam(adapter.parameters(), lr=cfg['learning_rate'], betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, cfg['milestones'], gamma=cfg['lr_gamma'])
    scaler = torch.amp.GradScaler('cuda', init_scale=128)
    out = ROOT / cfg['output']
    out.mkdir(parents=True, exist_ok=True)
    step = 0
    try:
        while step < cfg['total_iter']:
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                low, target = batch['lq'].cuda(), batch['gt'].cuda() * 2 - 1
                with torch.autocast('cuda', dtype=torch.float16):
                    prediction, _ = model(low)
                    loss = (prediction.float() - target).abs().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite reconstruction loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    raise FloatingPointError('AMP skipped an optimizer update')
                scheduler.step()
                step += 1
                if step % 100 == 0:
                    print(f'{step}/{cfg["total_iter"]} L1={loss.item():.6f}', flush=True)
                if step % 5000 == 0 or step == cfg['total_iter']:
                    torch.save(dict(adapter=adapter.state_dict(), step=step, config=cfg,
                                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                    scaler=scaler.state_dict()), out / f'adapter_{step}.pth')
                if step == cfg['total_iter']:
                    break
    finally:
        model.close()


if __name__ == '__main__':
    main()
