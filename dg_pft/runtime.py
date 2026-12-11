"""Shared, checkpoint-compatible model and image helpers."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_rgb(path):
    with Image.open(path) as image:
        array = np.array(image.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def save_rgb(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor[0].detach().clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
    Image.fromarray(array).save(path)


def load_model(model='dg-pft', checkpoint=None, device='cuda'):
    from basicsr.archs import build_network
    config_name = 'dg_pft' if model == 'dg-pft' else 'pft'
    config = yaml.safe_load((ROOT / f'configs/train/{config_name}_x4_50k.yml').read_text())
    network = build_network(config['network_g'])
    checkpoint = Path(checkpoint or ROOT / 'checkpoints' / f'{config_name}_x4_50k.pth')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    network.load_state_dict(state['params_ema'], strict=True)
    return network.to(device).eval()


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('Inference/training requires CUDA and the compiled ops_smm extension.')
    try:
        import smm_cuda
    except ImportError as exc:
        raise RuntimeError('Build the CUDA extension: pip install --no-build-isolation ./ops_smm') from exc
