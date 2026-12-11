# Adapted from SinSR-related experiment code. See third_party/SinSR/LICENSE (CC BY-NC-SA 4.0).
"""Frozen SinSR + frozen PFT reference feature + one trainable window adapter.

The module keeps the SinSR diffusion schedule and decoder intact.  A hook on
the first SinSR U-Net block replaces its output with the residual cross
attention update.  This is deliberately small: only the reference projection,
Q/K/V/O, LayerNorms and gamma are trainable.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    b, h, w, c = x.shape
    return x.view(b, h // ws, ws, w // ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)


def window_reverse(x: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    b = x.shape[0] // ((h // ws) * (w // ws))
    return x.view(b, h // ws, w // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowCrossAttentionAdapter(nn.Module):
    def __init__(self, sin_channels: int, pft_channels: int, window_size: int = 8,
                 heads: int = 4, gamma_init: float = 0.0):
        super().__init__()
        if sin_channels % heads:
            raise ValueError(f"sin_channels={sin_channels} is not divisible by heads={heads}")
        self.sin_channels = sin_channels
        self.window_size = int(window_size)
        self.heads = int(heads)
        self.reference_projection = nn.Conv2d(pft_channels, sin_channels, 1)
        self.norm_q = nn.LayerNorm(sin_channels)
        self.norm_kv = nn.LayerNorm(sin_channels)
        self.q = nn.Linear(sin_channels, sin_channels)
        self.k = nn.Linear(sin_channels, sin_channels)
        self.v = nn.Linear(sin_channels, sin_channels)
        self.out = nn.Linear(sin_channels, sin_channels)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, h_s: torch.Tensor, f_p: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if h_s.ndim != 4 or f_p.ndim != 4:
            raise ValueError("SinSR and PFT features must be BCHW tensors")
        b, c, h0, w0 = h_s.shape
        if f_p.shape[-2:] != (h0, w0):
            raise ValueError("Reference and SinSR feature spatial scales must match exactly")
        f_p = self.reference_projection(f_p)
        ws = min(self.window_size, h0, w0)
        hp = (ws - h0 % ws) % ws
        wp = (ws - w0 % ws) % ws
        hs = F.pad(h_s, (0, wp, 0, hp), mode="reflect")
        fp = F.pad(f_p, (0, wp, 0, hp), mode="reflect")
        h, w = hs.shape[-2:]
        q = window_partition(hs.permute(0, 2, 3, 1), ws)
        kv = window_partition(fp.permute(0, 2, 3, 1), ws)
        q = self.q(self.norm_q(q)).view(q.shape[0], q.shape[1], self.heads, c // self.heads).transpose(1, 2)
        k = self.k(self.norm_kv(kv)).view(kv.shape[0], kv.shape[1], self.heads, c // self.heads).transpose(1, 2)
        v = self.v(self.norm_kv(kv)).view(kv.shape[0], kv.shape[1], self.heads, c // self.heads).transpose(1, 2)
        update = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(q.shape[0], q.shape[2], c)
        update = self.out(update)
        update = window_reverse(update, ws, h, w).permute(0, 3, 1, 2)[..., :h0, :w0]
        scaled = self.gamma * update
        stats = {
            "gamma": self.gamma.detach().clone(),
            "update_l2": update.detach().float().norm(),
            "update_rms": update.detach().float().square().mean().sqrt(),
            "relative_influence": scaled.detach().float().norm() / (h_s.detach().float().norm() + 1e-6),
        }
        return h_s + scaled, stats


class SinSRPFTAdapter(nn.Module):
    """Adapter wrapper around instantiated official SinSR and PFT modules."""
    def __init__(self, sinsr_model: nn.Module, pft_feature: nn.Module,
                 adapter: WindowCrossAttentionAdapter, diffusion, autoencoder,
                 device: torch.device, reference_mode: str = "image"):
        super().__init__()
        if reference_mode not in {"image", "features"}:
            raise ValueError(reference_mode)
        self.reference_mode = reference_mode
        self.sinsr_model = sinsr_model.eval()
        self.pft_feature = pft_feature.eval()
        self.adapter = adapter
        self.diffusion = diffusion
        self.autoencoder = autoencoder.eval()
        self.device = device
        for p in self.sinsr_model.parameters():
            p.requires_grad_(False)
        for p in self.pft_feature.parameters():
            p.requires_grad_(False)
        for p in self.autoencoder.parameters():
            p.requires_grad_(False)
        self.enabled = True
        self._feature: Optional[torch.Tensor] = None
        self._stats: Dict[str, torch.Tensor] = {}
        self._hook = self.sinsr_model.input_blocks[0].register_forward_hook(self._adapter_hook)

    def _adapter_hook(self, _module, _inputs, output):
        if not self.enabled:
            return output
        if self._feature is None:
            raise RuntimeError("PFT feature was not set before SinSR forward")
        # Keep tiny zero-gate startup gradients in FP32; backbone stays AMP.
        with torch.autocast("cuda", enabled=False):
            out, stats = self.adapter(output.float(), self._feature.float())
        out = out.to(output.dtype)
        self._stats = stats
        return out

    @torch.no_grad()
    def extract_pft_feature(self, lq: torch.Tensor) -> torch.Tensor:
        if any(n % self.pft_feature.window_size for n in lq.shape[-2:]):
            raise ValueError("Pad LR to PFT window multiple before feature extraction")
        pft = self.pft_feature
        if self.reference_mode == "image":
            # Keep the RGB output unquantized; rearrange HR pixels onto the LR grid.
            return F.pixel_unshuffle(pft(lq).clamp(0, 1), 4).detach()
        mean = pft.mean.to(device=lq.device, dtype=lq.dtype)
        x = pft.conv_first((lq - mean) * pft.img_range)
        params = {'attn_mask': pft.calculate_mask(lq.shape[-2:]).to(lq.device),
                  'rpi_sa': pft.relative_position_index_SA}
        return (pft.conv_after_body(pft.forward_features(x, params)) + x).detach()

    @torch.no_grad()
    def official(self, lq, noise):
        self.enabled = False
        y = lq * 2 - 1
        try:
            return self.diffusion.p_sample_loop(y, self.sinsr_model,
                first_stage_model=self.autoencoder, noise=noise, clip_denoised=False,
                model_kwargs={'lq': y}, one_step=True)
        finally:
            self.enabled = True

    def forward(self, lq: torch.Tensor, noise: Optional[torch.Tensor] = None,
                zero_reference: bool = False, feature_override: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.no_grad():
            y0 = lq * 2 - 1
            z_y = self.diffusion.encode_first_stage(y0, self.autoencoder, up_sample=True)
            if noise is None:
                noise = torch.randn_like(z_y)
            z_sample = self.diffusion.prior_sample(z_y, noise)
        self._feature = self.extract_pft_feature(lq) if feature_override is None else feature_override.detach()
        if zero_reference:
            self._feature = torch.zeros_like(self._feature)
        t = torch.full((lq.shape[0],), self.diffusion.num_timesteps - 1,
                       device=lq.device, dtype=torch.long)
        out = self.diffusion.p_mean_variance(
            self.sinsr_model, z_sample, z_y, t, clip_denoised=False,
            model_kwargs={"lq": y0})
        # Keep the official VQ decoder in the computation graph for adapter gradients.
        sr = self.diffusion.decode_first_stage(out["pred_xstart"], self.autoencoder, no_grad=False)
        stats = dict(self._stats)
        self._feature = None
        return sr, stats

    def close(self):
        self._hook.remove()


def load_official_components(root: Path, sinsr_ckpt: Path, pft_ckpt: Path, device: torch.device):
    """Instantiate official SinSR and PFT weights without downloading anything."""
    root = root.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    # Import PFT first so the two repositories' different ``basicsr`` packages
    # cannot shadow one another.
    sys.path.insert(0, str(repo_root))
    from basicsr.archs.pft_arch import PFT
    # Native sparse CUDA kernels accept float32 only. Keep their math unchanged;
    # allow surrounding frozen PFT conv/linear operators to use autocast.
    import basicsr.archs.pft_arch as pft_module
    if not getattr(pft_module, '_adapter_amp_bridge', False):
        def bridge(original):
            class FP32Sparse:
                @staticmethod
                def apply(a, b, index):
                    with torch.autocast('cuda', enabled=False):
                        return original.apply(a.float(), b.float(), index)
            return FP32Sparse
        pft_module.SMM_QmK = bridge(pft_module.SMM_QmK)
        pft_module.SMM_AmV = bridge(pft_module.SMM_AmV)
        pft_module._adapter_amp_bridge = True
    sys.path.insert(0, str(root))
    from omegaconf import OmegaConf
    from utils import util_common, util_net
    cfg = OmegaConf.load(root / "configs/SinSR.yaml")
    cfg.model.ckpt_path = str(sinsr_ckpt)
    cfg.autoencoder.ckpt_path = str(repo_root / "checkpoints/autoencoder_vq_f4.pth")
    cfg.diffusion.params.timestep_respacing = 15
    diffusion = util_common.instantiate_from_config(cfg.diffusion)
    sinsr = util_common.instantiate_from_config(cfg.model).to(device)
    state = torch.load(sinsr_ckpt, map_location="cpu")
    util_net.reload_model(sinsr, state.get("state_dict", state))
    sinsr.eval()
    auto = util_common.instantiate_from_config(cfg.autoencoder).to(device)
    util_net.reload_model(auto, torch.load(cfg.autoencoder.ckpt_path, map_location="cpu"))
    auto.eval()

    kwargs = dict(upscale=4, in_chans=3, img_size=64, embed_dim=52,
                  depths=(2, 4, 6, 6, 6), num_heads=4,
                  num_topk=[1024,1024,256,256,256,256,128,128,128,128,128,128,64,64,64,64,64,64,32,32,32,32,32,32],
                  window_size=32, convffn_kernel_size=7, img_range=1., mlp_ratio=1,
                  upsampler="pixelshuffledirect", resi_connection="1conv", use_checkpoint=False)
    pft = PFT(**kwargs).to(device)
    ps = torch.load(pft_ckpt, map_location="cpu")
    util_net.reload_model(pft, ps.get("params_ema", ps.get("params", ps)))
    pft.eval()
    return sinsr, pft, diffusion, auto
