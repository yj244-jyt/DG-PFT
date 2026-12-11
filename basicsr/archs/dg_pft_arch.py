"""DG-PFT and its attention-direction ablation. State keys match the 50K release."""
import torch
from torch import nn
from torch.nn import functional as F
from basicsr.utils.registry import ARCH_REGISTRY
from .pft_arch import PFT, window_partition, window_reverse

class _ReferenceBranchMixin:
    """Shared reference encoder and checkpoint-compatible freezing helpers."""

    def _init_reference_branch(self, reference_scale=4, freeze_pft=False):
        if reference_scale not in (2, 4, 8):
            raise ValueError('reference_scale must be 2, 4, or 8.')
        self.reference_scale = int(reference_scale)
        hidden = max(self.embed_dim // 2, 8)
        layers = []
        channels = 3
        remaining = self.reference_scale
        while remaining > 1:
            stride = 2 if remaining % 2 == 0 else remaining
            out_channels = hidden if remaining > stride else self.embed_dim
            layers.extend([nn.Conv2d(channels, out_channels, 3, stride=stride, padding=1), nn.GELU()])
            channels = out_channels
            remaining //= stride
        self.reference_encoder = nn.Sequential(*layers)
        self.reference_fusion = nn.Conv2d(self.embed_dim, self.embed_dim, 1)
        self.freeze_pft = bool(freeze_pft)
        if self.freeze_pft:
            for name, parameter in self.named_parameters():
                if not (name.startswith('reference_encoder') or name.startswith('reference_fusion')
                        or name.startswith('cross_attention') or name.startswith('residual_adapter')
                        or name in ('gamma',)):
                    parameter.requires_grad_(False)

    def _reference_feature_shared(self, reference, size, dtype, device):
        if reference is None:
            return None
        reference = reference.detach().to(device=device, dtype=dtype)
        # Mirror-pad the HR observation to the same field of view as padded
        # LR; resizing the unpadded reference would distort pixel alignment.
        rh, rw = size[0] * self.reference_scale, size[1] * self.reference_scale
        reference = torch.cat([reference, reference.flip(2)], 2)[..., :rh, :]
        reference = torch.cat([reference, reference.flip(3)], 3)[..., :rw]
        self.mean = self.mean.type_as(reference)
        reference = (reference - self.mean) * self.img_range
        feature = self.reference_encoder(reference)
        if feature.shape[-2:] != size:
            feature = F.interpolate(feature, size=size, mode='bilinear', align_corners=False)
        return self.reference_fusion(feature)

    def _finish_sr(self, body, x, h_ori, w_ori):
        if self.upsampler == 'pixelshuffle':
            body = self.conv_before_upsample(body)
            output = self.conv_last(self.upsample(body))
        elif self.upsampler == 'pixelshuffledirect':
            output = self.upsample(body)
        elif self.upsampler == 'nearest+conv':
            body = self.conv_before_upsample(body)
            body = self.lrelu(self.conv_up1(F.interpolate(body, scale_factor=2, mode='nearest')))
            body = self.lrelu(self.conv_up2(F.interpolate(body, scale_factor=2, mode='nearest')))
            output = self.conv_last(self.lrelu(self.conv_hr(body)))
        else:
            output = x + self.conv_last(body)
        output = output / self.img_range + self.mean
        return output[..., :h_ori * self.upscale, :w_ori * self.upscale]


@ARCH_REGISTRY.register()
class DGPFT(_ReferenceBranchMixin, PFT):
    """Diffusion-Guided Progressive Focused Transformer, with one shallow cross-attention adapter."""

    def __init__(self, reference_scale=4, freeze_pft=False, attention_heads=4,
                 attention_window=8, gamma_init=0.0, **kwargs):
        super().__init__(**kwargs)
        if self.embed_dim % attention_heads != 0:
            raise ValueError('embed_dim must be divisible by attention_heads.')
        self._init_reference_branch(reference_scale, freeze_pft)
        self.attention_window = int(attention_window)
        self.cross_attention_norm_q = nn.LayerNorm(self.embed_dim)
        self.cross_attention_norm_kv = nn.LayerNorm(self.embed_dim)
        self.cross_attention = nn.MultiheadAttention(
            self.embed_dim, attention_heads, batch_first=True)
        self.cross_attention_out = nn.Linear(self.embed_dim, self.embed_dim)
        # Zero residual scale preserves the B0 function while retaining a live
        # gradient through gamma on the first optimizer step.
        # The residual scale is an explicit experiment parameter.  Keeping the
        # default at zero preserves the historical A architecture, while new
        # runs can audit nonzero initial cross-attention strength without
        # loading any pretrained PFT weights.
        self.gamma = nn.Parameter(torch.full((1,), float(gamma_init)))

    def _window_cross_attention(self, query, reference):
        b, c, h, w = query.shape
        original_h, original_w = h, w
        ws = min(self.attention_window, h, w)
        if h % ws or w % ws:
            ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
            query = F.pad(query, (0, pw, 0, ph), mode='reflect')
            reference = F.pad(reference, (0, pw, 0, ph), mode='reflect')
            h, w = h + ph, w + pw
        q = window_partition(query.permute(0, 2, 3, 1), ws).view(-1, ws * ws, c)
        kv = window_partition(reference.permute(0, 2, 3, 1), ws).view(-1, ws * ws, c)
        q = self.cross_attention_norm_q(q)
        kv = self.cross_attention_norm_kv(kv)
        update, _ = self.cross_attention(q, kv, kv, need_weights=False)
        update = self.cross_attention_out(update)
        update = window_reverse(update.view(-1, ws, ws, c), ws, h, w)
        return update.permute(0, 3, 1, 2)[..., :original_h, :original_w]

    def forward(self, x, reference=None):
        h_ori, w_ori = x.size()[-2], x.size()[-1]
        mod = self.window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        params = {'attn_mask': self.calculate_mask([h, w]).to(x.device),
                  'rpi_sa': self.relative_position_index_SA}
        x_first = self.conv_first(x)
        reference_feature = self._reference_feature_shared(reference, (h, w), x_first.dtype, x_first.device)
        if reference_feature is not None:
            if not self.training:
                self.last_adapter_stats = {
                    'gamma': float(self.gamma.detach()),
                    'feature_mean_gap': float((reference_feature.mean((2, 3)) - x_first.mean((2, 3))).abs().mean()),
                    'feature_std_gap': float((reference_feature.std((2, 3), unbiased=False) - x_first.std((2, 3), unbiased=False)).abs().mean()),
                }
            x_first = x_first + self.gamma * self._window_cross_attention(x_first, reference_feature)
        body = self.conv_after_body(self.forward_features(x_first, params)) + x_first
        return self._finish_sr(body, x, h_ori, w_ori)


@ARCH_REGISTRY.register()
class DG_PFTReverseCrossAttention(DGPFT):
    """Reverse of :class:`DGPFT` with the two feature roles swapped.

    The caller still passes ``x_first`` as the first argument and the encoded
    SinSR reference as the second argument.  Inside each window the reference
    produces Q, while the PFT feature produces K and V; the resulting update is
    injected into the PFT shallow feature before the PFT trunk.
    """

    def _window_cross_attention(self, query, reference):
        b, c, h, w = query.shape
        original_h, original_w = h, w
        ws = min(self.attention_window, h, w)
        if h % ws or w % ws:
            ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
            query = F.pad(query, (0, pw, 0, ph), mode='reflect')
            reference = F.pad(reference, (0, pw, 0, ph), mode='reflect')
            h, w = h + ph, w + pw
        # Reverse direction: SinSR reference -> Q; PFT shallow feature -> K/V.
        q = window_partition(reference.permute(0, 2, 3, 1), ws).view(-1, ws * ws, c)
        kv = window_partition(query.permute(0, 2, 3, 1), ws).view(-1, ws * ws, c)
        q = self.cross_attention_norm_q(q)
        kv = self.cross_attention_norm_kv(kv)
        update, _ = self.cross_attention(q, kv, kv, need_weights=False)
        update = self.cross_attention_out(update)
        update = window_reverse(update.view(-1, ws, ws, c), ws, h, w)
        return update.permute(0, 3, 1, 2)[..., :original_h, :original_w]
