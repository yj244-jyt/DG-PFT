"""BasicSR training wrapper for DG-PFT."""

from collections import OrderedDict

import torch
import torch.nn.functional as F

from basicsr.utils.registry import MODEL_REGISTRY
from .pft_model import PFTModel


@MODEL_REGISTRY.register()
class DGPFTModel(PFTModel):
    """Train/evaluate DG-PFT with LR, HR and reference tensors."""

    def feed_data(self, data):
        super().feed_data(data)
        self.reference = data['reference'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq, self.reference)
        l_total = 0
        loss_dict = OrderedDict()
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style
        l_total.backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)
        # Keep fusion diagnostics in the standard BasicSR training stream.
        # They are scalar snapshots and do not affect the loss or gradients.
        stats = getattr(self.net_g, 'last_adapter_stats', {})
        for key in ('gamma', 'gamma64', 'gamma128', 'gamma256', 'attention_abs',
                    'feature_mean_gap', 'feature_std_gap', 'fusion128_abs', 'fusion256_abs'):
            if key in stats:
                self.log_dict[key] = torch.as_tensor(stats[key], device=self.device)
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        net.eval()
        with torch.no_grad():
            self.output = net(self.lq, self.reference)
        if not hasattr(self, 'net_g_ema'):
            net.train()
