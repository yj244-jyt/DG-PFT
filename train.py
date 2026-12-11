#!/usr/bin/env python3
"""Train DG-PFT/PFT using BasicSR and the selected sparse backward recipe."""
from pathlib import Path


def main():
    import basicsr.train as training
    from basicsr.models import build_model

    def build(opt):
        model = build_model(opt)
        if opt.get('smm_backward', 'safe') == 'safe':
            from basicsr.archs.pft_safe_smm import safe_native_forward
            network = model.get_bare_model(model.net_g)
            forward = network.forward

            def safe_forward(*args, **kwargs):
                with safe_native_forward():
                    return forward(*args, **kwargs)

            network.forward = safe_forward
        elif opt['smm_backward'] != 'legacy':
            raise ValueError('smm_backward must be safe or legacy')
        return model

    training.build_model = build
    training.train_pipeline(str(Path(__file__).resolve().parent))


if __name__ == '__main__':
    main()
