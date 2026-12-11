"""The exact float/uint8 and color conventions of the source benchmark."""
import math
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim


def compute_metrics(prediction, target, perceptual):
    h = min(prediction.shape[-2], target.shape[-2])
    w = min(prediction.shape[-1], target.shape[-1])
    if min(h, w) <= 18:
        raise ValueError('Image too small for crop4 and SSIM.')
    prediction = prediction[..., 4:h-4, 4:w-4].clamp(0, 1)
    target = target[..., 4:h-4, 4:w-4].clamp(0, 1)

    def bgr(tensor):
        return tensor.mul(255).round().byte().cpu().numpy()[0].transpose(1, 2, 0)[..., ::-1].copy()

    values = dict(
        psnr=float(calculate_psnr(bgr(prediction), bgr(target), crop_border=0, test_y_channel=True)),
        ssim=float(calculate_ssim(bgr(prediction), bgr(target), crop_border=0, test_y_channel=True)),
        lpips=float(perceptual(prediction * 2 - 1, target * 2 - 1).mean()),
        ori_mae=float((prediction - target).abs().mean()))
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f'Non-finite benchmark metrics: {values}')
    return values
