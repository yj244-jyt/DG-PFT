"""Paired LR/HR/reference dataset used by the B1 ablation."""

import os.path as osp

import random
from torch.utils import data
from torchvision.transforms.functional import normalize

from basicsr.data.transforms import augment
from basicsr.utils import FileClient, bgr2ycbcr, imfrombytes, img2tensor, scandir
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class PairedImageReferenceDataset(data.Dataset):
    """Read ``lq``, ``gt`` and a reference image with identical basenames.

    References are normally SinSR outputs at HR resolution.  The model owns
    the downsampling path, so this dataset deliberately does not resize them.
    Augmentations are applied identically to all three images and therefore do
    not introduce a spatial mismatch.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt.get('mean')
        self.std = opt.get('std')
        self.lq_folder = opt['dataroot_lq']
        self.gt_folder = opt['dataroot_gt']
        self.reference_folder = opt['dataroot_reference']
        self.filename_tmpl = opt.get('filename_tmpl', '{}')
        lq_names = set(scandir(self.lq_folder))
        ref_names = set(scandir(self.reference_folder))
        self.paths = []
        for gt_name in scandir(self.gt_folder):
            basename, ext = osp.splitext(osp.basename(gt_name))
            lq_name = f'{self.filename_tmpl.format(basename)}{ext}'
            if lq_name not in lq_names:
                raise FileNotFoundError(f'Missing LR pair for {gt_name}: {lq_name}')
            if lq_name in ref_names:
                ref_name = lq_name
            elif gt_name in ref_names:
                ref_name = gt_name
            else:
                raise FileNotFoundError(f'Missing reference pair for {gt_name} in {self.reference_folder}')
            self.paths.append({
                'lq_path': osp.join(self.lq_folder, lq_name),
                'gt_path': osp.join(self.gt_folder, gt_name),
                'reference_path': osp.join(self.reference_folder, ref_name),
            })
        if not self.paths:
            raise RuntimeError(f'No images found under {self.gt_folder}')

    def _read(self, path, key):
        img_bytes = self.file_client.get(path, key)
        return imfrombytes(img_bytes, float32=True)

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        scale = self.opt['scale']
        item = self.paths[index]
        img_gt = self._read(item['gt_path'], 'gt')
        img_lq = self._read(item['lq_path'], 'lq')
        img_ref = self._read(item['reference_path'], 'reference')

        if self.opt['phase'] == 'train':
            lq_patch = self.opt['gt_size'] // scale
            top = random.randint(0, img_lq.shape[0] - lq_patch)
            left = random.randint(0, img_lq.shape[1] - lq_patch)
            img_lq = img_lq[top:top + lq_patch, left:left + lq_patch, ...]
            top_gt, left_gt = top * scale, left * scale
            img_gt = img_gt[top_gt:top_gt + self.opt['gt_size'],
                            left_gt:left_gt + self.opt['gt_size'], ...]
            # Reference is HR and is cropped with the same target-space box.
            img_ref = img_ref[top_gt:top_gt + self.opt['gt_size'],
                              left_gt:left_gt + self.opt['gt_size'], ...]
            img_gt, img_lq, img_ref = augment(
                [img_gt, img_lq, img_ref], self.opt.get('use_hflip', True), self.opt.get('use_rot', True))
        else:
            img_gt = img_gt[:img_lq.shape[0] * scale, :img_lq.shape[1] * scale, :]

        if self.opt.get('color') == 'y':
            img_gt = bgr2ycbcr(img_gt, y_only=True)[..., None]
            img_lq = bgr2ycbcr(img_lq, y_only=True)[..., None]
            img_ref = bgr2ycbcr(img_ref, y_only=True)[..., None]
        img_gt, img_lq, img_ref = img2tensor([img_gt, img_lq, img_ref], bgr2rgb=True, float32=True)
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)
            normalize(img_ref, self.mean, self.std, inplace=True)
        return {
            'lq': img_lq,
            'gt': img_gt,
            'reference': img_ref,
            'lq_path': item['lq_path'],
            'gt_path': item['gt_path'],
            'reference_path': item['reference_path'],
        }

    def __len__(self):
        return len(self.paths)
