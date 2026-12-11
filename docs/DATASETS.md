# Datasets and Provenance

## Training data: download separately

The DG-PFT/PFT-light experiment uses the 800 DIV2K training pairs with bicubic ×4 degradation. No training images or generated training references are included in Git or the release.

- [Official DIV2K website and terms](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- [DIV2K training HR archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip)
- [DIV2K training bicubic ×4 LR archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X4.zip)

Extract both under `datasets/DIV2K/`, retaining the official folder names. Generate the frozen SinSR reference cache with the command in the README. DIV2K is supplied by its authors for academic research; images retain their original copyright.

## Released test inputs

| Dataset | Image pairs | Source mirror |
|---|---:|---|
| Set5 | 5 | [eugenesiow/Set5](https://huggingface.co/datasets/eugenesiow/Set5) |
| Set14 | 14 | [eugenesiow/Set14](https://huggingface.co/datasets/eugenesiow/Set14) |
| B100 / BSD100 | 100 | [eugenesiow/BSD100](https://huggingface.co/datasets/eugenesiow/BSD100) |
| Urban100 | 100 | [eugenesiow/Urban100](https://huggingface.co/datasets/eugenesiow/Urban100) |

The release repackages the exact LR/HR image bytes used in the archived benchmark into `test_datasets_x4.tar.gz`. `sinsr_v2_test_references.tar.gz` contains only generated references for those same 219 test inputs. Dataset paths and individual SHA-256 values are recorded in [input_manifest.json](../results/benchmark/input_manifest.json); original source archive URLs and hashes are preserved in [dataset_sources.json](dataset_sources.json).

These mirrors were not verified byte-identical to PFT's original Google Drive benchmark download. Manga109 was unavailable in the specified package and is not included in the reported table. Benchmark images retain their original dataset terms and copyright; the repository's source-code license does not relicense them.

```text
datasets/
├── TestDataSR/
│   ├── HR/{Set5,Set14,B100,Urban100}/x4/
│   └── LR/LRBI/{Set5,Set14,B100,Urban100}/x4/
└── references/{Set5,Set14,B100,Urban100}/
```

## Dataset citation

```bibtex
@inproceedings{agustsson2017div2k,
  title={NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study},
  author={Agustsson, Eirikur and Timofte, Radu},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops},
  year={2017}
}
```
