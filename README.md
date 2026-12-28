# Human Action Recognition from Video Sequences

Evaluation of [ActionCLIP](https://github.com/sallymmx/ActionCLIP) on low-light videos (ARID v1.5, 11 actions, 6,207 clips), with reduced fine-tuning runs. Everything runs on a CPU.

## Results

| Method | Test clips | Top-1 (%) |
|---|---|---|
| Zero-shot, all clips | 6,207 | 20.51 |
| Zero-shot, test split | 1,863 | 20.08 |
| Linear head, text init | 1,863 | 59.42 |
| Attention pooling head, text init | 1,863 | 60.71 |
| Text-side training, 3 epochs | 1,863 | 67.74 |
| Linear classifier, random init | 1,863 | 69.40 |
| Last two visual blocks, 1 epoch | 1,863 | 80.68 |

The 70/30 split is random over clips, and every test clip belongs to a clip group that also has training clips. The trained results are therefore likely higher than they would be on unseen groups. Each run uses one seed.

![Comparison of methods](figures/fig4_method_comparison.png)

Training and validation curves:

![Training and validation curves](figures/fig7_validation_curves.png)

## Installation

Python 3.12:

```
pip install torch==2.4.1 torchvision==0.19.1 opencv-python pandas scikit-learn matplotlib dotmap pyyaml tqdm ftfy regex RandAugment setuptools
```

## Running

Download ARID v1.5 from the [project page](https://xuyu0010.github.io/arid) and extract `clips_v1.5` into `data/ARID_raw`. The dataset (7.9 GB) is not part of this repository. Then, from the project folder:

```
python code/scripts/prepare_arid.py                 # 8 frames per clip and the list files
python code/scripts/arid_eval_cpu.py                # zero-shot evaluation, about 36 minutes
python code/scripts/make_figures.py                 # confusion matrix and per-class F1
python code/scripts/extract_features.py             # cached frame embeddings
python code/scripts/train_heads.py                  # trained heads
python code/scripts/train_actionclip_ce.py          # text-side training
python code/scripts/train_actionclip_visual_ft.py   # last two visual blocks, about 82 minutes
python code/scripts/make_training_figures.py        # loss curves and comparison
python code/scripts/make_sample_frames.py           # example frames
```

CLIP ViT-B/32 weights are downloaded on the first run.

## Structure

| Folder | Contents |
|---|---|
| `code/scripts` | Scripts written for this project |
| `code/configs` | Configuration of the zero-shot run |
| `code/ActionCLIP_official_modified` | Official ActionCLIP code with small compatibility changes |
| `lists` | Class names and clip list |
| `results` | Metrics, predictions, confusion matrices and training logs |
| `figures`, `screenshots` | Figures and terminal screenshots |

Changes to the official code: `np.int` replaced by `int` in `datasets/datasets.py` (three places), and a new `RandAugment.py` that imports the `randaugment` package.

## Credits

- **ActionCLIP**: M. Wang, J. Xing, Y. Liu, arXiv:2109.08472. The code in `code/ActionCLIP_official_modified` keeps its original MIT licence.
- **ARID**: Y. Xu et al., "ARID: A New Dataset for Recognizing Action in the Dark", arXiv:2006.03876. The dataset is under CC BY 4.0. Frames from it appear in `figures/fig5_sample_predictions.png` and `figures/fig6_training_samples.png`; some are brightened for viewing.
- **CLIP**: A. Radford et al., ICML 2021.
