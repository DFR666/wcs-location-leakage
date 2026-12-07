# Location leakage, not cascade architecture, explains apparent gains in camera-trap species classification

Code, result records and figures accompanying the manuscript.

This repository documents a re-evaluation of an eight-species camera-trap classifier under two
evaluation protocols. The central finding is that switching from an image-level random split to a
**camera-site-disjoint** split reduces macro-F1 by about 0.21, and that once this is controlled, a
two-stage cascade architecture performs *worse* than a matched single-stage model.

## Key results

| Model | Image-level split | Site-disjoint split | Change |
|---|---|---|---|
| Baseline (ResNet-18, cross-entropy) | 0.893 ± 0.006 | 0.683 ± 0.034 | −0.210 |
| Two-stage cascade | 0.851 ± 0.026 | 0.645 ± 0.004 | −0.206 |

Ablation under the site-disjoint protocol (macro-F1, mean ± SD of three seeds):

| Configuration | Macro-F1 | vs baseline |
|---|---|---|
| Baseline (no rebalancing, 224 px) | 0.683 ± 0.034 | — |
| + class-balanced sampling (224 px) | 0.689 ± 0.016 | +0.005 |
| + class balancing (320 px) | **0.714 ± 0.013** | **+0.031** |
| Two-stage cascade (balancing, 224 + 320 px) | 0.645 ± 0.004 | **−0.038** |

## Repository contents

```
create_allclass_site_split.py   rebuilds the camera-site-disjoint split from the raw image folders
p0_experiments.py               main experiment: 4 configurations x 2 protocols x 3 seeds
p1_experiments.py               leave-one-site-out CV, occlusion sensitivity, Grad-CAM
make_figures.py                 regenerates all figures from the saved result files

allclass_site_stats.csv         per-class image and site counts for each partition
site_assignment.csv             complete site -> partition assignment (reproducibility manifest)

p0_results/                     one JSON per run (accuracy, macro-F1, per-class report),
                                plus *_preds.npz holding raw predictions for confusion matrices
p1_results/                     leave-one-site-out and ablation/occlusion/Grad-CAM results
figures/                        manuscript figures (PNG 300 dpi and PDF vector)
manuscript/                     manuscript source (Markdown)
```

## Data

The images are **not** redistributed here. They come from the WCS Camera Traps dataset, available
from LILA BC: <https://lila.science/datasets/wcscameratraps/>.

To reproduce the splits, download the dataset and arrange the eight retained classes as
`images/<category_id>/`, using the WCS category identifiers `24`, `90`, `100`, `119`, `127`, `128`,
`149` and `154`, with filenames in the original `animals_XXXX_YYYY.jpg` form. Then run:

```bash
python create_allclass_site_split.py
```

This writes `allclass_site_split/` and reproduces `site_assignment.csv` exactly.

## Reproducing the experiments

```bash
# site-disjoint protocol: 4 configurations x 3 seeds
python p0_experiments.py --configs baseline single_bal single_bal_320 hierarchical \
    --seeds 42 123 2024

# image-level protocol (the comparison condition)
python p0_experiments.py --split-dir images_split --tag leaky \
    --configs baseline hierarchical --seeds 42 123 2024

# supplementary analyses
python p1_experiments.py --part all

# figures
python make_figures.py
```

All configurations train for a fixed 30 epochs and are evaluated using the final-epoch model;
no checkpoint selection is performed (see Section 2.4 of the manuscript for why).

## Environment

See `requirements.txt`. The experiments were run with Python 3.10, PyTorch 2.6.0 (CUDA 12.4) on a
single NVIDIA RTX 4060 Laptop GPU (8 GB). All runs completed in under 15 GPU-hours per protocol.

## Citation

If you use this code or the splits, please cite:

> Dong, F. (2026). *Location leakage, not cascade architecture, explains apparent gains in
> camera-trap species classification*. Zenodo. https://doi.org/10.5281/zenodo.24948961

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24948961.svg)](https://doi.org/10.5281/zenodo.24948961)

Version v1.0.0 is archived at https://doi.org/10.5281/zenodo.24948962.

## Licence

Please contact the author regarding reuse. The WCS Camera Traps images remain subject to their own
terms of use.
