# ScienceQA figures for the PyTorch handbook

Run from the repository root after preparing the HDF5 splits.

```bash
python lectures_files/00_scripts_figures/generate_pytorch_figures.py
```

| Handbook entry | File in this directory |
| --- | --- |
| Lecture 1.1, §3.4, Figure 2, two-feature training scatter | scienceqa_scatter.png |
| Lecture 1.2, §1, Figure 1, image montage | scienceqa_montage.png |
| Lecture 1.2, §5.3, Figure 2, class balance | class_balance_full.png |
| Lecture 1.2, §5.4, Figure 3, RGB pixel densities | scienceqa_pixel_kde.png |
| Lecture 1.2, §5.5, Figure 4, mean image intensities | scienceqa_mean_intensity.png |
| Lecture 1.2, §5.6, Figure 5, random and intensity-extreme examples | scienceqa_quality_panel.png |

All figures use the binary ScienceQA training split. The montage explicitly balances labels and uses distinct images. The histogram and class balance count question/image rows. RGB densities are estimated from sampled pixels, including padding. Brightness extremes identify examples for visual inspection.
