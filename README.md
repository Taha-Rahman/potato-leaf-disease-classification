# Potato Leaf Disease Classification — Research Reproducibility

This repository contains the Kaggle notebook source, archived model-run records, post-hoc analysis scripts, numerical tables, and selected research figures supporting the study **“Duplicate-Aware Comparative Evaluation of Deep Learning Architectures for Potato Leaf Disease Classification.”**

## Research at a glance

- Dataset: 4,072 potato-leaf images in three classes: Early Blight, Healthy, and Late Blight.
- Evaluation: stratified, duplicate-aware five-fold cross-validation with an inner validation subset for checkpoint selection.
- Duplicate audit: 35 verified two-image near-duplicate pairs were grouped; identified groups were kept within one partition.
- Main architectures: baseline CNN, AlexNet-inspired CNN, GoogLeNet-inspired CNN, CNN–Inception hybrid, MobileNetV2, and ResNet50V2.
- Additional experiments: two baseline-CNN ablations.
- Total recorded training runs: 40.
- Best observed pooled out-of-fold result: AlexNet-inspired CNN, 97.86% accuracy and 97.83% macro-F1, with 413,219 parameters.
- MobileNetV2 achieved 97.64% pooled accuracy. The recorded paired comparison did not establish a statistically significant difference (Holm-adjusted McNemar p = 0.4847).

**Important interpretation:** 97.86% is an internal out-of-fold result on the study dataset, not an independent field-test result. The study does not claim state-of-the-art superiority or validated field reliability. External validation and repeated grouped evaluation remain future work.

## Repository contents

```text
.
├── notebooks/
│   └── potato-leaf-disease-classification.ipynb
├── audit/
│   ├── prediction_audit.py
│   ├── *.csv
│   └── config.json
├── results/
│   ├── figures/           # numerical result plots (no Grad-CAM leaf-photo panels)
│   └── *.csv, *.json, *.tex
└── paper_figures/         # selected architecture and result figures
```

The public notebook retains code, execution counts, and text outputs. Embedded image and rich-HTML outputs were removed from this public copy to avoid redistributing dataset-derived photographs before image-reuse permissions are confirmed. The original notebook and source data should be retained by the author.

## Dataset access

The dataset itself is **not included** in this repository. Obtain it from the original Kaggle dataset cited as reference [46] in the article, and follow that source's current licence and terms. Do not upload the complete dataset or additional sample photographs unless the licence and image-reuse permissions explicitly allow redistribution.

The notebook expects the dataset folders `Training`, `Validation`, and `Testing` to be available in its configured data location. Review the data-path cell before running it in a new Kaggle notebook.

## Recorded software and hardware environment

- Platform: Kaggle Notebook
- Accelerator: NVIDIA T4 ×2 (author-reported; two GPU devices were visible)
- TensorFlow: 2.21.0
- Keras: 3.13.2
- Also used: NumPy, pandas, scikit-learn, Pillow, SciPy, and Matplotlib
- Python and supplementary package versions were not recorded in the archived run; they are intentionally not guessed here.

The notebook was run in the original Kaggle environment. A fresh run may require adapting package versions and data paths. The exact original environment cannot be fully reconstructed from the saved metadata.

## Reproducing the post-hoc analysis

The archived per-run records are stored in `audit/potato_journal_results_all.zip`; summary files and numerical plots are in `results/` and `audit/`.

The post-hoc prediction audit script and its input archive are included in `audit/`. Run:

```bash
python audit/prediction_audit.py
```

It requires NumPy, Matplotlib, and scikit-learn. The script reads the archived per-fold NPZ predictions from `audit/potato_journal_results_all.zip` and regenerates the additional calibration, confidence, fold-sensitivity, and group-weighting calculations. It does **not** retrain the neural networks.

## Key limitations

1. No independently collected field-site, season, cultivar, or camera holdout was evaluated.
2. The study used one set of five outer folds and one seed per fold; repeated grouped cross-validation remains necessary.
3. The best architecture was selected after comparing the same outer-fold results, so a separate untouched confirmation set or nested model-selection experiment is needed for a confirmatory estimate.
4. Group IDs were not exported in the archive; exact group-level bootstrap estimates were therefore not calculated.
5. Confidence-threshold analysis is retrospective and does not validate an operational referral threshold.
6. Grad-CAM results are qualitative; attribution faithfulness was not quantitatively tested.
7. The literature review is focused and outcome-filtered, not a systematic review or matched benchmark.

## Academic and reuse note

This repository is provided as a record of the research implementation and supporting analysis. No separate open-source licence has been assigned to the code. Public visibility does not by itself grant permission to reuse the code or dataset images. Confirm the dataset licence and your university's requirements before further redistribution.

## Citation

If you use this repository, cite the accompanying article and the original dataset source. Add the final article citation here once your instructor confirms the required citation details.
