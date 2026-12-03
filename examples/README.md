# `facedyn` Tutorial and Reproduction Guide

This folder contains a five-part tutorial series accompanying the methodology article:

> Murphy, T. J., Cook, J., & Cuve, H. C. J. (2026). *`facedyn`: Interpretable, leakage-aware classification of facial Action Unit dynamics.* Manuscript submitted to *Affective Science*.

Each notebook is written as a self-contained walkthrough that both teaches how `facedyn` works and reproduces the analyses, figures, and reporting checklist from the worked example on the Cuve et al. (2026) emotion dataset (456 OpenFace 2.0 videos from 42 participants conveying anger, happiness, and sadness across posed and spoken conditions).

## Notebook Overview

Run the notebooks in numerical order. Each notebook reads shared settings from `settings.py` and checks a configuration fingerprint so cached outputs cannot go silently out of date.

| # | Notebook | What you will learn | Paper mapping | Typical runtime |
|---|---|---|---|---|
| 01 | [`01_data_preparation_and_splitting.ipynb`](01_data_preparation_and_splitting.ipynb) | Auditing frame level AU tables, interpolating low confidence frames, unifying frame rates, visualising per video smoothing with `RollingSmoother` and `plot_smoothing_comparison(..., mode="overlay")`, and auditing participant grouped cross-validation splits with `group_report()` and `RepeatedStratifiedGroupKFold`. | Sections 2.1–2.2, 3.1; Supplementary Figure S3; Checklist items 1–5 | ~10 s |
| 02 | [`02_nmf_facial_synergies.ipynb`](02_nmf_facial_synergies.ipynb) | Training fold standardisation (`ZScoreShiftNormalizer`), evaluating NMF rank via held-out masked cross-validation (`nmf_rank_cv_sweep()`, `plot_nmf_rank_cv()`) and cophenetic stability (`nmf_cophenetic_correlation()`), visualising facial synergies with representative AU star markers (`plot_nmf_basis_heatmap(..., mark_representative=True)`) and anatomical face maps (`plot_nmf_face_maps()`), auditing per AU reconstruction variance (`nmf_reconstruction_r2_per_au()`), and comparing posed against spoken bases. | Sections 2.3, 3.3; Figure 2; Supplementary Figure S2; Checklist item 7 | ~30 s (reusing saved rank sweep) or ~45 min from scratch |
| 03 | [`03_classification_and_interpretation.ipynb`](03_classification_and_interpretation.ipynb) | Running leakage-aware fold-internal classification (`cross_validate_pipeline()`), contextualising performance with four comparator baselines (tracking, duration, matched 3-AU static, all 17 AU static), computing participant cluster bootstrap confidence intervals and paired contrasts, plotting multiclass ROC curves (`plot_roc_ovr()`) and normalised confusion matrices (`plot_confusion_matrix()`), inspecting Boruta selection stability and correlated feature clusters (`correlated_feature_clusters()`, `plot_feature_clusters()`), and reading cross-validation averaged accumulated local effects (`plot_feature_effect()`). | Sections 2.4, 3.2–3.3; Figures 3–4; Supplementary Figure S1; Supplementary Tables S3 & S5; Checklist items 6, 8–12 | ~2 min (reusing cached folds; see below for running folds from scratch) |
| 04 | [`04_evaluation_pitfalls.ipynb`](04_evaluation_pitfalls.ipynb) | Substituting lightweight estimators into `cross_validate_pipeline()` to test common evaluation failures on the same dataset: a 2 × 2 data leakage comparison (participant vs video splitting × fold-internal vs fold-external preprocessing), 200 random seeds of a single participant grouped 80:20 hold-out split versus 10-repeat pooled out-of-fold CV, and auditing non-facial duration shortcuts. | Section 4; Figure 5; Table 3; Supplementary Table S4 | ~5 s (from saved tables), ~20 s (`QUICK_MODE=True`), or ~5 min (full 800-fit run) |
| 05 | [`05_reporting_checklist.ipynb`](05_reporting_checklist.ipynb) | Assembling the 13-item, software agnostic reporting checklist programmatically from saved outputs, running automated consistency checks across every reported metric, and exporting publication-ready CSV and Markdown tables. | Section 5; Table 4; Supplementary Table S2 | ~5 s |

## Installation and Setup

1. **Create the Python environment** (using Conda or an equivalent virtual environment):
   ```bash
   cd examples
   conda env create -f environment.yml
   conda activate facedyn-paper3
   ```
2. **Install `facedyn` with visualisation extras**:
   ```bash
   pip install "facedyn[viz]>=1.1.0"
   ```
3. **Obtain the processed AU dataset**:
   Download `cuve2026_au_frames.csv.gz` from the accompanying Zenodo archive (link in the published article; the 456 original per-video OpenFace CSVs from Cuve et al., 2026 are also publicly archived at https://osf.io/3nzk7/) and place it in `examples/data/`.
4. **Launch JupyterLab and run notebooks 01 to 05 in order**:
   ```bash
   jupyter lab
   ```

## Long-Running Steps and Caching

Two steps are computationally heavy when executed from scratch:

- **NMF masked rank sweep (Notebook 02):** 5 masked replicates across ranks *k* = 2 to 10 take ~45 minutes on a laptop. Notebook 02 reuses `results/nmf_rank_sweep.csv` when present and matching the configuration fingerprint; set `RECOMPUTE_SWEEP = True` to run it anew.
- **Full repeated Boruta cross-validation (Notebook 03):** 100 folds (50 posed + 50 spoken, each running 20 Boruta repeats inside the training fold) take several hours on a laptop. To allow safe interruption and resumption, folds can be executed fold by fold via `run_cv.py`:
  ```bash
  cd examples
  python run_cv.py q1 --workers 6
  ```
  Once saved to `cache/`, Notebook 03 loads all 100 folds in seconds.

All outputs generated when running the tutorials locally are written to `examples/outputs/`.
