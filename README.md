# Complementarity of frozen image-only and vision–language encoders for multi-label chest X-ray classification: A controlled evaluation of RAD-DINO and BioViL-T

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)

> _A controlled study of what a second frozen encoder adds to chest X-ray classification, and what three-branch hybrid fusion adds beyond early fusion._

---

## 🚀 Overview

The study compares frozen RAD-DINO and BioViL-T embeddings across three prediction head families on MIMIC-CXR-JPG and evaluates transfer to VinDr-CXR.

![Overview of the latent hybrid fusion architecture](./figures/architecture.png)

---

## ⚙️ Environment Setup

```bash
conda create -n cxr-fusion python=3.10
conda activate cxr-fusion
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

The code requires Python 3.10+ and PyTorch 2.1+. Select the PyTorch build matching your CUDA version, or the CPU build. [`requirements.txt`](requirements.txt) lists minimum dependency versions.

---

## 🧾 Data Preparation

Obtain credentialed access to [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) and prepare the RAD-DINO and BioViL-T caches. Set the cache paths in `configs/my_env.yaml` before running data preparation. [Cache format](data/README.md)

```bash
cp configs/default.yaml configs/my_env.yaml
python scripts/prepare_data.py --config configs/my_env.yaml
```

`prepare_data.py` aligns the two caches, applies U-Ones to the CheXpert labels, and saves the study partitions.

---

## 🧪 Experiments

```bash
python scripts/train.py            --config configs/my_env.yaml
python scripts/analyze_results.py  --config configs/my_env.yaml
python scripts/generate_report.py  --config configs/my_env.yaml
```

These scripts train the three refinement branches and evaluate four internal configurations, including hybrid fusion. Outputs are saved in `outputs/checkpoints/<case_name>/`. Training reuses compatible cached runs.

---

## 🔁 Reproducibility

The patient-disjoint split targets **70% / 10% / 20%** of studies for training, validation, and testing. Partitions are fixed across seeds 42–46. Run `prepare_data.py` again if you have an older aligned cache.

---

## 📂 Repository Structure

```
configs/default.yaml      # hyperparameters, seeds, and input/output paths
data/README.md            # requirements for the RAD-DINO and BioViL-T embedding caches
figures/                  # architecture figure
pyproject.toml            # package metadata and dependencies
requirements.txt          # minimum dependency versions

scripts/
    prepare_data.py       # align the two caches, create the fixed split, and run the diagnostic
    train.py              # train the three branches per seed and evaluate the four configurations
    analyze_results.py    # figures, confidence intervals, and paired tests
    generate_report.py    # manuscript tables and their manifest

src/cxr_fusion/
    config.py             # typed configuration loaded from YAML
    utils.py              # seeding and identifier normalization
    data.py               # cache loading, cohort alignment, and label derivation
    representation.py     # train/validation linear-probe diagnostic of the raw embeddings
    datasets.py           # in-memory feature dataset
    models.py             # autoencoder, latent denoiser, and Transformer classifier
    losses.py             # asymmetric loss and mixup
    splits.py             # fixed patient-disjoint partitions and study-ID checks
    train.py              # three-stage branch training with checkpoint averaging
    fusion.py             # logit normalization, fusion weights, and thresholds
    evaluate.py           # seed-level aggregation, confidence intervals, and paired tests
    figures.py            # heatmap, ROC curves, and bar chart
    report.py             # hyperparameter, split, and manuscript tables
```

---

## 📌 Status

This release covers the four core internal refinement configurations, from cached embeddings to evaluation.

---

## 📄 License

MIT — see [`LICENSE`](LICENSE). This covers the code only; MIMIC-CXR, VinDr-CXR, RAD-DINO, and BioViL-T remain under their own respective licenses and data use agreements.

---

## ❤️ Acknowledgements

We gratefully build upon and acknowledge the following open-source projects and datasets:

- [**RAD-DINO**](https://huggingface.co/microsoft/rad-dino) — unimodal chest X-ray image encoder
- [**BioViL-T**](https://huggingface.co/microsoft/BiomedVLP-BioViL-T) — vision-language chest X-ray encoder
- [**MIMIC-CXR-JPG**](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) — the chest X-ray dataset and CheXpert-style labels used for all internal experiments
- [**VinDr-CXR**](https://physionet.org/content/vindr-cxr/1.0.0/) — the external validation cohort
