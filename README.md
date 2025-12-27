# 🌊 Microplastics ML Research: Rusanda Peloid ATR-FTIR

**Machine Learning pipeline for the identification and classification of microplastics using ATR-FTIR spectral data.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![ML](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research-green?style=for-the-badge)

## 📌 Overview

This repository contains a research-grade machine learning framework designed to analyze **Fourier Transform Infrared (FTIR) spectroscopy data**. The project focuses on automating the identification of microplastics isolated from environmental samples (specifically peloids) using statistical learning and interpretable AI.

The pipeline covers the full workflow: from raw spectral data processing to model training, evaluation, and chemical interpretability.

---

## 🔬 Dataset Information

**Source Study:**
> **Identification of microplastics isolated from Rusanda peloid (Serbia) with ATR-FTIR**

* **Context:** The data represents microplastic particles extracted from peloid (therapeutic mud) in the Rusanda nature reserve.
* **Data Type:** **ATR-FTIR Spectra** (Attenuated Total Reflectance - Fourier Transform Infrared Spectroscopy).
* **Features:** Spectral absorbance/transmittance values across specific wavenumbers (cm⁻¹).
* **Target:** Polymer types (e.g., Polyethylene, Polypropylene, Polystyrene, etc.) and natural organic matter.

> **Note on Data Access:**
> If the dataset is not included in this repo due to licensing, please place the raw `.csv` or spectral files in the `data/` directory.

---

## 🎯 Project Objectives

1.  **Automated Classification:** Develop ML classifiers (Random Forest, SVM, etc.) to distinguish between polymer types based on spectral fingerprints.
2.  **Chemical Interpretability:** Use **SHAP (SHapley Additive exPlanations)** to identify which wavenumbers (peaks) drive the model's decisions, correlating them with known chemical functional groups.
3.  **Reliability Assessment:** Evaluate human-vs-model or model-vs-model agreement using **Cohen’s Kappa**.
4.  **Reproducibility:** Provide a modular codebase for processing environmental spectroscopic data.

---

## 🗂 Repository Structure

```text
microplastics-ml-research/
│
├── data/                       # Raw ATR-FTIR spectra and processed datasets
├── models/                     # Serialized trained models (.pkl, .joblib)
├── notebooks/                  # Jupyter notebooks for interactive spectral analysis
├── reports/                    # Generated figures (confusion matrices, SHAP plots)
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── preprocessing.py        # Baseline correction, normalization, smoothing
│   └── utils.py                # Helper functions
│
├── config.py                   # Configuration (paths, hyperparameters, spectral ranges)
├── main.py                     # Main execution entry point
│
├── run_exploration.py          # EDA: Visualizing spectra and class distributions
├── run_training.py             # Training ML classifiers (RF, XGBoost, etc.)
├── run_shap.py                 # Feature importance & SHAP force plots
├── run_interpretability.py     # Linking spectral peaks to chemical logic
├── run_kappa_evaluation.py     # Inter-rater reliability analysis
├── run_chemical_interpretation.py # Deep dive into functional groups
│
├── requirements.txt            # Project dependencies
└── README.md                   # Documentation
