# Personalized Drug Recommendation System

## Overview

A Streamlit web app that predicts personalized drug recommendations,
toxicity risk, and effectiveness for a patient using pharmacogenomic
(gene + phenotype) and clinical data. Models are CatBoost (one classifier
+ two regressors) trained on `data/final_v5_pharmgkb_dataset.csv`.

## Stack

- Python 3.11
- Streamlit (UI, port 5000)
- CatBoost (classifier + regressors)
- scikit-learn (split + metrics)
- pandas / numpy / joblib

## Layout

- `app.py` — single-file app: data loading, training, prediction,
  benchmark validation, and Streamlit UI.
- `data/final_v5_pharmgkb_dataset.csv` — training dataset.
- `models/drug_models.joblib` — cached trained models (auto-created).
- `.streamlit/config.toml` — server config (port 5000, headless).

## Run

`streamlit run app.py --server.port 5000`

The "Start application" workflow runs this automatically.

## Notes

- First launch trains the three CatBoost models, then caches them to
  `models/drug_models.joblib`. Use the sidebar "Retrain models" button
  to force a retrain.
- Benchmark validation runs 3 known pharmacogenomic cases (Codeine /
  CYP2D6 Poor, Clopidogrel / CYP2C19 Poor, Fluorouracil / DPYD Deficient)
  with PASS/FAIL checks based on thresholds (effectiveness < 0.4,
  toxicity > 0.7).
- No hardcoded pharmacogenomic rules are applied at prediction time —
  validation is fully separate from prediction.
