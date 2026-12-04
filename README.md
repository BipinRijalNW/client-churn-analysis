# Client Churn Analysis — Weblink Nepal

**A complete data-analysis workflow: data cleaning → exploratory analysis → feature engineering → the key comparison that identified early-stage engagement as the dominant churn driver.**

This repository demonstrates the analysis workflow I developed during my 12-week internship as a **Data Analyst Intern at Weblink Nepal** (Kathmandu), where I investigated the key drivers of customer churn for the company's client base and recommended a proactive client-onboarding program as the retention intervention.

## About the data (please read)

The original internship dataset — 500 anonymized client records extracted from the company's CRM — is **proprietary and is not included here.** This repository rebuilds the workflow on a **synthetic dataset** that mirrors the original's schema, its data-quality problems, and its headline pattern:

| Property | Original (internship) | This repo |
|---|---|---|
| Records | 500 anonymized client records | 500 synthetic client records |
| Data-quality problems | industry label typos · missing values · mixed date formats | same, by construction |
| Overall churn | ~19% | 18.4% |
| Churn, engaged clients | ~11% | 11.6% |
| Churn, unengaged clients | ~77% | 78.4% |

`generate_synthetic_data.py` is **seeded and deterministic** — it reproduces `data/synthetic_clients_weblink_nepal.csv` exactly on every run, and it documents openly how the synthetic data is constructed.

## What the analysis does

1. **Cleans a realistically messy client file** — standardizes industry-label typos, median-imputes missing contract values and ratings, and repairs contract dates that arrive in *three different formats* (a single-format parse strands ~250 rows; a format cascade recovers all 500).
2. **Profiles churn** — overall rate, then churn by industry and by service package (neither explains much).
3. **Engineers an early-engagement feature** — `EngagementStatus`, from whether the client submitted at least one support ticket in their first three months.
4. **Compares churn between the groups** — unengaged clients churned at **78.4% versus 11.6%** for engaged clients, roughly a **7-fold difference**, mirroring the internship report's stated real-data finding that such clients were *"nearly 8 times more likely to leave."*

## What this analysis is — and is not

This is an **exploratory, group-comparison analysis.** No predictive model is trained here. The internship report itself named the next steps, and they remain the natural extensions: (1) a logistic-regression or tree-based classifier with proper train/test evaluation to build an automated churn-scoring system, and (2) an A/B test of the onboarding program to establish causal impact.

## Repository layout

| Path | Description |
|---|---|
| `client_churn_analysis.ipynb` | The full analysis, with executed outputs and charts |
| `generate_synthetic_data.py` | Seeded generator for the synthetic dataset |
| `data/synthetic_clients_weblink_nepal.csv` | The synthetic dataset (regenerable) |
| `requirements.txt` | Python dependencies |

## Running it

```bash
python -m pip install -r requirements.txt
python generate_synthetic_data.py        # optional — the CSV is already included
jupyter notebook client_churn_analysis.ipynb
```

The notebook reads `data/synthetic_clients_weblink_nepal.csv` relative to the repository root. In Google Colab, upload the CSV (or replace the `read_csv` call with `from google.colab import files; files.upload()`).
