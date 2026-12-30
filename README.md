# Telco Customer Churn — K-Means Clustering & Random Forest Prediction

An end-to-end customer-churn analysis on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): exploratory data analysis, unsupervised segmentation with **K-Means**, and supervised churn prediction with **Random Forest**, including class-imbalance handling.

*Course project — Programming Language Design.*

## Highlights

| Stage | Result |
|---|---|
| Churn rate | 26.5% of 7,043 customers |
| Best K (K-Means) | k = 2 (Silhouette 0.254, Davies–Bouldin 1.33) |
| High-risk cluster | 31.8% churn vs. 7.4% in the low-risk cluster |
| Random Forest (test) | Accuracy 0.793 · F1 0.567 (imbalanced, no weighting) |
| Random Forest (class-weighted) | Accuracy 0.788 · F1 0.556 |
| Top features | `TotalCharges`, `tenure`, `MonthlyCharges`, `Contract`, `InternetService` |

The clusters only weakly align with the churn label (ARI ≈ −0.07, NMI ≈ 0.06), showing that unsupervised segmentation captures spending/loyalty patterns rather than churn itself — the supervised model is required for prediction.

## Project structure

```
├── churn_analysis.ipynb                 # full pipeline, executed with outputs
├── WA_Fn-UseC_-Telco-Customer-Churn.csv # input dataset (7043 rows)
├── results.json                         # summary of every numeric result
├── figures/                             # 12 publication-quality charts (dpi=200)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook churn_analysis.ipynb
```

Run all cells top-to-bottom. Every result is reproducible with `random_state=42`; re-running regenerates `figures/` and `results.json`.

## Methodology

1. **EDA** — target distribution, churn by contract type, tenure and monthly-charge effects.
2. **Preprocessing** — `TotalCharges` to numeric, one-hot encoding of 15 categorical columns (46 features), 80/20 stratified split.
3. **K-Means** — k from 2 to 10 scored with Silhouette and Davies–Bouldin; cluster profiling via PCA and cluster-wise churn rates.
4. **Random Forest** — baseline vs. class-weighted training, confusion matrices and metric comparison, feature importance.

## License

[MIT](LICENSE)
