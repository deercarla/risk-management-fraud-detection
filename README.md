# Cost-Sensitive Credit Card Fraud Detection

Final project for *Quantitative Risk Management – An Application of Machine Learning* (Copenhagen Business School).

**Question:** how much of a fraud model's value comes from the classifier, and how much from how its scores are turned into decisions?

**Answer:** both matter to a similar degree, and they work best together. With a $10 review cost, LightGBM combined with a rule that weighs fraud probability by transaction amount avoids 61.7% of fraud losses net of review costs. A rule based on the amount alone, with no model, avoids 41.1%.

## How to run

1. Create an environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux
   pip install -r requirements.txt
   ```
2. Get the data from the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Put `train_transaction.csv` and `train_identity.csv` in a folder called `kaggle-data/`. The data is not included here. You can also point `FRAUD_DATA_DIR` to another folder, or let the notebook download the files with `kagglehub`.
3. Open `fraud_detection_cost_sensitive.ipynb`, restart the kernel and choose *Run All*.

For a quick trial, set `SAMPLE_FRAC = 0.3` in the configuration cell. Results will differ from the report.

## What is in the notebook

| Section | Content |
|---|---|
| 1–2 | Setup, data and exploratory analysis |
| 3–4 | Out-of-time split and real-time features |
| 5 | Logistic regression and LightGBM, class imbalance, calibration |
| 6 | Costs, decision rules, capacity, sensitivity and bootstrap |
| 7–8 | Explainability and weekly stability |
| 9–10 | Limitations and summary |
| Appendix A | Robustness check with the anonymised `V` features |

Figures are saved to `figures/` and tables to `results/`.
