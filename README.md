# Cost-Sensitive Credit Card Fraud Detection

**Does the model or the decision rule create the value?**

Final project for *Quantitative Risk Management – An Application of Machine Learning* (KAN-CPOLV2506U), Copenhagen Business School.
Author: Carla de Erausquin.

Most fraud-detection work compares classifiers on ROC-AUC. A bank, however, cares about money: the fraud it fails to stop and the cost of investigating alerts. This project uses the IEEE-CIS dataset (590,540 card-not-present transactions, 3.5% fraud) to compare a transparent logistic regression with a LightGBM model under a strict out-of-time evaluation. It then measures how much value comes from the classifier and how much from the rule that turns its predicted probabilities into decisions.

## Key results

Test month (82,325 transactions, $441k of fraud), review cost of $10 per alert, main specification with 65 features:

| Decision system | Savings vs. no model | Alerts |
|---|---:|---:|
| LightGBM, default threshold 0.5 | 25.6% | 1.6% |
| No model, amount only (flag if p̄ · amount > $10) | 41.1% | 9.1% |
| Logistic regression, cost-optimal threshold | 40.9% | 13.7% |
| LightGBM, cost-optimal threshold | 52.0% | 12.4% |
| Logistic regression, Bayes minimum-risk rule (p · amount > $10) | 54.6% | 12.3% |
| **LightGBM, Bayes minimum-risk rule** | **61.7%** | **6.0%** |

- **The decision rule is at least as important as the model.** Against the best fixed threshold, the Bayes rule adds 9.7 percentage points of savings for LightGBM (95% cluster-bootstrap interval 6.7–12.7). Switching from logistic regression to LightGBM under the Bayes rule adds 7.1 points (1.6–15.3). Relative to the default 0.5 threshold, the Bayes rule adds 36 points.
- **Value comes from combining probabilities with transaction amounts.** The amount alone saves 41%. Adding the LightGBM score to it adds 20.5 points [16.3, 25.5]. When analysts can only review a fixed share of transactions, logistic regression ranked by expected loss catches more fraud value than LightGBM ranked by probability alone, at every capacity from 0.5% to 10%.
- **Calibration matters as much as ranking.** Class weights leave LightGBM's AUC almost unchanged but miscalibrate its probabilities, cutting Bayes-rule savings from 61.7% to 38.6%. Isotonic recalibration on the validation period restores them to 62.6%. For logistic regression, re-balancing (class weights, under-sampling, SMOTE-NC) changes nothing once probabilities are corrected.
- **Several smaller effects are noise.** The client-behaviour features inspired by the Kaggle winners have bootstrap intervals for savings and PR-AUC that include zero.

## Repository contents

| Path | Contents |
|---|---|
| `fraud_detection_cost_sensitive.ipynb` | The full analysis, from data loading to every table and figure in the report |
| `figures/` | All figures, exported by the notebook |
| `results/` | All result tables as CSV, exported by the notebook |
| `report/` | LaTeX source of the written report (if included) |
| `requirements.txt` | Python dependencies |

## Reproducing the results

### 1. Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

The data is from the Kaggle competition [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection). It is not redistributed here. You need a Kaggle account that has accepted the competition rules. Only `train_transaction.csv` and `train_identity.csv` are used, since the competition test set has no public labels.

There are two ways to provide it:

- **Automatic download (default).** The notebook downloads the data with `kagglehub`. Set up your Kaggle API credentials first (see the [kagglehub documentation](https://github.com/Kaggle/kagglehub)).
- **Local copy.** Set the environment variable `FRAUD_DATA_DIR` to the folder containing the CSV files, either in your shell or in a cell at the top of the notebook:
  ```python
  import os
  os.environ["FRAUD_DATA_DIR"] = r"C:\path\to\kaggle-data"
  ```

### 3. Run

Open the notebook, restart the kernel and choose **Run All**. A full run takes roughly 15–30 minutes on a laptop. The slowest steps are SMOTE-NC, the LightGBM fits and the appendix that re-fits the models with the 339 anonymised `V` columns. For a quick test, set `SAMPLE_FRAC = 0.3` and `RUN_V_ROBUSTNESS = False` in the configuration cell.

Everything is seeded (`SEED = 42`), so results are reproducible apart from minor floating-point differences across platforms and library versions.

## Methodology in brief

1. **Out-of-time split.** Train on days 1–126, validate on days 127–153, test on days 154–182. The test month is never used for fitting, early stopping, calibration or threshold selection.
2. **Real-time features only.** No feature uses information from after the transaction. This includes past-only client-behaviour features built from an approximate client identifier (card + billing region + account start day). The 339 anonymised `V` columns are excluded from the main specification and tested in an appendix.
3. **Models.**
   - Logistic regression and LightGBM, with hyperparameters fixed in advance; only the number of boosting rounds is chosen on validation.
   - Imbalance handling: class weights, random under-sampling and SMOTE-NC, compared against no re-balancing.
   - Re-balanced probabilities are corrected back to the true base rate.
4. **Calibration.** Brier score, Brier skill and log loss, plus isotonic recalibration fitted on the validation period.
5. **Cost-sensitive decisions.**
   - A missed fraud costs its transaction amount; each alert costs a fixed review cost.
   - Decision rules compared: threshold 0.5, F1-optimal threshold, cost-optimal threshold (searched exactly over all cut points) and the Bayes minimum-risk rule.
   - Also evaluated: a no-model amount-only baseline, decisions under a fixed review capacity, and a sensitivity analysis on the review cost ($1–$100).
6. **Uncertainty.** Cluster bootstrap by card (1,000 replications) for the key differences.
7. **Explainability and monitoring.** Logistic regression coefficients, permutation importance and SHAP; weekly ranking metrics, savings and alert rates.

## Configuration

All assumptions are set in one cell near the top of the notebook:

| Parameter | Default | Meaning |
|---|---|---|
| `REVIEW_COST` | 10.0 | Cost of investigating one alert, in USD (an assumption) |
| `COST_GRID` | 1 … 100 | Review costs used in the sensitivity analysis |
| `CAPACITIES` | 0.5% … 10% | Review capacities for the capacity-constrained analysis |
| `UNDERSAMPLE_RATIO`, `SMOTE_RATIO` | 0.5 | Fraud/legitimate ratio after re-sampling |
| `N_BOOT` | 1000 | Bootstrap replications |
| `RUN_V_ROBUSTNESS` | True | Re-fit the main models with the anonymised `V` columns |
| `SAMPLE_FRAC` | None | Fraction of the data to use (for quick test runs) |

## Output files

| File in `results/` | Report |
|---|---|
| `split.csv` | Chronological split (Table 1) |
| `ranking.csv` | Ranking and calibration metrics |
| `decisions.csv`, `savings_pivot.csv` | Savings by model and decision rule |
| `info_layers.csv` | Savings by information used |
| `capacity.csv` | Fraud value caught at a fixed review capacity |
| `calibration.csv` | Effect of isotonic recalibration |
| `sensitivity.csv` | Sensitivity to the review cost |
| `bootstrap.csv` | Bootstrap confidence intervals |
| `weekly.csv` | Weekly monitoring |
| `v_robustness.csv` | Robustness check with the `V` columns (Appendix A) |

## Limitations

- The cost model assumes that a review prevents the full loss, that every review costs the same, and that false alerts have no customer-friction cost.
- Fraud labels come from chargebacks and are propagated to later transactions on the same account.
- Labels in practice arrive with a delay, and outcomes are observed only for approved transactions.
- Most features are anonymised, which limits economic interpretation.
- Results cover a single test month.

The report discusses these, together with model-risk, fairness and regulatory considerations.

## References

- Bahnsen, A. C., Stojanovic, A., Aouada, D., & Ottersten, B. (2013). Cost sensitive credit card fraud detection using Bayes minimum risk. *ICMLA*.
- Correa Bahnsen, A., Stojanovic, A., Aouada, D., & Ottersten, B. (2014). Improving credit card fraud detection with calibrated probabilities. *SIAM International Conference on Data Mining*.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI*.
- Deotte, C., & Yakovlev, K. (2019). IEEE-CIS Fraud Detection: 1st place solution. Kaggle write-up.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.

Data © Vesta Corporation, provided through Kaggle under the competition rules.
