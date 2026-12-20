# Freight Rate Prediction

Predicts `posted_rate` for freight loads (Spotter ML Engineer assessment).

## Approach
- **Data:** `data/train_test.csv` has 48,000 labeled loads (Jan-Oct 2025). Predictions are made for `data/validation.csv`, which has 12,000 loads (Nov-Dec 2025).
- **Cleaning:** negative weights (292 in training, 145 in validation) are converted to absolute values. Missing weights are filled with the median per equipment type, computed on training data only. Missing `market_index` values are filled with the training median.
- **Features:** distance, log distance, equipment, weight, missing-weight flag, heavy-load flag, day of week, and pickup/delivery coordinates.
- **Model:** LightGBM trained on log(rate). Predictions are converted back with exp.
- **Features left out:**
  - `market_index` and `quote_signal` are excluded. They did not help in validation (MAPE 6.40% with them vs 4.99% without), and they are not available for the December chart inputs.
  - `month` and `day of year` are excluded. The model cannot learn seasonality for Nov-Dec, which it never sees in training, and removing them improved the cross-validation average.

## Validation
Validation is time-based. Rows are ordered by date, so the model is always tested on loads that come after its training data, which matches how the final predictions are used.
- **Holdout:** the last 61 days of the labeled data (Sep-Oct 2025) are held out, the same length as the real validation period. Training uses 38,477 rows and testing uses 9,523.
- **Cross-validation:** three expanding windows (train up to Apr, Jun and Aug, then test on the following two months).
- **Final model:** retrained on all 48,000 labeled rows before predicting.

## Results
| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Baseline: median rate per mile x distance | 229.1 | 670.7 | 10.49% |
| LightGBM with market features | 148.7 | 645.4 | 6.40% |
| **LightGBM, final model (no market features)** | **112.3** | **632.4** | **4.99%** |

Expanding-window cross-validation of the final model:
| Test period | MAE | MAPE |
|---|---|---|
| May-Jun | 200.3 | 8.12% |
| Jul-Aug | 117.1 | 5.11% |
| Sep-Oct | 112.3 | 4.99% |
| **Average** | **143.3** | **6.08%** |

The RMSE stays high because a small number of loads have extreme rate-per-mile outliers, so MAE and MAPE are the main metrics.

## December chart
Predictions for a fixed 360-mile Lexington to Fort Wayne Dry Van load (32,000 lb) range from about $824 to $852 (mean about $836). The weekly pattern comes from a real day-of-week effect in the data, where Wednesdays and Thursdays are highest and Sundays lowest. The curve is otherwise flat because the training data has no December history.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
```
Put the four CSV files in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv`.

## Run
```bash
python src/validate.py
python src/cv.py
python src/predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs_filled.csv
```
- `validate.py`: holdout comparison of the baseline and LightGBM.
- `cv.py`: expanding-window time-series cross-validation.
- `predict.py`: trains on all labeled data and writes `validation_predictions.csv` and `december_chart_inputs_filled.csv`.
- `score.py`: validates both files and creates `scorer_results/candidate_december.png`.

## Files
- `src/features.py`: cleaning and feature building, shared by all scripts
- `src/validate.py`, `src/cv.py`, `src/predict.py`
- `validation_predictions.csv`: final predictions (`load_id,predicted_rate`)