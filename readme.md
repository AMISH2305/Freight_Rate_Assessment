# Freight Rate Prediction

Predicts the posted rate (US dollars) for 12,000 truckload shipments in November and December 2025, using 48,000 labelled loads from January to October 2025.

**Model:** linear regression on log price, plus LightGBM trained on what the linear model gets wrong.

**Result:** trained on January to August and tested on September and October, the average error is **$44.47 per load (1.9%)**. A simple rate-per-mile rule gets $175.09, and linear regression alone gets $64.94.

## Quick start

Tested with Python 3.14 on macOS. The whole run takes a few seconds.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

`predict.py` prints the September–October test error and writes both prediction files. `score.py` (provided) validates them and draws `scorer_results/candidate_december.png`.

Expected output:

```
Test error on Sep-Oct (trained on Jan-Aug): $44.47
Wrote validation_predictions.csv
Wrote december_predictions.csv
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
```

If importing LightGBM fails on macOS with a `libomp` error, run `brew install libomp` and try again.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Cleans the data, tests the model on September–October, trains the final model and writes both prediction files |
| `eda.ipynb` | Data exploration, with the evidence for each cleaning decision |
| `score.py` | Provided scorer |
| `train-test.csv` | 48,000 labelled loads, January–October 2025 |
| `validation.csv` | 12,000 loads to predict, November–December 2025 |
| `validation-predictions-template.csv` | Provided template |
| `december-chart-inputs.csv` | 31 fixed December loads (provided, left unchanged) |
| `validation_predictions.csv` | **Submission:** `load_id,predicted_rate` for all 12,000 loads |
| `december_predictions.csv` | The December inputs with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | December chart produced by `score.py` |

The provided data files sit in the repository root and use hyphens, not the `data/` folder and underscores named in the original instructions. December predictions are written to a new file, so the provided input stays unchanged.

## Approach

### Data cleaning
Details and evidence are in `eda.ipynb`.

| Issue | Action |
|---|---|
| 300 blank weights and 374 blank `market_index` values, with no pattern by month, trailer or price | Weight: training median (31,496 lb). `market_index`: median of the same day, since it barely varies within a day |
| 292 negative weights, which match positive loads in size and rate per mile | Treated as sign errors and made positive |
| 677 loads (1.4%) priced below $1.50 or above $4.00 per mile, clearly separated from the normal range | Removed from training |
| `quote_signal` tracks price closely in some months, inversely in others, and not at all in August. November and December look like August | Not used |
| 8 cities appear only in `validation.csv` (12.1% of its loads) | Model uses distance and coordinates rather than city names |

The same input fixes are applied to `validation.csv`. Its 12,000 loads are all predicted, and none are dropped.

### Validation
The task is to predict two future months, so the test copies that: train on **January–August (37,944 loads)** and test on **September–October (9,379 loads)**. A random split would put loads from the same days in both parts and overstate accuracy. After testing, the final model is retrained on all ten months.

### Model
1. **Linear regression** on log price, using log distance, weight, trailer type, `market_index` and days since 1 January 2025. It learns percentage effects and a time trend it can carry into November and December.
2. **LightGBM** on the linear model's leftover error, using distance, weight, trailer type and pickup and delivery coordinates. It mainly learns location effects. It is not given the date, because decision trees cannot carry a trend past the dates they were trained on.

The prediction is the sum of both parts, converted back from log to dollars.
