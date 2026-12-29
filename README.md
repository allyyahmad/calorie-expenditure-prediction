# Calorie Expenditure Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S5E5-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

This project predicts how many calories a person burns during a workout. The inputs are their profile (sex, age, height, weight) and three workout measurements: duration, heart rate and body temperature. It was built for Kaggle's [Playground Series S5E5](https://www.kaggle.com/competitions/playground-series-s5e5): 750,000 training rows, scored with RMSLE.

**Final model:** a LightGBM + XGBoost blend trained on the log target, reaching **0.0597 ± 0.0004 out-of-fold RMSLE** in 5-fold cross-validation. The typical error is **2.1 calories**, and 91% of predictions fall within ±5 calories.

<p align="center">
  <img src="assets/model_comparison.png" alt="Hold-out RMSLE for every model, plus a zoomed view of the gradient-boosting ablations" width="100%">
</p>

## Results

All models are scored on the same 150,000-row hold-out set. The last row is the final cross-validated model.

| Model | Target | Hold-out RMSLE |
|---|---|---|
| Keytel heart-rate formula (published physiology equation) | – | 0.328 |
| Linear regression | log | 0.179 |
| Polynomial regression, degree 3 | log | 0.067 |
| LightGBM | **raw** | 0.0623 |
| LightGBM | log | 0.0600 |
| LightGBM + engineered features | log | 0.0599 |
| XGBoost + engineered features | log | 0.0599 |
| LightGBM + XGBoost blend | log | **0.0594** |
| **Blend, 5-fold CV on all 750k rows** | log | **0.0597 ± 0.0004** (out-of-fold) |

## What made the difference

**1. Matching the loss to the metric.** RMSLE is just RMSE on `log1p(Calories)`. Training on the log target therefore optimises exactly what is scored, and it beat any feature engineering: LightGBM improves from 0.0623 to 0.0600 and needs 37% fewer trees. A model trained on raw calories spends its effort on the long, high-calorie workouts. The metric, however, cares about *relative* error.

**2. Calories ≈ duration × intensity.** Duration (r = 0.96), heart rate (0.91) and body temperature (0.83) dominate. In the final model, the single feature **duration × heart rate carries about 88% of the total gain**. A degree-3 polynomial regression, which can represent this interaction, cuts plain linear regression's error by almost two-thirds.

**3. Blending two equally strong models.** LightGBM and XGBoost score the same on their own, but their errors partly cancel out. The blend wins in all 5 folds.

<p align="center">
  <img src="assets/eda_relationships.png" alt="Calories vs duration, heart rate and body temperature, and correlations with calories" width="100%">
</p>

## Where the model errs

<p align="center">
  <img src="assets/model_diagnostics.png" alt="Feature importance, predicted vs actual, and error by workout duration" width="100%">
</p>

The metric and the absolute error disagree about which workouts are "hard":

- **Short workouts dominate RMSLE.** Error is 0.157 at 1 minute vs 0.036 at 30 minutes, even though the absolute error on short workouts is under 0.5 calories. Missing by 1 calorie on a 5-calorie workout is a 17% relative error.
- **Long workouts have the largest absolute errors** (about 5 calories at 30 minutes) but a small relative error.

Any further gains on the leaderboard would have to come from the very short workouts.

## A physiology baseline that didn't transfer

The [Keytel et al. (2005)](https://doi.org/10.1080/02640410470001730089) equation estimates energy expenditure from heart rate, weight, age and sex. It follows the right *shape* (r = 0.92 with the target) but is badly miscalibrated for this dataset, even after recalibration. That suggests the source data uses a different calorie model. The formula is kept as a feature, but the trees barely use it.

## What changed from the first version

- **Runs anywhere.** Hard-coded `/kaggle/input/...` paths are replaced with a local `data/` folder, and the notebook has been executed end to end, so all outputs are visible.
- **Removed a GPU check that always reported a GPU.** It only constructed an `XGBRegressor(tree_method="gpu_hist")`, which never raises an error.
- **Fixed validation leakage.** The "important features" and "advanced features" models were trained on the full training set, *including* the validation rows, and then scored on those same rows. Their reported improvements were not real.
- **The loss now matches the metric** (log target, as described above).
- **Replaced a 27-combination × 5-fold grid search and a hard-coded random forest with a fair comparison.** Every model is scored on the same hold-out set, with ablations, and the final score comes from 5-fold CV.

## Project structure

```
├── calorie_expenditure_prediction.ipynb   # EDA → features → model comparison & ablations → 5-fold CV blend → diagnostics → submission
├── assets/                                # Figures used in this README
├── data/                                  # Competition CSVs go here (not committed)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/allyyahmad/calorie-expenditure-prediction.git
cd calorie-expenditure-prediction
pip install -r requirements.txt
kaggle competitions download -c playground-series-s5e5 -p data && unzip data/playground-series-s5e5.zip -d data
```

Then run the notebook. The full run takes about 8 minutes on an 8-core CPU, and it writes `submission.csv`.

## License

[MIT](LICENSE). The competition data is subject to Kaggle's competition rules and is not redistributed here.
