# Task 1 — Boston House Price Prediction
Beginner option 2 | Regression

[Official dataset](https://drive.google.com/drive/folders/1F6S2FMjuggMnHPCDyhRwNVrAAMVSihcV?usp=drive_link) • [Notebook](Boston_House_Price_Prediction.ipynb)

**Objective:** Estimate historical Boston housing values from neighborhood and property characteristics.

**Approach:** Clean labels and duplicate rows, exclude identifiers and the race-derived B feature, split data 80:20, explore training data, impute missing values in pipelines, compare six models, tune the best non-baseline model using training folds, and evaluate on test data.

**Evaluation:** MAE, RMSE, R², residual visualization and permutation importance. Run the notebook on the official data to compute actual values.

**Outputs:** Trained pipeline, cross-validation results, held-out metrics, predictions and feature importance under `boston_results/`.

Run on CPU in Colab; upload the official dataset when prompted. This is a historical educational exercise, not a current housing valuation tool.
