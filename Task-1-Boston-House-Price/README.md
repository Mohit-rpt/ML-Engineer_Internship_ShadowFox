# Task 1 — Boston House Price Prediction
Beginner option 2 | Regression

[Official dataset](https://drive.google.com/drive/folders/1F6S2FMjuggMnHPCDyhRwNVrAAMVSihcV?usp=drive_link) • [Notebook](Boston_House_Price_Prediction.ipynb)

**Objective:** Estimate historical Boston housing values from neighborhood and property characteristics.

**Approach:** Clean labels and duplicate rows, exclude identifiers and the race-derived B feature, split data 80:20, explore training data, impute missing values in pipelines, compare six models, tune the best non-baseline model using training folds, and evaluate on test data.

**Evaluation:** MAE, RMSE, R², residual visualization and permutation importance. Run the notebook on the official data to compute actual values.

**Outputs:** Trained pipeline, cross-validation results, held-out metrics, predictions and feature importance under `boston_results/`.

Run on CPU in Colab; upload the official dataset when prompted. This is a historical educational exercise, not a current housing valuation tool.

## Web dashboard

Launch the working FastAPI dashboard (no external frontend build required):

```bash
cd Task-1-Boston-House-Price
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8000 in your browser. Click **Run demo** to explore a clearly labeled synthetic dataset, or upload the official dataset for genuine model training. The dashboard compares six candidates, plots held-out results, and provides an interactive form. Model sessions are kept in local process memory, not persisted. The notebook remains the primary internship deliverable and includes more extensive tuning and analysis.

<!-- application-screenshots:start -->
## Application screenshots

Actual application running on the built-in synthetic dataset; not official evaluation results.

### Boston Housing Lab

![Boston Housing Lab](screenshots/dashboard.png)
<!-- application-screenshots:end -->
