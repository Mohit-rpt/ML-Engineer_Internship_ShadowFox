# Task 2 — Loan Approval Prediction
Intermediate option 3 | Classification

[Official dataset](https://drive.google.com/drive/folders/18nheKtzhesFv_M6DB081dcmvphQXs7st?usp=sharing) • [Notebook](Loan_Approval_Prediction.ipynb)

**Objective:** Model the historical loan approval label using applicant financial and employment characteristics for educational analysis.

**Approach:** Clean datasets, verify the target label, exclude direct sensitive attributes, identifiers and post-decision fields, stratify the train/test split, preprocess numeric and categorical features in cross-validation pipelines, compare six models and tune the strongest candidate.

**Evaluation:** Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix and feature importance. Subgroup diagnostics are optional. Actual metrics are generated after running the official dataset.

**Outputs:** Pipeline and aggregate results under `loan_results/`. Review exported predictions before any public upload.

For numeric labels, verify which value means approved before setting the corresponding notebook variable. Do not use this model to decide real loan applications; historical labels can encode inequality and bias.
