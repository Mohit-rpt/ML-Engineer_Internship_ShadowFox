# Task 2 — Loan Approval Prediction
Intermediate option 3 | Classification

[Official dataset](https://drive.google.com/drive/folders/18nheKtzhesFv_M6DB081dcmvphQXs7st?usp=sharing) • [Notebook](Loan_Approval_Prediction.ipynb)

**Objective:** Model the historical loan approval label using applicant financial and employment characteristics for educational analysis.

**Approach:** Clean datasets, verify the target label, exclude direct sensitive attributes, identifiers and post-decision fields, stratify the train/test split, preprocess numeric and categorical features in cross-validation pipelines, compare six models and tune the strongest candidate.

**Evaluation:** Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix and feature importance. Subgroup diagnostics are optional. Actual metrics are generated after running the official dataset.

**Outputs:** Pipeline and aggregate results under `loan_results/`. Review exported predictions before any public upload.

For numeric labels, verify which value means approved before setting the corresponding notebook variable. Do not use this model to decide real loan applications; historical labels can encode inequality and bias.

## Web dashboard — Loan Model Lab

From the repository root:
```bash
cd Task-2-Loan-Approval
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8001. Run the synthetic demo or upload the official labeled CSV. If targets are numeric, explicitly confirm which value means historically approved. The dashboard displays six classifiers' cross-validation scores, held-out accuracy/precision/recall/F1/ROC-AUC, ROC curve, confusion matrix and an example prediction form. It predicts historical labels only, not real creditworthiness or decisions. Training sessions are held in local memory; use synthetic or authorized anonymized data rather than private applicant information. The notebook remains the primary internship deliverable with more extensive tuning and subgroup diagnostics.

<!-- application-screenshots:start -->
## Application screenshots

Actual application running on invented educational data; not a real credit decision or official dataset result.

### Loan Model Lab

![Loan Model Lab](screenshots/dashboard.png)
<!-- application-screenshots:end -->
