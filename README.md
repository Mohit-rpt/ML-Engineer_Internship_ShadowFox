# ShadowFox — Machine Learning Engineer Internship

**Mohit Rajput** | B.Tech CSE (Data Science)

An internship portfolio covering supervised regression, classification, and pretrained language-model inference. Each task includes a reproducible notebook, explanations, evaluation code, and exportable results.

## Projects

| Task | Internship level | Project | Notebook |
| --- | --- | --- | --- |
| 1 | Beginner (option 2) | Boston House Price Prediction | [Notebook](Task-1-Boston-House-Price/Boston_House_Price_Prediction.ipynb) |
| 2 | Intermediate (option 3) | Loan Approval Prediction | [Notebook](Task-2-Loan-Approval/Loan_Approval_Prediction.ipynb) |
| 3 | Advanced | FLAN-T5 Language Model Deployment and Performance Analysis | [Notebook](Task-3-FLAN-T5/FLAN_T5_Language_Model_Performance_Analysis.ipynb) |

### Task 1 — Regression
Compare a mean baseline with Linear Regression, Ridge, Random Forest, Extra Trees and Gradient Boosting. Use a train/test split, five-fold cross-validation, hyperparameter tuning, MAE, RMSE, R² and permutation importance. [Project guide](Task-1-Boston-House-Price/README.md).

### Task 2 — Classification
Compare a prior baseline with Logistic Regression, Decision Tree, Random Forest, Extra Trees and Gradient Boosting. Use leakage-aware preprocessing, stratified cross-validation, ROC-AUC, precision, recall, F1 and confusion matrix. [Project guide](Task-2-Loan-Approval/README.md).

### Task 3 — NLP
Deploy Google FLAN-T5-small and compare greedy, beam and nucleus sampling over 20 original benchmark cases (60 generations). Analyze architecture, quality, latency, throughput and prompt sensitivity. Optional interactive Gradio demo. [Project guide](Task-3-FLAN-T5/README.md).

## Run in Google Colab
1. Open a task notebook from the table above.
2. Download it or open it via Colab's GitHub notebook selector.
3. For Tasks 1 and 2, download the official dataset linked in the project guide and upload it at the notebook prompt.
4. For Task 3, choose CPU or GPU; the first execution downloads the pretrained model.
5. Run all cells, verify results and save the executed notebook.

## Local setup

Use Python 3.10–3.12 in a fresh virtual environment.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

For Task 3, install the additional dependencies separately:
```bash
pip install -r Task-3-FLAN-T5/requirements.txt
```

## Validation and results status

The notebook JSON and Python cell syntax are checked by `python scripts/validate_notebooks.py`. The regression and classification workflows were tested using synthetic fixtures. The NLP analysis, metrics and exports were tested using simulated model responses. The official datasets and real FLAN-T5 execution have not yet been verified in this environment.

No metrics are pre-filled or fabricated. Run the notebooks using the official data and real model, review the outputs, and commit executed copies before final submission. Refer to [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md).

## Reproducibility and responsible use

- Raw official datasets, private financial records, downloaded model weights, and local environments are excluded from version control.
- The Boston dataset is historical; the race-derived B feature is excluded.
- The loan task predicts historical labels for an educational benchmark, not actual eligibility.
- FLAN-T5 can generate inaccurate responses; its benchmark is a small diagnostic, not a comprehensive evaluation.
- Python packages and model are credited to their respective authors. Project workflow inspiration: [Subham Gupta's ShadowFox portfolio](https://github.com/Subhamgupta9/ShadowFox-ML-Engineer-Internship). The internship notebooks use independent implementations.
