# ChurnGuard — AI-Based Customer Churn Prediction & Retention System

Project 13 | Talha Shaikh

## Windows setup (Python 3.11 recommended)

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python download_data.py
python -m streamlit run app.py
```

If the download fails, upload an IBM Telco Customer Churn CSV using the sidebar or save it as data/telco_churn.csv. Dataset source: https://github.com/IBM/telco-customer-churn-on-icp4d

## Workflow
1. Load labeled customer data.
2. Inspect historical churn and customer segments.
3. Train three classifiers. Preprocessing is fitted only on training data.
4. Select by validation F1, then ROC AUC; report final metrics on the untouched test split.
5. Score customers, including a separate unlabeled inference CSV.
6. Inspect permutation importance and local SHAP contributions.
7. Export risk scores and rule-based retention campaigns.

Risk bands: low below 30%, medium 30% to below 70%, high 70% or more. These are initial business thresholds, not validated campaign policies. Scores are model estimates, not guaranteed calibrated probabilities. Historical associations and SHAP contributions do not establish causality.

## Tests
```cmd
python -m unittest discover -s tests
```

Models are kept in Streamlit session memory; retrain after restarting or changing training data. No customer records are sent to an external prediction API. Avoid committing private customer CSVs.
