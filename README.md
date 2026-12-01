# AI-Powered Virtual CFO for SMEs

**An explainable ML decision-support system that helps small businesses answer four questions: What happened? Why? What happens next? What should we do?**

Small and medium businesses run on spreadsheets and disconnected tools, and cannot afford a full-time CFO. This project brings CFO-style analysis (categorization, fraud detection, forecasting, receivables risk, profitability and what-if planning) to them, with a human always making the final call.

**Live demo:** _add your Streamlit Community Cloud link here after deploying_

## What it does

| Module | Technique | Result |
|---|---|---|
| Transaction categorization | TF-IDF (character n-grams) + Logistic Regression | 100% on synthetic data, 97.53% on a third-party real-brand dataset |
| Fraud and anomaly detection | Rules + Isolation Forest (unsupervised); Random Forest (supervised) | On real Kaggle data: unsupervised P 0.278 / R 0.274; supervised P 0.924 / R 0.736 |
| AR payment-risk prediction | Gradient Boosting Classifier | On 2,466 real invoices: P 0.812, R 0.812, AUC-ROC 0.926 |
| Cash-flow and revenue forecasting | SARIMA with 90% confidence intervals | Shortfall alerts from the lower bound |
| Budget vs. actual | Statistical control limits (2 sigma) | Transparent overspend flags |
| Financial health score | Weighted ratio composite (deliberately not ML) | 0-100 score with component breakdown |
| Profitability analysis | Aggregation on real retail sales data | Found a loss-making sub-category and loss-making customers |
| Invoice OCR | Tesseract + regex extraction and validation | Extracts invoice number, date and total |
| What-if simulator | Deterministic simulation engine | Compare hiring, pricing and customer-loss scenarios |
| Explainable AI | Feature weights, SHAP, transparent rules | Explanation method matched to each model type |
| Assistant and reports | Rule-based, grounded in computed figures | Answers only from real computed numbers |
| Access control | Role-permission matrix and audit log | Conceptual demo, not production auth |

The interactive Streamlit dashboard also lets you upload your own transaction CSV and see categorization, fraud flags and budget variance recompute live.

## Design principles

- **Validate on real data.** Wherever a public real dataset existed, results on synthetic and real data are compared and the gap is explained.
- **Explainable by design.** Linear weights, SHAP for tree models, and transparent formulas where auditability matters more than accuracy.
- **Grounded outputs.** The assistant and reports state only numbers that were actually computed. No invented figures.
- **Human in the loop.** Recommendations require accountant or owner review.

## Datasets

Large third-party datasets are not stored in this repo. Download them and place them in `notebooks/real_data/` to run the notebook.

- Credit Card Fraud Detection (Kaggle, mlg-ulb): 284,807 transactions, 492 frauds
- Finance Factoring: IBM Late Payment Histories (Kaggle, hhenry): 2,466 invoices
- Superstore Sales (Kaggle, vivek468): 9,994 orders, originally a Tableau training dataset
- Synthetic Indian Bank Transaction Narrations (Hugging Face, Sumeetgpt): 810 labeled rows, 18 categories

Self-generated synthetic data comes from `data_generation/generate_synthetic_data.py`.

## Run the dashboard locally (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Always launch with `streamlit run`, and make sure `(venv)` is active so the saved models load with the same scikit-learn version they were trained on.

## Project structure

```
streamlit_app.py        Interactive dashboard
dashboard_data/         Exported results (JSON) and trained models (joblib)
notebooks/              Full ML notebook with all modules and outputs
data_generation/        Synthetic data generator
sample_data/            Sample CSVs for the Upload Your Own Data page
docs/                   Software Requirements Specification
```

## Limitations

- Synthetic data cannot fully reproduce real-world messiness, and real-data results are lower for that reason.
- The assistant is keyword-based, not an LLM. An LLM grounded in the same computed figures is the next step.
- OCR accuracy depends on image quality.
- Security and role-based access are a concept demo, not production authentication.

## Roadmap

Customer interviews to pick an MVP focus, real authentication and a database, bank-statement and accounting-tool integrations, and an LLM-based assistant.

## Author

Dhruv Tyagi, B.Tech CSBS, VIT-AP University
