# Customer Churn Prediction System — Advanced Final-Year Project

## Project overview
An end-to-end supervised machine-learning project that predicts whether a telecom customer may churn. It includes a Google Colab notebook, a runnable synthetic demonstration CSV, model comparison, evaluation, exported model artifacts, and a Streamlit interface.

## Project files
- `Customer_Churn_Prediction_Advanced.ipynb` — complete training notebook.
- `customer_churn_synthetic_demo.csv` — synthetic demo dataset (2,400 rows); not real customer data.
- `app.py` — Streamlit interface.
- `requirements.txt` — Python dependencies.
- `PROJECT_DOCUMENTATION.md` — report-ready project documentation.
- `customer_churn_model.joblib` and `model_metadata.json` — generated after notebook training.

## Dataset guidance
The included CSV is synthetic and was generated for demonstration and reproducibility. It is not a real customer dataset, not a sample of an actual telecom operator, and its evaluation scores must not be presented as real-world results.

For the final academic evaluation, use a public, appropriately licensed dataset such as the IBM Telco Customer Churn sample dataset if you have access to it. Common columns include `customerID`, `tenure`, `Contract`, `MonthlyCharges`, `TotalCharges`, and `Churn`. Keep the dataset citation, version, and licence details in your report. The notebook expects the target column to be named `Churn` with Yes/No labels. It automatically excludes common customer ID fields.

## Run in Google Colab
1. Upload `Customer_Churn_Prediction_Advanced.ipynb` to Google Colab.
2. Upload `customer_churn_synthetic_demo.csv` when the notebook asks for a CSV, or upload your properly sourced real dataset.
3. Run all cells from top to bottom.
4. Review EDA, the model comparison table, confusion matrix, ROC and precision-recall curves, and permutation importance.
5. The final cells download `customer_churn_model.joblib` and `model_metadata.json`.

## Run Streamlit locally
Place `app.py`, `requirements.txt`, `customer_churn_model.joblib`, and `model_metadata.json` in one folder.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Deploy to Streamlit Community Cloud
Push the app, requirements, model, and metadata files to a GitHub repository. Create a new Streamlit Community Cloud app and set `app.py` as the entry point. Ensure the model artifact is committed only if its size and licence permit.

## Responsible use and limitations
Predictions are estimates based on historical training patterns, not certainties. Synthetic-data results do not demonstrate real business performance. A model may encode bias or fail when customer behaviour changes. Evaluate recall, precision, F1, ROC-AUC, and calibration; choose a decision threshold based on the business cost of false positives and false negatives. Do not use churn scores to deny service or discriminate against customers.
