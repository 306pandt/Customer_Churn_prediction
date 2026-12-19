import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
HERE = Path(__file__).parent
MODEL_PATH = HERE / "customer_churn_model.joblib"
META_PATH = HERE / "model_metadata.json"

st.title("📉 Customer Churn Prediction System")
st.caption("Advanced Machine Learning | Customer retention analytics")
st.info("Decision-support prototype only. A risk score is not a certainty and should not be used to deny service or treat customers unfairly.")

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        return None, {}
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    return model, metadata

model, metadata = load_artifacts()
if model is None:
    st.error("Trained model not found. Run the Google Colab notebook, then place customer_churn_model.joblib and model_metadata.json beside app.py.")
    st.stop()

feature_cols = metadata.get("feature_columns", [])
if not feature_cols:
    st.error("Feature metadata is missing. Re-export model_metadata.json from the notebook.")
    st.stop()

# IBM Telco-style defaults. The feature form is generated from the saved training schema.
defaults = {
    "gender":"Female", "SeniorCitizen":0, "Partner":"Yes", "Dependents":"No",
    "tenure":12, "PhoneService":"Yes", "MultipleLines":"No",
    "InternetService":"Fiber optic", "OnlineSecurity":"No", "OnlineBackup":"No",
    "DeviceProtection":"No", "TechSupport":"No", "StreamingTV":"No",
    "StreamingMovies":"No", "Contract":"Month-to-month", "PaperlessBilling":"Yes",
    "PaymentMethod":"Electronic check", "MonthlyCharges":75.0, "TotalCharges":900.0
}
options = {
    "gender":["Female","Male"], "Partner":["Yes","No"], "Dependents":["Yes","No"],
    "PhoneService":["Yes","No"], "MultipleLines":["Yes","No","No phone service"],
    "InternetService":["DSL","Fiber optic","No"],
    "OnlineSecurity":["Yes","No","No internet service"],
    "OnlineBackup":["Yes","No","No internet service"],
    "DeviceProtection":["Yes","No","No internet service"],
    "TechSupport":["Yes","No","No internet service"],
    "StreamingTV":["Yes","No","No internet service"],
    "StreamingMovies":["Yes","No","No internet service"],
    "Contract":["Month-to-month","One year","Two year"],
    "PaperlessBilling":["Yes","No"],
    "PaymentMethod":["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]
}

st.markdown("### Customer profile")
with st.form("customer_form"):
    values = {}
    left, right = st.columns(2)
    for i, col in enumerate(feature_cols):
        container = left if i % 2 == 0 else right
        with container:
            default = defaults.get(col, "")
            if col in options:
                opts = options[col]
                values[col] = st.selectbox(col, opts, index=opts.index(default) if default in opts else 0)
            elif col == "SeniorCitizen":
                values[col] = st.selectbox(col, [0,1], index=int(default))
            elif col == "tenure":
                values[col] = st.slider(col, 0, 72, int(default))
            elif col in ["MonthlyCharges","TotalCharges"]:
                values[col] = st.number_input(col, min_value=0.0, value=float(default), step=1.0)
            else:
                values[col] = st.text_input(col, value=str(default))
    submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{c: values[c] for c in feature_cols}])
    prediction = int(model.predict(input_df)[0])
    st.markdown("### Prediction")
    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba(input_df)[0,1])
        st.metric("Estimated churn risk score", f"{score:.1%}")
        st.progress(score, text="Model-estimated churn score (not a guaranteed probability)")
        if prediction == 1:
            st.warning("The model classifies this customer as **higher churn risk**.")
        else:
            st.success("The model classifies this customer as **lower churn risk**.")
    else:
        st.write("Predicted class:", "Churn" if prediction == 1 else "No Churn")
    st.caption("Use this result to support respectful retention conversations, not as an automatic decision.")
    st.dataframe(input_df, use_container_width=True)

with st.expander("Model information"):
    st.write("Selected algorithm:", metadata.get("model_name","Not specified"))
    st.write("Input features:", feature_cols)
    st.write("Target mapping: 0 = No Churn, 1 = Churn")
