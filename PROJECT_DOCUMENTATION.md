# Customer Churn Prediction System
## Final-Year Project Documentation

### 1. Abstract
Customer churn is the event in which a customer stops using a company's product or service. Retaining existing customers is important for subscription businesses. This project develops a supervised machine-learning workflow that analyses customer profile, service, contract and billing attributes to estimate churn risk. The workflow includes data cleaning, exploratory data analysis, preprocessing, model training, comparison, evaluation, feature-importance analysis and a Streamlit interface.

### 2. Problem statement
A telecom provider may have difficulty identifying customers who are likely to discontinue service. Manual review of customer records is time-consuming. The proposed system uses historical labelled data to prioritise customers for appropriate retention engagement.

### 3. Objectives
- Understand churn patterns through exploratory analysis.
- Clean missing, duplicate and inconsistent data.
- Encode categorical variables and scale numeric variables.
- Train and compare multiple classification algorithms.
- Evaluate the models with metrics suitable for class imbalance.
- Export a reusable model pipeline.
- Build a Streamlit interface for interactive predictions.

### 4. Dataset description
The project package contains a 2,400-row synthetic telecom-style demonstration dataset. Its fields represent customer demographics, subscribed services, contract type, billing values and a binary churn label. The data is generated artificially to allow the workflow to run immediately. It is not real customer data and cannot establish actual customer behaviour. For a formal final submission, replace it with a properly cited public dataset (for example, the IBM Telco Customer Churn sample where permitted) and update this section with the exact source, access date, licence, row count and class distribution.

### 5. Methodology
1. Data loading and inspection.
2. Data cleaning: blank-to-null conversion, numeric conversion of TotalCharges, duplicate removal and target normalisation.
3. Identifier removal to avoid learning customer IDs.
4. Exploratory data analysis: target distribution, tenure, contract and numeric correlations.
5. Stratified train/test split.
6. Numeric preprocessing: median imputation and standard scaling.
7. Categorical preprocessing: most-frequent imputation and one-hot encoding.
8. Model training: Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting and HistGradientBoosting.
9. Model comparison using accuracy, precision, recall, F1, ROC-AUC and average precision.
10. Evaluation with classification report, confusion matrix and curves.
11. Permutation importance for feature-level interpretation.
12. Export of the fitted preprocessing-and-model pipeline and deployment through Streamlit.

### 6. Algorithms
- Logistic Regression: linear baseline classifier with class weighting.
- Decision Tree: interpretable rule-based classifier.
- Random Forest: ensemble of decision trees using bootstrap aggregation.
- Extra Trees: randomised tree ensemble.
- Gradient Boosting: sequential ensemble that corrects previous model errors.
- HistGradientBoosting: histogram-based gradient boosting implementation.

### 7. Evaluation metrics
- Accuracy: fraction of all predictions that are correct.
- Precision: fraction of predicted churners who are actual churners.
- Recall: fraction of actual churners correctly identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: ranking quality across classification thresholds.
- Average Precision: summary of the precision-recall curve.
The notebook prints the actual scores after training. Do not fill this section with invented numbers. Report the measured values from the selected dataset and split.

### 8. System architecture
CSV dataset → data cleaning → preprocessing pipeline → model training and comparison → selected model pipeline → saved Joblib artifact → Streamlit form → churn prediction and risk score.

### 9. Streamlit interface
The app accepts the customer attributes used during training and displays the predicted class. When the selected estimator supports `predict_proba`, it also displays a model-estimated churn score. This score is not guaranteed to be calibrated and is not a certainty.

### 10. Limitations
- The bundled demonstration dataset is synthetic.
- Model performance depends on the quality and representativeness of the dataset.
- Random holdout evaluation may not reflect future performance.
- Customer behaviour and business conditions can change over time.
- Correlation does not imply causation.
- A risk score should not be used as an automatic adverse decision.

### 11. Future scope
- Evaluate on a real, cited dataset with a time-based or customer-group split.
- Calibrate predicted probabilities and tune the decision threshold to business costs.
- Add SHAP-based explanations and model monitoring.
- Test fairness across appropriate customer segments.
- Integrate privacy-preserving data handling and secure access controls.
- Connect predictions to a human-reviewed retention workflow.

### 12. Conclusion
The project demonstrates an end-to-end customer churn classification system using standard machine-learning methods. It provides a reproducible notebook and an interactive Streamlit application. The system is a decision-support prototype; real-world deployment requires representative data, independent validation, monitoring, governance and human oversight.
