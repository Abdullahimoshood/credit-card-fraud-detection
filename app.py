
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL AND THRESHOLD
# --------------------------------------------------

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

model = joblib.load(
    os.path.join(MODEL_DIR, "smote_logistic_regression.pkl")
)

with open(
    os.path.join(MODEL_DIR, "decision_threshold.json"), "r"
) as file:
    threshold = json.load(file)["threshold"]

with open(
    os.path.join(MODEL_DIR, "evaluation_report.json"), "r"
) as file:
    report = json.load(file)

FEATURES = list(model.feature_names_in_)

# --------------------------------------------------
# CUSTOM PAGE DESIGN
# --------------------------------------------------

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An AI-powered application for identifying potentially "
    "fraudulent credit card transactions."
)

st.info(
    "This application uses your trained SMOTE Logistic "
    "Regression model."
)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Manual Detection",
        "Batch Detection",
        "Model Information"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("System Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fraud Precision",
        f"{report['precision'] * 100:.2f}%"
    )

    col2.metric(
        "Fraud Recall",
        f"{report['recall'] * 100:.2f}%"
    )

    col3.metric(
        "Fraud F1-Score",
        f"{report['f1_score'] * 100:.2f}%"
    )

    st.subheader("Model Overview")

    st.write("Model: SMOTE Logistic Regression")

    st.write(f"Decision Threshold: {threshold:.10f}")

    st.write(
        "The model analyses 30 transaction features "
        "to classify transactions."
    )

    st.warning(
        "Predictions are screening results, not confirmation "
        "that a transaction is fraudulent."
    )

# --------------------------------------------------
# MANUAL TRANSACTION DETECTION
# --------------------------------------------------

elif page == "Manual Detection":

    st.header("Manual Transaction Detection")

    st.write(
        "Enter the 30 transaction features below."
    )

    with st.form("manual_transaction_form"):

        values = {}

        col1, col2 = st.columns(2)

        for index, feature in enumerate(FEATURES):

            if index % 2 == 0:
                with col1:
                    values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.8f"
                    )
            else:
                with col2:
                    values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.8f"
                    )

        submitted = st.form_submit_button(
            "Analyse Transaction",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        score = float(
            model.predict_proba(input_data)[0][1]
        )

        prediction = int(score >= threshold)

        st.subheader("Detection Result")

        st.metric(
            "Model Fraud Score",
            f"{score:.6f}"
        )

        if prediction == 1:
            st.error("⚠️ Potential Fraudulent Transaction")
        else:
            st.success("✅ Classified as Legitimate Transaction")

        st.caption(
            "The displayed score is a model score, not a "
            "verified or calibrated probability of fraud."
        )

# --------------------------------------------------
# CSV BATCH DETECTION
# --------------------------------------------------

elif page == "Batch Detection":

    st.header("Batch Transaction Detection")

    st.write(
        "Upload a CSV file containing the exact 30 model features."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            missing_features = [
                feature for feature in FEATURES
                if feature not in data.columns
            ]

            if missing_features:

                st.error(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            elif data.empty:

                st.error("The uploaded CSV contains no transactions.")

            else:

                transactions = data[FEATURES].copy()

                for column in FEATURES:
                    transactions[column] = pd.to_numeric(
                        transactions[column],
                        errors="raise"
                    )

                if not np.isfinite(
                    transactions.to_numpy(dtype=float)
                ).all():
                    st.error(
                        "The CSV contains missing or non-finite "
                        "feature values."
                    )

                else:

                    scores = model.predict_proba(
                        transactions
                    )[:, 1]

                    predictions = (
                        scores >= threshold
                    ).astype(int)

                    results = data.copy()

                    results["Fraud_Score"] = scores

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Potential Fraud",
                        "Legitimate"
                    )

                    st.success(
                        f"Successfully analysed {len(results):,} transactions."
                    )

                    total = len(results)
                    fraud_count = int(predictions.sum())
                    legitimate_count = total - fraud_count

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Transactions", f"{total:,}")
                    col2.metric("Potential Fraud", f"{fraud_count:,}")
                    col3.metric("Legitimate", f"{legitimate_count:,}")

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    csv_output = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_output,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(f"Unable to analyse CSV: {error}")

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

elif page == "Model Information":

    st.header("Model Information")

    st.write("Algorithm: Logistic Regression")

    st.write("Training approach: SMOTE")

    st.write(f"Number of input features: {len(FEATURES)}")

    st.write(f"Decision threshold: {threshold:.10f}")

    st.subheader("Evaluation Results")

    metrics = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "F1-Score",
            "Average Precision",
            "ROC-AUC"
        ],
        "Value": [
            report["precision"],
            report["recall"],
            report["f1_score"],
            report["average_precision"],
            report["roc_auc"]
        ]
    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Confusion Matrix")

    st.dataframe(
        pd.DataFrame(
            report["confusion_matrix"],
            index=["Actual Legitimate", "Actual Fraud"],
            columns=["Predicted Legitimate", "Predicted Fraud"]
        )
    )

    st.caption(
        "These metrics were obtained from the held-out test set."
    )
