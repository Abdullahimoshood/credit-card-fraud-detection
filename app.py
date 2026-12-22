                    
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
# LOAD MODEL AND CONFIGURATION
# --------------------------------------------------

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models"
)

try:
    model_path = os.path.join(
        MODEL_DIR,
        "smote_logistic_regression.pkl"
    )

    threshold_path = os.path.join(
        MODEL_DIR,
        "decision_threshold.json"
    )

    report_path = os.path.join(
        MODEL_DIR,
        "evaluation_report.json"
    )

    model = joblib.load(model_path)

    with open(threshold_path, "r") as file:
        threshold = float(json.load(file)["threshold"])

    with open(report_path, "r") as file:
        report = json.load(file)

    FEATURES = list(model.feature_names_in_)

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")

    if not FEATURES:
        raise ValueError("Model features could not be loaded.")

except Exception as error:
    st.error(
        f"Unable to load the model or configuration files: {error}"
    )
    st.stop()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An AI-powered research and demonstration application "
    "for identifying potentially fraudulent credit card transactions."
)

st.info(
    "This application uses a trained SMOTE Logistic Regression "
    "model to demonstrate machine learning-based fraud detection."
)

st.warning(
    "DEMO NOTICE: This is a research and demonstration system. "
    "It is not connected to any bank or personal bank account. "
    "It does not monitor real-time financial transactions."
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

    st.divider()

    st.subheader("Model Overview")

    st.write("**Algorithm:** SMOTE Logistic Regression")

    st.write(f"**Input Features:** {len(FEATURES)}")

    st.write(f"**Decision Threshold:** {threshold:.10f}")

    st.write(
        "The model analyses 30 anonymised transaction features "
        "to classify transactions as legitimate or potentially fraudulent."
    )

    st.subheader("How the System Works")

    st.markdown("""
    1. Transaction data is supplied through a CSV file.
    2. The system validates the required input features.
    3. The trained machine learning model analyses the transactions.
    4. A fraud score is generated for each transaction.
    5. The decision threshold determines the predicted class.
    6. Results are displayed and can be downloaded.
    """)

    st.warning(
        "A fraud prediction is a screening result, not proof "
        "that a transaction is fraudulent."
    )



# --------------------------------------------------
# MANUAL TRANSACTION DETECTION
# --------------------------------------------------

elif page == "Manual Detection":

    st.header("Manual Transaction Detection")

    st.write(
        "Select a sample transaction from your demonstration "
        "dataset or enter custom transaction features."
    )

    detection_mode = st.radio(
        "Choose Detection Method",
        [
            "Analyse Sample Transaction",
            "Enter Custom Transaction"
        ],
        horizontal=True
    )

    # ----------------------------------------------
    # SAMPLE TRANSACTION DETECTION
    # ----------------------------------------------

    if detection_mode == "Analyse Sample Transaction":

        st.subheader("Select a Sample Transaction")

        st.info(
            "Upload your anonymised demonstration CSV containing "
            "the 30 features required by the model."
        )

        sample_file = st.file_uploader(
            "Upload Demonstration Dataset",
            type=["csv"],
            key="manual_sample_upload"
        )

        if sample_file is not None:

            try:

                sample_data = pd.read_csv(sample_file)

                missing_features = [
                    feature for feature in FEATURES
                    if feature not in sample_data.columns
                ]

                if missing_features:

                    st.error(
                        "Missing required features: "
                        + ", ".join(missing_features)
                    )

                elif sample_data.empty:

                    st.error(
                        "The uploaded dataset is empty."
                    )

                else:

                    sample_transactions = sample_data[
                        FEATURES
                    ].copy()

                    for column in FEATURES:
                        sample_transactions[column] = pd.to_numeric(
                            sample_transactions[column],
                            errors="raise"
                        )

                    if not np.isfinite(
                        sample_transactions.to_numpy(dtype=float)
                    ).all():

                        st.error(
                            "The dataset contains missing or "
                            "non-finite feature values."
                        )

                    else:

                        st.success(
                            f"Loaded {len(sample_transactions):,} "
                            "sample transactions successfully."
                        )

                        selected_index = st.selectbox(
                            "Select Transaction",
                            options=list(range(len(sample_transactions))),
                            format_func=lambda x: f"Transaction {x + 1}"
                        )

                        selected_transaction = (
                            sample_transactions.iloc[[selected_index]]
                        )

                        st.subheader("Transaction Features")

                        st.dataframe(
                            selected_transaction,
                            use_container_width=True
                        )

                        if st.button(
                            "Analyse Selected Transaction",
                            use_container_width=True
                        ):

                            score = float(
                                model.predict_proba(
                                    selected_transaction
                                )[0][1]
                            )

                            prediction = int(
                                score >= threshold
                            )

                            st.subheader("Detection Result")

                            st.metric(
                                "Model Fraud Score",
                                f"{score:.6f}"
                            )

                            if prediction == 1:

                                st.error(
                                    "⚠️ Potential Fraudulent Transaction"
                                )

                            else:

                                st.success(
                                    "✅ Classified as Legitimate Transaction"
                                )

                            st.caption(
                                "This is a machine learning screening "
                                "result, not confirmation of fraud. "
                                "The score is not a verified or calibrated "
                                "probability."
                            )

            except (ValueError, TypeError) as error:

                st.error(
                    f"Invalid transaction data: {error}"
                )

            except Exception as error:

                st.error(
                    f"Unable to analyse transaction: {error}"
                )

    # ----------------------------------------------
    # CUSTOM TRANSACTION DETECTION
    # ----------------------------------------------

    elif detection_mode == "Enter Custom Transaction":

        st.subheader("Enter Transaction Features")

        st.warning(
            "The model requires 30 anonymised numerical features. "
            "V1 to V28 are PCA-transformed variables, not ordinary "
            "bank transaction details."
        )

        with st.form("custom_transaction_form"):

            values = {}

            col1, col2 = st.columns(2)

            for index, feature in enumerate(FEATURES):

                if index % 2 == 0:

                    with col1:

                        values[feature] = st.number_input(
                            feature,
                            value=0.0,
                            format="%.8f",
                            key=f"custom_{feature}"
                        )

                else:

                    with col2:

                        values[feature] = st.number_input(
                            feature,
                            value=0.0,
                            format="%.8f",
                            key=f"custom_{feature}"
                        )

            submitted = st.form_submit_button(
                "Analyse Custom Transaction",
                use_container_width=True
            )

        if submitted:

            try:

                input_data = pd.DataFrame(
                    [values],
                    columns=FEATURES
                )

                score = float(
                    model.predict_proba(input_data)[0][1]
                )

                prediction = int(
                    score >= threshold
                )

                st.subheader("Detection Result")

                st.metric(
                    "Model Fraud Score",
                    f"{score:.6f}"
                )

                if prediction == 1:

                    st.error(
                        "⚠️ Potential Fraudulent Transaction"
                    )

                else:

                    st.success(
                        "✅ Classified as Legitimate Transaction"
                    )

                st.caption(
                    "This is a demonstration prediction. "
                    "The score is not a verified or calibrated "
                    "probability of fraud."
                )

            except Exception as error:

                st.error(
                    f"Unable to analyse transaction: {error}"
                )



# --------------------------------------------------
# BATCH TRANSACTION DETECTION
# --------------------------------------------------

elif page == "Batch Detection":

    st.header("Batch Transaction Detection")

    st.write(
        "Upload a CSV file containing the exact 30 features "
        "expected by the trained model."
    )

    st.info(
        "Use the anonymised transaction dataset or a properly "
        "prepared demonstration CSV. Ordinary bank statements "
        "are not directly compatible with this model."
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

                st.error(
                    "The uploaded CSV contains no transactions."
                )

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
                        "feature values. Please clean the data."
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
                        f"Successfully analysed "
                        f"{len(results):,} transactions."
                    )

                    total = len(results)

                    fraud_count = int(predictions.sum())

                    legitimate_count = (
                        total - fraud_count
                    )

                    st.subheader("Detection Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Transactions",
                        f"{total:,}"
                    )

                    col2.metric(
                        "Potential Fraud",
                        f"{fraud_count:,}"
                    )

                    col3.metric(
                        "Legitimate",
                        f"{legitimate_count:,}"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_output = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Results",
                        data=csv_output,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

                    st.caption(
                        "Fraud scores are model outputs, not "
                        "verified or calibrated probabilities."
                    )

        except (ValueError, TypeError) as error:

            st.error(
                f"Invalid transaction data: {error}"
            )

        except Exception as error:

            st.error(
                f"Unable to analyse CSV: {error}"
            )


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

elif page == "Model Information":

    st.header("Model Information")

    st.write("**Algorithm:** Logistic Regression")

    st.write("**Training Approach:** SMOTE")

    st.write(
        f"**Number of Input Features:** {len(FEATURES)}"
    )

    st.write(
        f"**Decision Threshold:** {threshold:.10f}"
    )

    st.divider()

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
            index=[
                "Actual Legitimate",
                "Actual Fraud"
            ],
            columns=[
                "Predicted Legitimate",
                "Predicted Fraud"
            ]
        ),
        use_container_width=True
    )

    st.caption(
        "Evaluation metrics were obtained from the held-out test set. "
        "They do not guarantee the same performance on new data."
    )
