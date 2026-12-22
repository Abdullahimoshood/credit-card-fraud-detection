💳 Credit Card Fraud Detection System

An end-to-end Machine Learning project that identifies potentially fraudulent credit card transactions using Python, Scikit-learn, and Streamlit.

🚀 Live Demo : https://credit-card-fraud-detection-bkg5lzrmra3hgcaqneixsw.streamlit.app/


📌 Project Overview

Credit card fraud is a major challenge in financial services. Detecting fraudulent transactions is difficult because legitimate transactions greatly outnumber fraudulent ones.

This project develops a machine learning classification system to distinguish between legitimate and potentially fraudulent transactions.

The system uses Logistic Regression with SMOTE to address class imbalance and provides an interactive Streamlit application for transaction analysis.

Project type: Research and Demonstration Project

🎯 Project Objectives

- Explore and understand credit card transaction data.
- Perform data cleaning and preprocessing.
- Address class imbalance using SMOTE.
- Train a machine learning classification model.
- Evaluate the model using appropriate classification metrics.
- Deploy an interactive fraud detection application.

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- SMOTE
- Matplotlib / Seaborn
- Streamlit
- Joblib
- Git and GitHub

📊 Machine Learning Approach

The project follows these stages:

1. Data loading and inspection.
2. Exploratory Data Analysis (EDA).
3. Data preprocessing.
4. Train-test splitting.
5. Handling class imbalance using SMOTE on training data.
6. Logistic Regression model training.
7. Model evaluation.
8. Application development and deployment.

⚖️ Handling Class Imbalance

The original training dataset contained significantly fewer fraudulent transactions than legitimate transactions.

SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training data to improve the representation of the minority fraud class.

Class| Original training data| After SMOTE
Legitimate| 181,961| 181,961
Fraudulent| 315| 90,980

SMOTE was applied only to the training data to avoid test-data leakage.

📈 Model Performance

The final SMOTE Logistic Regression model achieved the following results on the held-out test dataset:

Evaluation Metric| Result
Precision| 76.64%
Recall| 83.67%
F1-score| 80.00%
Average Precision| 71.36%
ROC-AUC| 97.26%

Confusion Matrix

| Predicted Legitimate| Predicted Fraud
Actual Legitimate| 56,839| 25
Actual Fraud| 16| 82

The model detected 82 of the 98 fraudulent transactions in the test set.

🌐 Application Features

The Streamlit application includes:

- Dashboard displaying model performance.
- Manual transaction analysis.
- Batch transaction analysis through CSV uploads.
- Fraud detection results.
- Downloadable prediction results.
- Model information and evaluation metrics.

📂 Project Structure

credit-card-fraud-detection/
│
├── app.py
├── requirements.txt
│
└── models/
    ├── smote_logistic_regression.pkl
    ├── decision_threshold.json
    └── evaluation_report.json

⚙️ Installation and Usage

1. Clone the repository

git clone https://github.com/Abdullahimoshood/credit-card-fraud-detection.git

2. Navigate into the project directory

cd credit-card-fraud-detection

3. Install dependencies

pip install -r requirements.txt

4. Run the Streamlit application

streamlit run app.py

⚠️ Limitations and Disclaimer

This application is developed for educational, research, and demonstration purposes.

- The model uses anonymised transaction features.
- The V1–V28 features are PCA-transformed variables whose original meanings are unavailable.
- Model scores should not be interpreted as calibrated real-world fraud probabilities.
- The system is not integrated with a live banking or payment infrastructure.
- Predictions should not independently determine real financial decisions.

👨‍💻 Author

Aspiring AI/ML Engineer

GitHub: Abdullahimoshood

LinkedIn: Abdullahi Moshood

---

Built with Python and Machine Learning.
