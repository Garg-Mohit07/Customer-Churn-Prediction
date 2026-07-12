# 📞 Customer Churn Prediction System

A Machine Learning based web application that predicts whether a telecom customer is likely to churn.

## 🚀 Project Overview

Customer churn prediction helps telecom companies identify customers who may leave their services and take preventive actions.

This project uses machine learning to analyze customer information and predict churn probability.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## 📂 Project Structure

Customer-Churn-Prediction/

├── data/
│ ├── raw/
│ └── processed/

├── notebooks/
│ ├── 01_data_understanding.ipynb
│ ├── 02_data_cleaning.ipynb
│ ├── 03_eda.ipynb
│ ├── 04_feature_engineering.ipynb
│ └── 05_model_building.ipynb

├── models/
│ └── churn_pipeline.pkl

├── app/
│ └── app.py

├── requirements.txt
└── README.md



## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 80.53% |
| ROC-AUC | 0.843 |

## 🤖 Machine Learning Pipeline

Data Cleaning

↓

Feature Engineering

↓

One Hot Encoding

↓

Feature Scaling

↓

Logistic Regression

↓

Prediction


## ▶️ How to Run

Install dependencies:
pip install -r requirements.txt

Run Streamlit:
streamlit run app/app.py

## 🎯 Features

✅ Customer churn prediction  
✅ Churn probability score  
✅ Customer risk classification  
✅ Interactive Streamlit dashboard  

## 👨‍💻 Author

Mohit Garg
