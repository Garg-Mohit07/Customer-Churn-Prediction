import streamlit as st
import pandas as pd
import joblib


# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("models/churn_pipeline.pkl")


# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📞",
    layout="wide"
)


# -----------------------------
# Title
# -----------------------------

st.title("📞 Customer Churn Prediction System")

st.write(
    "Predict whether a telecom customer is likely to churn using Machine Learning."
)


# -----------------------------
# Sidebar Inputs
# -----------------------------

st.sidebar.header("Customer Information")


gender = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

senior = st.sidebar.selectbox(
    "Senior Citizen",
    ["Yes", "No"]
)

partner = st.sidebar.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.sidebar.selectbox(
    "Dependents",
    ["Yes", "No"]
)

tenure = st.sidebar.number_input(
    "Tenure Months",
    min_value=0,
    max_value=100,
    value=12
)

phone = st.sidebar.selectbox(
    "Phone Service",
    ["Yes", "No"]
)

multiple_lines = st.sidebar.selectbox(
    "Multiple Lines",
    ["Yes", "No phone service", "No"]
)

internet = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.sidebar.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

backup = st.sidebar.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device = st.sidebar.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

support = st.sidebar.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

stream_tv = st.sidebar.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

stream_movies = st.sidebar.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.sidebar.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.sidebar.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

payment = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.sidebar.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.sidebar.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)


# -----------------------------
# Create DataFrame
# -----------------------------

input_data = pd.DataFrame({

    "Gender": [gender],

    "Senior Citizen": [senior],

    "Partner": [partner],

    "Dependents": [dependents],

    "Tenure Months": [tenure],

    "Phone Service": [phone],

    "Multiple Lines": [multiple_lines],

    "Internet Service": [internet],

    "Online Security": [security],

    "Online Backup": [backup],

    "Device Protection": [device],

    "Tech Support": [support],

    "Streaming TV": [stream_tv],

    "Streaming Movies": [stream_movies],

    "Contract": [contract],

    "Paperless Billing": [paperless],

    "Payment Method": [payment],

    "Monthly Charges": [monthly],

    "Total Charges": [total]

})


# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict Churn 🚀"):

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)[0][1]


    probability_percent = probability * 100


    st.subheader("Prediction Result")


    if prediction[0] == 1:

        st.error(
            "⚠️ Customer is likely to churn"
        )

    else:

        st.success(
            "✅ Customer is likely to stay"
        )


    st.metric(
        "Churn Probability",
        f"{probability_percent:.2f}%"
    )


    # Risk Category

    if probability_percent < 30:

        st.success("🟢 Low Risk Customer")

    elif probability_percent < 60:

        st.warning("🟡 Medium Risk Customer")

    else:

        st.error("🔴 High Risk Customer")


    st.subheader("Customer Details")

    st.dataframe(input_data)


    st.divider()


    st.caption(
        """
        Model: Logistic Regression Pipeline
        
        Accuracy: 80.53%
        
        ROC-AUC Score: 0.843
        """
    )