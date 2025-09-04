import streamlit as st 
import numpy as np 
import tensorflow as tf 
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd 
import pickle 

# ================================
# Page Configuration
# ================================
st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="centered")

# ================================
# Load the trained model and encoders
# ================================
model = tf.keras.models.load_model("model.h5", compile=False)

with open('Onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

# ================================
# Custom CSS (Alignment + Background)
# ================================
st.markdown("""
    <style>
        body {
            background: linear-gradient(135deg, #e0f7fa, #ffffff);
            font-family: 'Segoe UI', sans-serif;
        }
        .main-container {
            background: white;
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0 6px 20px rgba(0,0,0,0.15);
            margin-top: 20px;
        }
        .title {
            text-align: center;
            font-size: 2.5rem;
            color: #0077b6;
            font-weight: bold;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            font-size: 1.1rem;
            color: #555;
            margin-bottom: 25px;
        }
        .stButton button {
            background: #0077b6;
            color: white;
            border-radius: 12px;
            padding: 12px 25px;
            font-size: 1rem;
            transition: 0.3s;
            display: block;
            margin: 0 auto;
        }
        .stButton button:hover {
            background: #005f87;
            transform: scale(1.05);
        }
        .prediction-box {
            padding: 20px;
            border-radius: 15px;
            text-align: center;
            font-size: 1.3rem;
            font-weight: bold;
            margin-top: 20px;
        }
        .success-box {
            background: #e6ffed;
            color: #2e7d32;
            border: 2px solid #81c784;
        }
        .error-box {
            background: #ffe6e6;
            color: #c62828;
            border: 2px solid #ef5350;
        }
        .probability {
            text-align: center;
            font-size: 1.2rem;
            color: #333;
            margin-top: 15px;
        }
        /* 🔹 Force equal width for all inputs */
        .stSelectbox, .stNumberInput, .stSlider {
            width: 100% !important;
        }
    </style>
""", unsafe_allow_html=True)

# ================================
# Main Container
# ================================
st.markdown("<div class='main-container'>", unsafe_allow_html=True)

# Title
st.markdown("<div class='title'>📊 Customer Churn Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Enter customer details below to predict churn probability</div>", unsafe_allow_html=True)

# ================================
# Input Section in Columns
# ================================
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox("🌍 Geography", onehot_encoder_geo.categories_[0])
    gender = st.selectbox("👤 Gender", label_encoder_gender.classes_)
    age = st.slider('🎂 Age', 18, 92)
    balance = st.number_input("💰 Balance", min_value=0.0, step=100.0)
    credit_score = st.number_input("💳 Credit Score", min_value=300, max_value=900, step=1)

with col2:
    estimated_salary = st.number_input("💵 Estimated Salary", min_value=0.0, step=100.0)
    tenure = st.slider("📅 Tenure (years)", 0, 10)
    num_of_products = st.slider("🛒 Number of Products", 1, 4)
    has_cr_card = st.selectbox("💳 Has Credit Card", [0, 1])
    is_active_member = st.selectbox("✅ Is Active Member", [0, 1])

# ================================
# Data Preparation
# ================================
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

input_df = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

input_df_scaled = scaler.transform(input_df)

# ================================
# Prediction
# ================================
if st.button("🔍 Predict Churn"):
    prediction = model.predict(input_df_scaled)
    prediction_proba = prediction[0][0]

    st.markdown(f"<div class='probability'>📈 Churn Probability: <b>{prediction_proba:.2f}</b></div>", unsafe_allow_html=True)

    if prediction_proba > 0.5:
        st.markdown("<div class='prediction-box error-box'>🚨 The Customer is likely to churn</div>", unsafe_allow_html=True)
    else:
        
        st.markdown("<div class='prediction-box success-box'>✅ The Customer is not likely to churn</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)  # Close main container
