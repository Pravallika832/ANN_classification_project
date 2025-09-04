"""import streamlit as st 
import numpy as np 
import tensorflow as tf 
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd 
import pickle 

## Load the trained model
model = tf.keras.models.load_model("regression_model.h5")

with open('Onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

st.title("Customer Churn Prediction")

# User input
geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
estimated_salary = st.number_input("Estimated Salary")
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# Prepare the input data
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

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Combine input data with encoded Geography
input_df = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale
input_df_scaled = scaler.transform(input_df)

# Predict churn
prediction = model.predict(input_df_scaled)
prediction_proba = prediction[0][0]

st.write(f'Predicted Estimated Salary:${predicted_salary:.2f}')
"""


import streamlit as st 
import numpy as np 
import tensorflow as tf 
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd 
import pickle 

# ================================
# Page Configuration
# ================================
st.set_page_config(page_title="Salary Predictor", page_icon="💰", layout="centered")

# ================================
# Load the trained model & encoders
# ================================
model = tf.keras.models.load_model("regression_model.h5")

with open('Onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

# ================================
# Title and description
# ================================
st.title("💼 Estimated Salary Prediction")
st.write("Enter customer details below to predict the **Estimated Salary** using the trained Deep Learning model.")

# ================================
# User Inputs
# ================================
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox("🌍 Geography", onehot_encoder_geo.categories_[0])
    gender = st.selectbox("👤 Gender", label_encoder_gender.classes_)
    age = st.slider("🎂 Age", 18, 92, 30)
    credit_score = st.number_input("💳 Credit Score", min_value=300, max_value=900, value=650)
    tenure = st.slider("📅 Tenure (years)", 0, 10, 5)

with col2:
    balance = st.number_input("🏦 Balance", min_value=0.0, value=50000.0, step=1000.0)
    num_of_products = st.slider("📦 Number of Products", 1, 4, 1)
    has_cr_card = st.selectbox("💳 Has Credit Card", [0, 1])
    is_active_member = st.selectbox("✅ Active Member", [0, 1])

# ================================
# Prepare Input Data
# ================================
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member]
})

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Combine input data with encoded Geography
input_df = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Fix for scaler: ensure same columns
for col in scaler.feature_names_in_:
    if col not in input_df.columns:
        input_df[col] = 0  # add dummy if missing

# Reorder columns to match scaler training
input_df = input_df[scaler.feature_names_in_]

# Scale features
input_df_scaled = scaler.transform(input_df)

# ================================
# Prediction Button
# ================================
if st.button("🔍 Predict Salary"):
    prediction = model.predict(input_df_scaled)
    predicted_salary = prediction.item()

    # Show result in a card
    st.markdown("---")
    st.success(f"💰 **Predicted Estimated Salary: ${predicted_salary:,.2f}**")
    st.markdown("---")
