import streamlit as st
import pandas as pd
import joblib

# 1. Load the trained model and scaler from the files you just generated
model = joblib.load('model/logistic_regression_model.pkl')
scaler = joblib.load('model/standard_scaler.pkl')

# 2. Build the web app UI styling
st.set_page_config(page_title="Heart Disease Risk Calculator", page_icon="🫀", layout="centered")
st.title("🫀 Live Health Risk Calculator")
st.write("Enter the patient's medical vitals below to predict the likelihood of heart disease in real-time.")
st.markdown("---")

# 3. Create input fields for the 13 medical features (grouped into columns for a clean look)
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest Pain Type (0-3)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
    chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)

with col2:
    fbs = st.selectbox("Fasting Blood Sugar > 120?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    restecg = st.selectbox("Resting ECG (0-2)", options=[0, 1, 2])
    thalach = st.number_input("Max Heart Rate", min_value=60, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

with col3:
    oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("ST Segment Slope (0-2)", options=[0, 1, 2])
    ca = st.selectbox("Major Vessels (0-4)", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (0-3)", options=[0, 1, 2, 3])

st.markdown("---")

# 4. Create a Prediction Button
if st.button("Calculate Risk", type="primary", use_container_width=True):
    
    # Bundle the inputs into a dataframe that matches the original dataset columns
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                              columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
    
    # Scale the user's data using the exact same math as our training data
    scaled_input = scaler.transform(input_data)
    
    # Ask the model to make a prediction
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)[0][1] # Get the % chance of disease

    # 5. Display the Results
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk of Heart Disease Detected.** (Probability: {probability:.0%})")
        st.write("Please flag this patient for an immediate cardiology consultation.")
    else:
        st.success(f"✅ **Low Risk of Heart Disease.** (Probability: {probability:.0%})")
        st.write("Patient vitals fall within normal parameters.")