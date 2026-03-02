# Live Health Risk Calculator (Deployment) 🚀

**Status:** Completed  
**Goal:** Deploy a trained machine learning classification model into a live, interactive web application for real-time clinical use.

## 📌 Overview
Building a model in a Jupyter Notebook is only half the job of a Data Scientist; the other half is putting it into the hands of stakeholders. This project takes the Logistic Regression model built in Project 2 and deploys it as a front-end web application using Streamlit. It allows medical professionals to input patient vitals and receive instantaneous risk assessments.

## 🛠️ Tech Stack
* **Language:** Python 3.13
* **Backend Pipeline:** `scikit-learn` (Logistic Regression, StandardScaler), `joblib` (Model serialization/pickling)
* **Frontend Framework:** `streamlit`
* **Data Manipulation:** `pandas`, `numpy`

## 🧠 Methodology
1. **Model Serialization:** Trained a Logistic Regression model and a StandardScaler on the UCI Heart Disease dataset. Exported the trained states as `.pkl` files using `joblib` to separate the heavy training process from the lightweight web application.
2. **UI/UX Design:** Built a clean, responsive web interface using Streamlit, categorizing 13 distinct medical inputs (e.g., fasting blood sugar, ST depression) into an intuitive user flow.
3. **Live Inference:** Programmed the backend to capture user inputs, convert them into a Pandas DataFrame, scale them using the pre-fitted `.pkl` scaler, and pass them to the `.pkl` model for real-time probability scoring.

## 📈 Business Impact
Bridges the gap between data science and clinical application. By providing a user-friendly interface, non-technical hospital staff can leverage advanced machine learning for rapid patient triage without needing to write a single line of code.

## 🚀 How to Run Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure the pre-trained `.pkl` files are located in the `model/` directory.
4. Run the web server: `python -m streamlit run app.py`
5. Access the app via your local browser at `http://localhost:8501`.