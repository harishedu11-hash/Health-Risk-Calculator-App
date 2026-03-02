import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

print("Loading data...")
# Load the dataset
df = pd.read_csv('data/heart.csv')

# Separate features and target
X = df.drop('target', axis=1)
y = df['target']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training model...")
# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train the model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

print("Exporting model and scaler...")
# Save the model and the scaler into the 'model' folder
joblib.dump(model, 'model/logistic_regression_model.pkl')
joblib.dump(scaler, 'model/standard_scaler.pkl')

print("Success! Model and Scaler saved as .pkl files in the 'model' folder.")