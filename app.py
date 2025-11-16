import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Select only 6 important features
selected_features = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'mean area',
    'mean smoothness',
    'mean compactness'
]

X = df[selected_features]
y = df['target']

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train KNN model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Streamlit UI
st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")
st.title("🎗️ Simple Breast Cancer Prediction (KNN)")
st.write("Enter **6 values** to check if the tumor is Benign or Malignant.")

inputs = []
for feature in selected_features:
    val = st.number_input(feature, min_value=float(df[feature].min()),
                          max_value=float(df[feature].max()),
                          value=float(df[feature].mean()))
    inputs.append(val)

if st.button("Predict"):
    final = np.array(inputs).reshape(1, -1)
    final_scaled = scaler.transform(final)
    pred = knn.predict(final_scaled)[0]

    st.subheader("🔍 Result")
    if pred == 1:
        st.success("✔ Benign (Non-cancerous)")
    else:
        st.error("⚠ Malignant (Cancerous)")

# Accuracy
acc = accuracy_score(y_test, knn.predict(X_test))
st.write(f"📈 Model Accuracy: **{acc*100:.2f}%**")
