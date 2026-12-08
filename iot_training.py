
# ==========================================================
# IoT SENSOR DATA ANALYTICS USING MACHINE LEARNING
# Dataset: AI4I 2020 Predictive Maintenance
# Algorithm: Random Forest Classifier
# Objective: Predict Machine Failure
# ==========================================================

# STEP 1: Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================================
# STEP 2: Load IoT dataset
# ==========================================================

print("\nLoading IoT dataset...")

data = pd.read_csv("ai4i2020.csv")

print("\nDataset loaded successfully!")

# Display first five records
print("\nFirst five records:")
print(data.head())

# Dataset dimensions
print("\nDataset shape:")
print(data.shape)

# Column information
print("\nDataset information:")
data.info()

# Statistical summary
print("\nStatistical summary:")
print(data.describe())

# ==========================================================
# STEP 3: Data preprocessing
# ==========================================================

print("\nChecking missing values:")

print(data.isnull().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Remove unnecessary identifier columns
data = data.drop(
    columns=["UDI", "Product ID"],
    errors="ignore"
)

# Target variable
target = "Machine failure"

# Separate input and output
X = data.drop(
    columns=[
        target,
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ],
    errors="ignore"
)

y = data[target]

print("\nInput features:")
print(X.columns.tolist())

print("\nTarget variable distribution:")
print(y.value_counts())

# ==========================================================
# STEP 4: Exploratory Data Analysis
# ==========================================================

# Failure distribution

plt.figure(figsize=(6, 4))

sns.countplot(
    x=y,
    hue=y,
    palette="Set2",
    legend=False
)

plt.title("Normal vs Machine Failure")
plt.xlabel("Machine Failure (0=Normal, 1=Failure)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# Sensor temperature distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data["Air temperature [K]"],
    kde=True
)

plt.title("Air Temperature Distribution")
plt.xlabel("Air Temperature (Kelvin)")
plt.tight_layout()
plt.show()

# Correlation heatmap of numerical variables

plt.figure(figsize=(10, 7))

numeric_data = data.select_dtypes(include=np.number)

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("IoT Sensor Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================
# STEP 5: Split dataset into training and testing
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================================
# STEP 6: Preprocessing pipeline
# ==========================================================

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ==========================================================
# STEP 7: Create Random Forest model
# ==========================================================

rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Combine preprocessing and model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", rf_model)
])

# ==========================================================
# STEP 8: Train machine learning model
# ==========================================================

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# ==========================================================
# STEP 9: Predict using test dataset
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# STEP 10: Model evaluation
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Failure"],
        zero_division=0
    )
)

# ==========================================================
# STEP 11: Confusion matrix
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Failure"]
)

disp.plot(cmap="Blues")

plt.title("IoT Machine Failure Prediction")
plt.tight_layout()
plt.show()

# ==========================================================
# STEP 12: Feature importance
# ==========================================================

trained_rf = model.named_steps["classifier"]

feature_names = (
    model.named_steps["preprocessing"]
    .get_feature_names_out()
)

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": trained_rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop important features:")
print(importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important IoT Features")
plt.tight_layout()
plt.show()

# ==========================================================
# STEP 13: Predict a new IoT sensor reading
# ==========================================================

new_sensor = pd.DataFrame({
    "Type": ["M"],
    "Air temperature [K]": [300.0],
    "Process temperature [K]": [310.0],
    "Rotational speed [rpm]": [1400],
    "Torque [Nm]": [50.0],
    "Tool wear [min]": [200]
})

prediction = model.predict(new_sensor)

probability = model.predict_proba(new_sensor)[0][1]

print("\n========== NEW SENSOR PREDICTION ==========")

if prediction[0] == 1:
    print("ALERT: Machine failure predicted!")
else:
    print("Machine condition predicted as NORMAL.")

print(
    "Predicted failure probability:",
    round(probability * 100, 2),
    "%"
)

# ==========================================================
# STEP 14: Save trained model
# ==========================================================

joblib.dump(model, "iot_failure_model.pkl")

print("\nTrained model saved successfully!")

# Save evaluation results
results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

results.to_csv("model_evaluation.csv", index=False)

print("\nEvaluation results saved!")
print("\nIoT Machine Learning project completed!")
