# Task 4: Logistic Regression - Binary Classification

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# --------------------------------------------------
# 1️⃣ Load Dataset
# --------------------------------------------------

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset shape:", X.shape)
print("Classes:", np.unique(y))

# --------------------------------------------------
# 2️⃣ Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 3️⃣ Standardize Features
# --------------------------------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 4️⃣ Train Logistic Regression Model
# --------------------------------------------------

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# --------------------------------------------------
# 5️⃣ Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 6️⃣ Evaluation Metrics
# --------------------------------------------------

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_auc)

# --------------------------------------------------
# 7️⃣ ROC Curve
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()

print("ROC Curve saved successfully ✅")

# --------------------------------------------------
# 8️⃣ Threshold Tuning Example
# --------------------------------------------------

custom_threshold = 0.6
y_custom = (y_prob >= custom_threshold).astype(int)

print("\nConfusion Matrix with Threshold 0.6:")
print(confusion_matrix(y_test, y_custom))

print("\nLogistic Regression Completed Successfully 🚀")
