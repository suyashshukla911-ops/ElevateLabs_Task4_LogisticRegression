🧠 Breast Cancer Classification using Logistic Regression
📌 Task 4 – AI & ML Internship (Elevate Labs)
🎯 Objective

To build a binary classification model using Logistic Regression and evaluate it using classification metrics such as Confusion Matrix, Precision, Recall, and ROC-AUC.

🛠 Tools & Technologies Used

Python

Pandas

NumPy

Scikit-learn

Matplotlib

📂 Dataset

Dataset used: Breast Cancer Wisconsin Dataset (built-in from sklearn.datasets)

Total Samples: 569

Features: 30 numerical features

Target Classes:

0 → Malignant

1 → Benign

This is a binary classification problem.

⚙️ Steps Performed
1️⃣ Data Loading

Loaded dataset using:

from sklearn.datasets import load_breast_cancer


Converted into Pandas DataFrame for easier handling.

2️⃣ Train-Test Split

Split dataset into:

80% Training Data

20% Testing Data

Using:

train_test_split()

3️⃣ Feature Standardization

Applied StandardScaler to normalize features before training logistic regression model.

This improves convergence and performance.

4️⃣ Model Training

Implemented Logistic Regression:

from sklearn.linear_model import LogisticRegression


Model trained using:

model.fit(X_train, y_train)

5️⃣ Model Evaluation

Evaluated model using:

✅ Confusion Matrix

✅ Precision

✅ Recall

✅ F1-Score

✅ ROC-AUC Score

6️⃣ ROC Curve Visualization

Generated ROC Curve and saved as:

roc_curve.png


ROC Curve shows the trade-off between True Positive Rate and False Positive Rate.

7️⃣ Threshold Tuning

Demonstrated custom threshold adjustment:

custom_threshold = 0.6


This helps balance precision and recall depending on business needs.

📊 Evaluation Metrics Explained
🔹 Confusion Matrix
	Predicted Negative	Predicted Positive
Actual Negative	TN	FP
Actual Positive	FN	TP
🔹 Precision

Out of predicted positives, how many were actually positive.

𝑃
𝑟
𝑒
𝑐
𝑖
𝑠
𝑖
𝑜
𝑛
=
𝑇
𝑃
𝑇
𝑃
+
𝐹
𝑃
Precision=
TP+FP
TP
	​

🔹 Recall

Out of actual positives, how many were correctly predicted.

𝑅
𝑒
𝑐
𝑎
𝑙
𝑙
=
𝑇
𝑃
𝑇
𝑃
+
𝐹
𝑁
Recall=
TP+FN
TP
	​

🔹 ROC-AUC Score

Measures the model’s ability to distinguish between classes.

AUC close to 1 → Excellent classifier

AUC close to 0.5 → Random guessing

📈 Output Files

roc_curve.png → ROC curve visualization

🧠 Key Learnings

Difference between Linear and Logistic Regression

Understanding sigmoid function

Importance of feature scaling

Precision vs Recall trade-off

Threshold tuning for real-world applications

ROC-AUC interpretation

🔮 Future Improvements

Try cross-validation

Handle class imbalance using SMOTE

Compare with other classifiers (Random Forest, SVM)

Hyperparameter tuning

📌 Conclusion

Logistic Regression is a powerful and interpretable algorithm for binary classification problems.

Proper preprocessing, scaling, and evaluation metrics are essential to build reliable classification models.
