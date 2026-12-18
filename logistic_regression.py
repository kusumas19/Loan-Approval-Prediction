
import os
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

import preprocessing

print("\nLoading preprocessed data...", flush=True)

X_train, X_test, y_train, y_test = preprocessing.prepare_data()

print("\nStarting Logistic Regression training...", flush=True)

# Create graph folder
os.makedirs("graphs/logistic_regression", exist_ok=True)

# Initialize model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

print("Logistic Regression training completed!", flush=True)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Precision (Approved):", round(precision, 4))
print("Recall (Approved):", round(recall, 4))
print("F1 Score (Approved):", round(f1, 4))
print("Macro F1 Score:", round(macro_f1, 4))

# Classification report
report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Rejected", "Approved"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save report
with open(
    "graphs/logistic_regression/report.txt", "w"
) as file:
    file.write(report)

# Graph 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "graphs/logistic_regression/confusion_matrix.png"
)
plt.show()
plt.close()

# Graph 2: Performance Metrics
metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}

plt.figure(figsize=(9, 5))
plt.bar(metrics.keys(), metrics.values())
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Logistic Regression - Performance Metrics")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(
    "graphs/logistic_regression/performance_metrics.png"
)
plt.show()
plt.close()

# Graph 3: ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic Regression - ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(
    "graphs/logistic_regression/roc_curve.png"
)
plt.show()
plt.close()

# Save model metrics
pd.DataFrame([{
    "Algorithm": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1,
    "ROC AUC": roc_auc
}]).to_csv(
    "graphs/logistic_regression/metrics.csv",
    index=False
)

print("\nAll Logistic Regression results saved!")
print("Location: graphs/logistic_regression/")
