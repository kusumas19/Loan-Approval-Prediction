
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

import preprocessing

print("\nLoading preprocessed data...", flush=True)

X_train, X_test, y_train, y_test = preprocessing.prepare_data()

print("\nStarting Weighted KNN training...", flush=True)

os.makedirs("graphs/weighted_knn", exist_ok=True)

model = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Weighted KNN training completed!", flush=True)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== WEIGHTED KNN RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("Macro F1 Score:", round(macro_f1, 4))

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Rejected", "Approved"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open("graphs/weighted_knn/report.txt", "w") as file:
    file.write(report)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Weighted KNN - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/weighted_knn/confusion_matrix.png")
plt.show()
plt.close()

# 2. Donut Chart
prediction_counts = pd.Series(y_pred).value_counts().reindex(
    [0, 1], fill_value=0
)

plt.figure(figsize=(7, 7))
plt.pie(
    prediction_counts,
    labels=["Rejected", "Approved"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"width": 0.4}
)
plt.title("Weighted KNN - Prediction Distribution")
plt.tight_layout()
plt.savefig("graphs/weighted_knn/donut_chart.png")
plt.show()
plt.close()

# 3. Scatter Plot
rng = np.random.default_rng(42)
jitter = rng.uniform(-0.12, 0.12, size=len(y_test))

plt.figure(figsize=(9, 5))
plt.scatter(
    y_prob,
    np.asarray(y_test) + jitter,
    alpha=0.45,
    s=18
)
plt.axvline(0.5, linestyle="--", label="Threshold = 0.5")
plt.yticks([0, 1], ["Rejected", "Approved"])
plt.xlabel("Predicted Approval Probability")
plt.ylabel("Actual Loan Status")
plt.title("Weighted KNN - Probability Scatter Plot")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/weighted_knn/scatter_plot.png")
plt.show()
plt.close()

# 4. Precision-Recall Curve
precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test,
    y_prob
)

avg_precision = average_precision_score(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(
    recall_curve,
    precision_curve,
    label=f"Average Precision = {avg_precision:.3f}"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Weighted KNN - Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/weighted_knn/precision_recall_curve.png")
plt.show()
plt.close()

# Save Metrics
pd.DataFrame([{
    "Algorithm": "Weighted KNN",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1,
    "Average Precision": avg_precision
}]).to_csv(
    "graphs/weighted_knn/metrics.csv",
    index=False
)

print("\nAll Weighted KNN results saved!")
print("Location: graphs/weighted_knn/")
