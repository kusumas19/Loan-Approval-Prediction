
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import preprocessing

print("\nLoading preprocessed data...", flush=True)

X_train, X_test, y_train, y_test = preprocessing.prepare_data()

print("\nStarting Naive Bayes training...", flush=True)

os.makedirs("graphs/naive_bayes", exist_ok=True)

# Train Naive Bayes Model
model = GaussianNB()

model.fit(X_train, y_train)

print("Naive Bayes training completed!", flush=True)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== NAIVE BAYES RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Precision (Approved):", round(precision, 4))
print("Recall (Approved):", round(recall, 4))
print("F1 Score (Approved):", round(f1, 4))
print("Macro F1 Score:", round(macro_f1, 4))

# Classification Report
report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Rejected", "Approved"],
    output_dict=True,
    zero_division=0
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Rejected", "Approved"],
    zero_division=0
))

with open("graphs/naive_bayes/report.txt", "w") as file:
    file.write(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Rejected", "Approved"],
        zero_division=0
    ))

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Naive Bayes - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/naive_bayes/confusion_matrix.png")
plt.show()
plt.close()

# 2. Probability Distribution Histogram
plt.figure(figsize=(9, 5))

plt.hist(
    y_prob[np.asarray(y_test) == 0],
    bins=25,
    alpha=0.6,
    label="Actual Rejected"
)

plt.hist(
    y_prob[np.asarray(y_test) == 1],
    bins=25,
    alpha=0.6,
    label="Actual Approved"
)

plt.xlabel("Predicted Approval Probability")
plt.ylabel("Number of Records")
plt.title("Naive Bayes - Probability Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/naive_bayes/probability_histogram.png")
plt.show()
plt.close()

# 3. Pie Chart - Prediction Distribution
prediction_counts = pd.Series(y_pred).value_counts().reindex(
    [0, 1], fill_value=0
)

plt.figure(figsize=(7, 7))

plt.pie(
    prediction_counts,
    labels=["Rejected", "Approved"],
    autopct="%1.1f%%",
    startangle=90,
    explode=(0.05, 0)
)

plt.title("Naive Bayes - Prediction Distribution")
plt.tight_layout()
plt.savefig("graphs/naive_bayes/prediction_pie_chart.png")
plt.show()
plt.close()

# 4. Radar Chart - Class-wise Performance
categories = ["Precision", "Recall", "F1 Score"]

rejected_values = [
    report["Rejected"]["precision"],
    report["Rejected"]["recall"],
    report["Rejected"]["f1-score"]
]

approved_values = [
    report["Approved"]["precision"],
    report["Approved"]["recall"],
    report["Approved"]["f1-score"]
]

angles = np.linspace(
    0, 2 * np.pi, len(categories), endpoint=False
).tolist()

angles += angles[:1]

rejected_values += rejected_values[:1]
approved_values += approved_values[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})

ax.plot(
    angles,
    rejected_values,
    marker="o",
    label="Rejected"
)

ax.fill(angles, rejected_values, alpha=0.15)

ax.plot(
    angles,
    approved_values,
    marker="o",
    label="Approved"
)

ax.fill(angles, approved_values, alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(0, 1)

plt.title("Naive Bayes - Class-wise Performance Radar Chart")
plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig("graphs/naive_bayes/radar_chart.png")
plt.show()
plt.close()

# Save Evaluation Metrics
pd.DataFrame([{
    "Algorithm": "Naive Bayes",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}]).to_csv(
    "graphs/naive_bayes/metrics.csv",
    index=False
)

print("\nAll Naive Bayes results saved!")
print("Location: graphs/naive_bayes/")
