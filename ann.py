
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.neural_network import MLPClassifier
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

print("\nStarting ANN training...", flush=True)

os.makedirs("graphs/ann", exist_ok=True)

# Train Artificial Neural Network
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=100,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    verbose=True
)

model.fit(X_train, y_train)

print("\nANN training completed!", flush=True)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== ANN RESULTS ==========")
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
    zero_division=0
)

print("\nClassification Report:")
print(report)

with open("graphs/ann/report.txt", "w") as file:
    file.write(report)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("ANN - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/ann/confusion_matrix.png")
plt.show()
plt.close()

# 2. Training Loss Curve
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(model.loss_curve_) + 1),
    model.loss_curve_,
    marker="o"
)

plt.xlabel("Training Iterations")
plt.ylabel("Loss")
plt.title("ANN - Training Loss Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/ann/training_loss_curve.png")
plt.show()
plt.close()

# 3. Prediction Probability Scatter Plot
rng = np.random.default_rng(42)
jitter = rng.uniform(-0.12, 0.12, size=len(y_test))

plt.figure(figsize=(9, 5))

plt.scatter(
    y_prob,
    np.asarray(y_test) + jitter,
    alpha=0.45,
    s=18
)

plt.axvline(
    0.5,
    linestyle="--",
    label="Decision Threshold (0.5)"
)

plt.yticks([0, 1], ["Rejected", "Approved"])
plt.xlabel("Predicted Approval Probability")
plt.ylabel("Actual Loan Status")
plt.title("ANN - Prediction Probability Scatter Plot")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/ann/probability_scatter_plot.png")
plt.show()
plt.close()

# 4. Donut Chart - Prediction Distribution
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

plt.title("ANN - Prediction Distribution")
plt.tight_layout()
plt.savefig("graphs/ann/donut_chart.png")
plt.show()
plt.close()

# Save Evaluation Metrics
pd.DataFrame([{
    "Algorithm": "ANN",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}]).to_csv(
    "graphs/ann/metrics.csv",
    index=False
)

print("\nAll ANN results saved!")
print("Location: graphs/ann/")
