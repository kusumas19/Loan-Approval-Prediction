
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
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

print("\nStarting Random Forest training...", flush=True)

os.makedirs("graphs/random_forest", exist_ok=True)

# Train Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Random Forest training completed!", flush=True)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== RANDOM FOREST RESULTS ==========")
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

with open("graphs/random_forest/report.txt", "w") as file:
    file.write(report)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/random_forest/confusion_matrix.png")
plt.show()
plt.close()

# 2. Feature Importance Chart
importances = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": [
        f"Feature {i}" for i in range(len(importances))
    ],
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"][::-1],
    importance_df["Importance"][::-1]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest - Top 15 Feature Importance")
plt.tight_layout()
plt.savefig("graphs/random_forest/feature_importance.png")
plt.show()
plt.close()

importance_df.to_csv(
    "graphs/random_forest/feature_importance.csv",
    index=False
)

# 3. Waterfall Chart - Cumulative Feature Importance
waterfall_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).head(10).copy()

waterfall_df = waterfall_df.sort_values(
    by="Importance",
    ascending=True
)

values = waterfall_df["Importance"].to_numpy()
features = waterfall_df["Feature"].to_numpy()

cumulative = np.cumsum(values)
previous = np.concatenate(([0], cumulative[:-1]))

plt.figure(figsize=(11, 6))

plt.bar(
    features,
    values,
    bottom=previous
)

plt.xticks(rotation=45, ha="right")
plt.ylabel("Cumulative Importance")
plt.title("Random Forest - Feature Importance Waterfall Chart")
plt.tight_layout()
plt.savefig("graphs/random_forest/waterfall_chart.png")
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

plt.title("Random Forest - Prediction Distribution")
plt.tight_layout()
plt.savefig("graphs/random_forest/donut_chart.png")
plt.show()
plt.close()

# Save Evaluation Metrics
pd.DataFrame([{
    "Algorithm": "Random Forest",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}]).to_csv(
    "graphs/random_forest/metrics.csv",
    index=False
)

print("\nAll Random Forest results saved!")
print("Location: graphs/random_forest/")
