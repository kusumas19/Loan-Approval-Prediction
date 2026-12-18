
import os
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.tree import DecisionTreeClassifier, plot_tree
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

print("\nStarting Decision Tree training...", flush=True)

os.makedirs("graphs/decision_tree", exist_ok=True)

# Train Decision Tree Model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

print("Decision Tree training completed!", flush=True)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Predictions completed!", flush=True)

# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\n========== DECISION TREE RESULTS ==========")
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

with open("graphs/decision_tree/report.txt", "w") as file:
    file.write(report)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/decision_tree/confusion_matrix.png")
plt.show()
plt.close()

# 2. Decision Tree Diagram
plt.figure(figsize=(24, 12))

plot_tree(
    model,
    max_depth=3,
    filled=True,
    rounded=True,
    class_names=["Rejected", "Approved"],
    feature_names=[f"Feature {i}" for i in range(X_train.shape[1])],
    fontsize=7
)

plt.title("Decision Tree Structure (First 4 Levels)")
plt.tight_layout()
plt.savefig("graphs/decision_tree/tree_diagram.png")
plt.show()
plt.close()

# 3. Feature Importance Chart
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
plt.title("Decision Tree - Top 15 Feature Importance")
plt.tight_layout()
plt.savefig("graphs/decision_tree/feature_importance.png")
plt.show()
plt.close()

# Save Feature Importance Values
importance_df.to_csv(
    "graphs/decision_tree/feature_importance.csv",
    index=False
)

# 4. Pie Chart - Prediction Distribution
prediction_counts = pd.Series(y_pred).value_counts().reindex(
    [0, 1], fill_value=0
)

plt.figure(figsize=(7, 7))

plt.pie(
    prediction_counts,
    labels=["Rejected", "Approved"],
    autopct="%1.1f%%",
    startangle=90,
    explode=(0.05, 0),
    shadow=True
)

plt.title("Decision Tree - Prediction Distribution")
plt.tight_layout()
plt.savefig("graphs/decision_tree/prediction_pie_chart.png")
plt.show()
plt.close()

# Save Evaluation Metrics
pd.DataFrame([{
    "Algorithm": "Decision Tree",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1
}]).to_csv(
    "graphs/decision_tree/metrics.csv",
    index=False
)

print("\nAll Decision Tree results saved!")
print("Location: graphs/decision_tree/")
