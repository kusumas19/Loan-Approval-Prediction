
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

print("\n========== MODEL COMPARISON STARTED ==========\n")

algorithms = [
    "logistic_regression",
    "knn",
    "weighted_knn",
    "decision_tree",
    "naive_bayes",
    "random_forest",
    "ann"
]

results = []

for algorithm in algorithms:
    file_path = f"graphs/{algorithm}/metrics.csv"

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df["Algorithm"] = algorithm.replace("_", " ").title()
        results.append(df)
        print(f"Loaded: {algorithm}")
    else:
        print(f"WARNING: Missing file: {file_path}")

if not results:
    raise FileNotFoundError(
        "No metrics.csv files found. Check your graphs folders."
    )

comparison = pd.concat(results, ignore_index=True)

metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"]

for metric in metrics:
    if metric not in comparison.columns:
        raise ValueError(f"Missing metric column: {metric}")

os.makedirs("graphs/model_comparison", exist_ok=True)

# Display comparison table
comparison = comparison[
    ["Algorithm"] + metrics
]

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n========== MODEL COMPARISON TABLE ==========\n")
print(comparison.to_string(index=False))

comparison.to_csv(
    "graphs/model_comparison/comparison_table.csv",
    index=False
)

# Identify best model using Macro F1
best_model = comparison.iloc[0]

print("\n========== BEST PERFORMING MODEL ==========")
print("Algorithm:", best_model["Algorithm"])
print("Macro F1 Score:", round(best_model["Macro F1"], 4))
print("Accuracy:", round(best_model["Accuracy"], 4))

with open("graphs/model_comparison/best_model.txt", "w") as file:
    file.write("BEST PERFORMING MODEL\n")
    file.write(f"Algorithm: {best_model['Algorithm']}\n")
    file.write(f"Macro F1 Score: {best_model['Macro F1']:.4f}\n")
    file.write(f"Accuracy: {best_model['Accuracy']:.4f}\n")

# 1. Overall Model Performance Comparison
plt.figure(figsize=(13, 6))

x = np.arange(len(comparison))
width = 0.15

for i, metric in enumerate(metrics):
    plt.bar(
        x + (i - 2) * width,
        comparison[metric],
        width,
        label=metric
    )

plt.xticks(x, comparison["Algorithm"], rotation=25, ha="right")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.title("Overall Machine Learning Model Performance")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/model_comparison/performance_comparison.png")
plt.show()
plt.close()

# 2. Accuracy Ranking Chart
accuracy_sorted = comparison.sort_values(
    by="Accuracy",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    accuracy_sorted["Algorithm"],
    accuracy_sorted["Accuracy"]
)

plt.xlabel("Accuracy")
plt.xlim(0, 1.05)
plt.title("Accuracy Ranking of Machine Learning Algorithms")
plt.tight_layout()
plt.savefig("graphs/model_comparison/accuracy_ranking.png")
plt.show()
plt.close()

# 3. Precision, Recall and F1 Comparison
plt.figure(figsize=(11, 6))

x = np.arange(len(comparison))
width = 0.25

plt.bar(
    x - width,
    comparison["Precision"],
    width,
    label="Precision"
)

plt.bar(
    x,
    comparison["Recall"],
    width,
    label="Recall"
)

plt.bar(
    x + width,
    comparison["F1 Score"],
    width,
    label="F1 Score"
)

plt.xticks(x, comparison["Algorithm"], rotation=25, ha="right")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.title("Precision, Recall and F1 Score Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/model_comparison/precision_recall_f1.png")
plt.show()
plt.close()

# 4. Macro F1 Score Comparison
plt.figure(figsize=(10, 6))

plt.bar(
    comparison["Algorithm"],
    comparison["Macro F1"]
)

plt.xticks(rotation=25, ha="right")
plt.ylabel("Macro F1 Score")
plt.ylim(0, 1.05)
plt.title("Macro F1 Score Comparison")
plt.tight_layout()
plt.savefig("graphs/model_comparison/macro_f1_comparison.png")
plt.show()
plt.close()

print("\nAll comparison results saved successfully!")
print("Location: graphs/model_comparison/")
