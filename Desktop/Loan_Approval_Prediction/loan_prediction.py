
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "actions_taken_1-2-3_year_2024.csv"

print("Loading dataset...")

df = pd.read_csv(file_path, nrows=30000, low_memory=False)

print("Original shape:", df.shape)

# ==========================================
# 2. REMOVE COMPLETELY EMPTY COLUMNS
# ==========================================

df.dropna(axis=1, how="all", inplace=True)

# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

df.drop_duplicates(inplace=True)

# ==========================================
# 4. CREATE TARGET VARIABLE
# ==========================================

# 1 and 2 = Approved outcomes
# 3 = Denied

df = df[df["action_taken"].isin([1, 2, 3])].copy()

df["loan_status"] = df["action_taken"].map({
    1: 1,
    2: 1,
    3: 0
})

# ==========================================
# 5. SELECT RELEVANT FEATURES
# ==========================================

features = [
    "conforming_loan_limit",
    "derived_loan_product_type",
    "derived_dwelling_category",
    "loan_type",
    "loan_purpose",
    "lien_status",
    "reverse_mortgage",
    "open-end_line_of_credit",
    "business_or_commercial_purpose",
    "loan_amount",
    "loan_to_value_ratio",
    "hoepa_status",
    "loan_term",
    "negative_amortization",
    "interest_only_payment",
    "balloon_payment",
    "other_nonamortizing_features",
    "property_value",
    "construction_method",
    "occupancy_type",
    "manufactured_home_secured_property_type",
    "manufactured_home_land_property_interest",
    "total_units",
    "income",
    "debt_to_income_ratio",
    "applicant_credit_score_type",
    "co-applicant_credit_score_type",
    "applicant_age",
    "co-applicant_age",
    "applicant_age_above_62",
    "co-applicant_age_above_62",
    "submission_of_application"
]

# Keep only columns present in the dataset
features = [col for col in features if col in df.columns]

X = df[features].copy()
y = df["loan_status"].copy()

# ==========================================
# 6. CLEAN DATA
# ==========================================

# Convert numeric-looking columns to numeric
numeric_candidates = [
    "loan_amount",
    "loan_to_value_ratio",
    "loan_term",
    "property_value",
    "total_units",
    "income"
]

for col in numeric_candidates:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

# Treat remaining categorical values as strings
categorical_candidates = [
    col for col in X.columns if col not in numeric_candidates
]


for col in categorical_candidates:
    X[col] = X[col].astype(object)
    X[col] = X[col].where(X[col].notna(), np.nan)


# ==========================================
# 7. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 8. IDENTIFY FEATURE TYPES
# ==========================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

# ==========================================
# 9. PREPROCESSING PIPELINES
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit only on training data to prevent data leakage
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Original dataset shape:", df.shape)
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nNumeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

print("\nPreprocessing completed successfully!")

# ==========================================
# 11. MACHINE LEARNING MODEL IMPLEMENTATION
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.utils import resample
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

os.makedirs("graphs", exist_ok=True)

# Convert sparse matrices to dense arrays
X_train_dense = X_train_processed.toarray() if hasattr(
    X_train_processed, "toarray"
) else X_train_processed

X_test_dense = X_test_processed.toarray() if hasattr(
    X_test_processed, "toarray"
) else X_test_processed

# ==========================================
# 12. HANDLE CLASS IMBALANCE
# ==========================================

print("\nBalancing training data...")

train_data = pd.DataFrame(X_train_dense)
train_data["target"] = y_train.to_numpy()

majority = train_data[train_data["target"] == 1]
minority = train_data[train_data["target"] == 0]

minority_oversampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42
)

balanced_train = pd.concat(
    [majority, minority_oversampled]
)

X_train_balanced = balanced_train.drop(
    "target", axis=1
).to_numpy()

y_train_balanced = balanced_train["target"].to_numpy()

print("Balanced training shape:", X_train_balanced.shape)
print(pd.Series(y_train_balanced).value_counts())

# ==========================================
# 13. DEFINE SEVEN ML ALGORITHMS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),

    "Weighted KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Naive Bayes": GaussianNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "ANN": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=150,
        early_stopping=True,
        random_state=42
    )
}

# ==========================================
# 14. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}
confusion_matrices = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_balanced, y_train_balanced)

    predictions = model.predict(X_test_dense)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    try:
        probabilities = model.predict_proba(X_test_dense)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
    except (AttributeError, ValueError):
        auc = np.nan

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = model
    confusion_matrices[name] = confusion_matrix(
        y_test, predictions
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4) if not np.isnan(auc) else "N/A")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

# ==========================================
# 15. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "model_comparison.csv",
    index=False
)

# ==========================================
# 16. VISUALIZE MODEL PERFORMANCE
# ==========================================

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

for metric in metrics:

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=results_df,
        x="Algorithm",
        y=metric
    )

    plt.title(f"Model Comparison - {metric}")
    plt.xticks(rotation=35, ha="right")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        f"graphs/{metric.lower().replace(' ', '_')}.png"
    )

    plt.close()

# ==========================================
# 17. CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for ax, (name, cm) in zip(
    axes.flat, confusion_matrices.items()
):

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Rejected", "Approved"],
        yticklabels=["Rejected", "Approved"]
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

for ax in axes.flat[len(confusion_matrices):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig("graphs/confusion_matrices.png")
plt.close()

# ==========================================
# 18. FINAL MODEL SELECTION
# ==========================================

best_model_name = results_df.iloc[0]["Algorithm"]
best_model = trained_models[best_model_name]

print("\n========== FINAL MODEL ==========")
print("Best Model based on F1 Score:", best_model_name)

print(
    "Best F1 Score:",
    round(results_df.iloc[0]["F1 Score"], 4)
)

print("\nAll models trained and evaluated successfully!")

print("\nSaved files:")
print("- model_comparison.csv")
print("- graphs/ folder")
