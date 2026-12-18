
print("PREPROCESSING FILE IMPORTED")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.utils import resample
from sklearn.pipeline import Pipeline


def prepare_data():

    print("Loading dataset...", flush=True)

    df = pd.read_csv(
        "actions_taken_1-2-3_year_2024.csv",
        nrows=30000,
        low_memory=False
    )

    print("DEBUG 1: Dataset loaded:", df.shape, flush=True)

    df.dropna(axis=1, how="all", inplace=True)
    df.drop_duplicates(inplace=True)

    print("DEBUG 2: Duplicates removed:", df.shape, flush=True)

    df = df[df["action_taken"].isin([1, 2, 3])].copy()

    df["loan_status"] = df["action_taken"].map({
        1: 1,
        2: 1,
        3: 0
    })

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
        "submission_of_application"
    ]

    features = [col for col in features if col in df.columns]

    X = df[features].copy()
    y = df["loan_status"].copy()

    numeric_features = [
        "loan_amount",
        "loan_to_value_ratio",
        "loan_term",
        "property_value",
        "total_units",
        "income"
    ]

    numeric_features = [
        col for col in numeric_features if col in X.columns
    ]

    categorical_features = [
        col for col in X.columns
        if col not in numeric_features
    ]

    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in categorical_features:
        X[col] = X[col].astype(object)
        X[col] = X[col].where(X[col].notna(), np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("DEBUG 3: Train-test split completed", flush=True)

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("DEBUG 4: Encoding completed", flush=True)

    train_data = pd.DataFrame(X_train_processed)
    train_data["target"] = y_train.to_numpy()

    majority = train_data[train_data["target"] == 1]
    minority = train_data[train_data["target"] == 0]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=42
    )

    balanced_data = pd.concat([
        majority,
        minority_upsampled
    ])

    X_train_balanced = balanced_data.drop(
        "target", axis=1
    ).to_numpy()

    y_train_balanced = balanced_data["target"].to_numpy()

    print("\nPreprocessing completed!", flush=True)
    print("Training shape:", X_train_balanced.shape, flush=True)
    print("Testing shape:", X_test_processed.shape, flush=True)

    print("DEBUG 5: Returning processed data", flush=True)

    return (
        X_train_balanced,
        X_test_processed,
        y_train_balanced,
        y_test.to_numpy()
    )


if __name__ == "__main__":
    prepare_data()
