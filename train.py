import os
import json
import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from .preprocess import load_data, create_binary_target, engineer_features

# Standard categorical features based on the dataset documentation
CATEGORICAL_COLS = [
    "Marital status", "Application mode", "Course", "Daytime/evening attendance",
    "Previous qualification", "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder", "International"
]

def get_preprocessing_pipeline(X):
    """Sets up the imputation and scaling pipeline for numerical and categorical data."""
    cat_features = [c for c in CATEGORICAL_COLS if c in X.columns]
    num_features = [c for c in X.columns if c not in cat_features]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features),
    ])
    return preprocessor

def run_training(data_path, model_dir, config_path):
    """Main training loop: loads data, trains multiple models, and saves the best ones."""
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config_path), exist_ok=True)

    # Load and prepare data
    df = load_data(data_path)
    df = create_binary_target(df)
    
    y = df["y_dropout"]
    X = df.drop(columns=["Target", "y_dropout"])
    X = engineer_features(X)

    # Split into training and validation sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define models to experiment with
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1,
            class_weight="balanced_subsample", min_samples_leaf=2
        ),
    }

    trained_model_names = []
    for name, clf in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline([
            ("prep", get_preprocessing_pipeline(X)),
            ("model", clf)
        ])
        pipeline.fit(X_train, y_train)
        
        # Save the trained pipeline
        save_path = os.path.join(model_dir, f"{name}.joblib")
        joblib.dump(pipeline, save_path)
        trained_model_names.append(name)

    # Save run configuration for reproducibility
    config = {
        "dataset": data_path,
        "models": trained_model_names,
        "test_size": 0.2,
        "random_seed": 42
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    print(f"Training complete. Models saved to {model_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dropout prediction models.")
    parser.add_argument("--data", required=True, help="Path to the raw CSV data.")
    parser.add_argument("--models", default="models", help="Directory to save models.")
    parser.add_argument("--config", default="configs/training_config.json", help="Path to save run config.")
    
    args = parser.parse_args()
    run_training(args.data, args.models, args.config)
