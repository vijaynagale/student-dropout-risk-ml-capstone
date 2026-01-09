import os
import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score
)
from .preprocess import load_data, create_binary_target, engineer_features

def evaluate_models(data_path, model_dir, output_csv):
    """Evaluates all models in the model directory and saves metrics to a CSV."""
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # Load and prepare the test set
    df = load_data(data_path)
    df = create_binary_target(df)
    
    y = df["y_dropout"]
    X = df.drop(columns=["Target", "y_dropout"])
    X = engineer_features(X)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []
    for filename in os.listdir(model_dir):
        if not filename.endswith(".joblib"):
            continue
            
        model_name = filename.replace(".joblib", "")
        print(f"Evaluating {model_name}...")
        
        model = joblib.load(os.path.join(model_dir, filename))
        
        # Get probability scores and binary predictions
        y_probs = model.predict_proba(X_test)[:, 1]
        y_preds = (y_probs >= 0.5).astype(int)

        results.append({
            "Model": model_name,
            "PR_AUC": average_precision_score(y_test, y_probs),
            "ROC_AUC": roc_auc_score(y_test, y_probs),
            "Precision": precision_score(y_test, y_preds, zero_division=0),
            "Recall": recall_score(y_test, y_preds),
            "F1_Score": f1_score(y_test, y_preds)
        })

    # Save results to CSV
    metrics_df = pd.DataFrame(results).sort_values("PR_AUC", ascending=False)
    metrics_df.to_csv(output_csv, index=False)
    print(f"Evaluation complete. Metrics saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models.")
    parser.add_argument("--data", required=True, help="Path to the raw CSV data.")
    parser.add_argument("--models", default="models", help="Directory containing trained models.")
    parser.add_argument("--output", default="reports/model_performance.csv", help="Path to save metrics CSV.")
    
    args = parser.parse_args()
    evaluate_models(args.data, args.models, args.output)
