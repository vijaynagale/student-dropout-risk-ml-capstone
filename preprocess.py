import pandas as pd
import numpy as np

def load_data(file_path):
    """Loads the student dataset from a CSV file."""
    return pd.read_csv(file_path)

def create_binary_target(df, target_column="Target"):
    """
    Converts the multi-class target into a binary dropout indicator.
    1 = Dropout, 0 = Graduate or Enrolled.
    """
    data = df.copy()
    data["y_dropout"] = (data[target_column].str.lower() == "dropout").astype(int)
    return data

def engineer_features(df):
    """
    Adds domain-specific features to help the model capture student performance trends.
    """
    X = df.copy()

    # Helper for safe division to avoid infinity/NaN issues
    def safe_divide(numerator, denominator):
        denominator = np.where(denominator == 0, np.nan, denominator)
        return numerator / denominator

    # Calculate approval and evaluation rates for both semesters
    for sem in ["1st", "2nd"]:
        enrolled_col = f"Curricular units {sem} sem (enrolled)"
        approved_col = f"Curricular units {sem} sem (approved)"
        evals_col = f"Curricular units {sem} sem (evaluations)"
        
        if enrolled_col in X.columns:
            if approved_col in X.columns:
                X[f"{sem}_approval_rate"] = safe_divide(X[approved_col], X[enrolled_col])
            if evals_col in X.columns:
                X[f"{sem}_evaluation_rate"] = safe_divide(X[evals_col], X[enrolled_col])

    # Track grade improvement or decline between semesters
    g1 = "Curricular units 1st sem (grade)"
    g2 = "Curricular units 2nd sem (grade)"
    if g1 in X.columns and g2 in X.columns:
        X["grade_trend"] = X[g2] - X[g1]

    # Financial stress indicators
    if "Tuition fees up to date" in X.columns:
        X["tuition_overdue"] = 1 - X["Tuition fees up to date"].astype(int)
    
    if "Debtor" in X.columns:
        X["is_debtor"] = X["Debtor"].astype(int)

    return X
