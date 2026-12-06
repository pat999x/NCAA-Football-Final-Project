import pandas as pd
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss
)

# Load modeling dataset
data_dir = Path(__file__).resolve().parent / "data"
df = pd.read_csv(data_dir / "final_model_data.csv")

# Select independent variables
features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "log_expenses_diff",
    "log_revenue_diff",
    "neutral_site"
]

target = "home_win"

# Split data chronologically
train = df[df["season"].isin([2021, 2022])]
validation = df[df["season"] == 2023]
test = df[df["season"] == 2024]

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

X_test = test[features]
y_test = test[target]

print("Training games:", len(train))
print("Validation games:", len(validation))
print("Final test games:", len(test))

# Baseline model
baseline = DummyClassifier(strategy="most_frequent")

# Model 1: Logistic Regression
logistic = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Model 2: Decision Tree
tree = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# Model 3: K-Nearest Neighbors
knn = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

# Store models
models = {
    "Baseline": baseline,
    "Logistic Regression": logistic,
    "Decision Tree": tree,
    "KNN": knn
}

# Train and evaluate on validation data
results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "Log_Loss": log_loss(y_val, probabilities)
    })

# Compare model performance
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "Accuracy", ascending=False
)

print("\nMODEL VALIDATION RESULTS")
print(results_df.round(4).to_string(index=False))

# Logistic Regression coefficients
coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": logistic.named_steps["model"].coef_[0]
})

coefficients["Absolute_Coefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "Absolute_Coefficient", ascending=False
)

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coefficients.round(4).to_string(index=False))

# Decision Tree feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": tree.named_steps["model"].feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

print("\nDECISION TREE FEATURE IMPORTANCE")
print(importance.round(4).to_string(index=False))

# Save preliminary results
results_df.to_csv(
    data_dir / "model_validation_results.csv",
    index=False
)

coefficients.to_csv(
    data_dir / "logistic_coefficients.csv",
    index=False
)

importance.to_csv(
    data_dir / "decision_tree_importance.csv",
    index=False
)

print("\nAll models trained successfully.")
print("2024 test data reserved for final evaluation.")