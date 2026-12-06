import pandas as pd
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss
)

# Locate and load data
data_dir = Path(__file__).resolve().parent / "data"
df = pd.read_csv(data_dir / "final_model_data.csv")

# Split training and validation data
train = df[df["season"].isin([2021, 2022])]
validation = df[df["season"] == 2023]

y_train = train["home_win"]
y_val = validation["home_win"]

# Football predictors without financial data
football_features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "neutral_site"
]

# Define four model versions
feature_sets = {
    "Football Only": football_features,

    "Football + Expenses": football_features + [
        "log_expenses_diff"
    ],

    "Football + Revenue": football_features + [
        "log_revenue_diff"
    ],

    "Full Model": football_features + [
        "log_expenses_diff",
        "log_revenue_diff"
    ]
}

# Train each model version
results = []

for name, features in feature_sets.items():

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=10,
            max_iter=1000
        ))
    ])

    model.fit(train[features], y_train)

    predictions = model.predict(validation[features])
    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    results.append({
        "Model": name,
        "Features": len(features),
        "Accuracy": accuracy_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "Log_Loss": log_loss(y_val, probabilities)
    })

# Create comparison table
results_df = pd.DataFrame(results)

# Measure improvement over football-only model
base_accuracy = results_df.loc[0, "Accuracy"]
base_auc = results_df.loc[0, "ROC_AUC"]

results_df["Accuracy_Change_PP"] = (
    results_df["Accuracy"] - base_accuracy
) * 100

results_df["AUC_Change"] = (
    results_df["ROC_AUC"] - base_auc
)

print("\nFINANCIAL IMPACT COMPARISON")
print(results_df.round(4).to_string(index=False))

# Examine relationships between predictors
features = feature_sets["Full Model"]

print("\nFEATURE CORRELATIONS")
print(train[features].corr().round(3).to_string())

# Save comparison results
results_df.to_csv(
    data_dir / "financial_impact_results.csv",
    index=False
)

print("\nFinancial comparison completed successfully.")
print("2024 test data remains untouched.")