import pandas as pd
from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Load dataset
data_dir = Path(__file__).resolve().parent / "data"
df = pd.read_csv(data_dir / "final_model_data.csv")

# Select predictors
features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "log_expenses_diff",
    "log_revenue_diff",
    "neutral_site"
]

# Split training and validation data
train = df[df["season"].isin([2021, 2022])]
validation = df[df["season"] == 2023]

X_train = train[features]
y_train = train["home_win"]

X_val = validation[features]
y_val = validation["home_win"]

results = []

# Tune Logistic Regression
for c in [0.001, 0.01, 0.1, 1, 10, 100]:

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=c, max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "Model": "Logistic Regression",
        "Parameters": f"C={c}",
        "Accuracy": accuracy_score(y_val, predictions),
        "ROC_AUC": roc_auc_score(y_val, probabilities),
        "Log_Loss": log_loss(y_val, probabilities)
    })

# Tune Decision Tree
for depth in [2, 3, 4, 5, 6, 8, 10]:
    for leaf in [5, 10, 20, 40]:

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        results.append({
            "Model": "Decision Tree",
            "Parameters": f"depth={depth}, leaf={leaf}",
            "Accuracy": accuracy_score(y_val, predictions),
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "Log_Loss": log_loss(y_val, probabilities)
        })

# Tune KNN
for k in [3, 5, 7, 11, 15, 21, 31, 51]:
    for weights in ["uniform", "distance"]:

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=k,
                weights=weights
            ))
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        results.append({
            "Model": "KNN",
            "Parameters": f"k={k}, weights={weights}",
            "Accuracy": accuracy_score(y_val, predictions),
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "Log_Loss": log_loss(y_val, probabilities)
        })

# Combine tuning results
results_df = pd.DataFrame(results)

# Select best settings by ROC-AUC
# Use log loss as a tiebreaker
results_df = results_df.sort_values(
    ["ROC_AUC", "Log_Loss"],
    ascending=[False, True]
)

# Find best settings for each model
best_models = results_df.groupby(
    "Model", sort=False
).head(1)

print("\nBEST MODEL SETTINGS")
print(best_models.round(4).to_string(index=False))

print("\nTOP 10 MODEL CONFIGURATIONS")
print(results_df.head(10).round(4).to_string(index=False))

print("\nTotal configurations tested:", len(results_df))

# Save results
results_df.to_csv(
    data_dir / "hyperparameter_results.csv",
    index=False
)

best_models.to_csv(
    data_dir / "best_model_settings.csv",
    index=False
)

print("\nHyperparameter tuning completed successfully.")
print("2024 test data remains untouched.")