import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
    log_loss,
    confusion_matrix
)

# Locate folders
base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data"
charts_dir = base_dir / "charts"
charts_dir.mkdir(exist_ok=True)

# Load data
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

# Final chronological split
train = df[df["season"].between(2021, 2023)]
test = df[df["season"] == 2024].copy()

X_train = train[features]
y_train = train["home_win"]

X_test = test[features]
y_test = test["home_win"]

print("Final training games:", len(train))
print("Final test games:", len(test))

# Baseline model
baseline = DummyClassifier(strategy="prior")

# Tuned Logistic Regression
logistic = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(C=10, max_iter=1000))
])

# Tuned Decision Tree
tree = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=40,
        random_state=42
    ))
])

# Tuned KNN
knn = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(
        n_neighbors=51,
        weights="uniform"
    ))
])

models = {
    "Baseline": baseline,
    "Logistic Regression": logistic,
    "Decision Tree": tree,
    "KNN": knn
}

# Train and evaluate all models
results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "Log_Loss": log_loss(y_test, probabilities)
    })

# Display final results
results_df = pd.DataFrame(results)

print("\nFINAL 2024 TEST RESULTS")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    data_dir / "final_model_results.csv",
    index=False
)

# Compare financial feature sets on final test data
football_features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "neutral_site"
]

feature_sets = {
    "Football Only": football_features,
    "Football + Expenses": football_features + [
        "log_expenses_diff"
    ],
    "Football + Revenue": football_features + [
        "log_revenue_diff"
    ],
    "Full Model": features
}

financial_results = []

for name, cols in feature_sets.items():

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=10, max_iter=1000
        ))
    ])

    model.fit(train[cols], y_train)

    predictions = model.predict(test[cols])
    probabilities = model.predict_proba(test[cols])[:, 1]

    financial_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "Log_Loss": log_loss(y_test, probabilities)
    })

financial_df = pd.DataFrame(financial_results)

print("\nFINAL FINANCIAL IMPACT RESULTS")
print(financial_df.round(4).to_string(index=False))

financial_df.to_csv(
    data_dir / "final_financial_impact.csv",
    index=False
)

# Logistic Regression coefficients
coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": logistic.named_steps["model"].coef_[0]
})

print("\nFINAL LOGISTIC REGRESSION COEFFICIENTS")
print(coefficients.round(4).to_string(index=False))

coefficients.to_csv(
    data_dir / "final_logistic_coefficients.csv",
    index=False
)

# Save individual game predictions
test["predicted_home_win"] = logistic.predict(X_test)
test["home_win_probability"] = (
    logistic.predict_proba(X_test)[:, 1]
)

test["correct_prediction"] = (
    test["predicted_home_win"] == test["home_win"]
)

test.to_csv(
    data_dir / "predictions_2024.csv",
    index=False
)

# Chart 1: Model accuracy
sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 5))
plt.bar(
    results_df["Model"],
    results_df["Accuracy"] * 100
)
plt.ylabel("Accuracy (%)")
plt.title("2024 College Football Model Accuracy")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(
    charts_dir / "model_accuracy.png", dpi=300
)
plt.close()

# Chart 2: Financial impact
plt.figure(figsize=(9, 5))
plt.bar(
    financial_df["Model"],
    financial_df["ROC_AUC"]
)
plt.ylabel("ROC-AUC")
plt.title("Predictive Value of Financial Information")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(
    charts_dir / "financial_impact.png", dpi=300
)
plt.close()

# Chart 3: Logistic Regression coefficients
coefficients = coefficients.sort_values("Coefficient")

plt.figure(figsize=(9, 5))
plt.barh(
    coefficients["Feature"],
    coefficients["Coefficient"]
)
plt.axvline(0, color="black")
plt.xlabel("Standardized Coefficient")
plt.title("Factors Associated with Winning")
plt.tight_layout()
plt.savefig(
    charts_dir / "logistic_coefficients.png", dpi=300
)
plt.close()

# Chart 4: Confusion matrix
predictions = logistic.predict(X_test)
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Away Win", "Home Win"],
    yticklabels=["Away Win", "Home Win"]
)
plt.xlabel("Predicted Outcome")
plt.ylabel("Actual Outcome")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig(
    charts_dir / "confusion_matrix.png", dpi=300
)
plt.close()

print("\nFINAL EVALUATION COMPLETED")
print("Results saved in:", data_dir)
print("Charts saved in:", charts_dir)