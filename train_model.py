
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("my_dataset_all_features_modified.csv")

print("Dataset shape:", df.shape)

# 2. Select target column
target = "churn"

# Remove rows without target values
df = df.dropna(subset=[target])

# 3. Remove target-related and leakage columns
drop_columns = [
    "customer_id",
    "source_row_id",
    "churn",
    "churn_30d",
    "churn_90d",
    "churn_original",
    "churn_30d_original",
    "churn_90d_original",
    "recommended_offer",
    "offer_responded",
    "customer_returned",
    "response_flag",
    "last_offer_outcome",
    "return_rate_after_offers"
]

# 4. Separate features and target
X = df.drop(columns=drop_columns, errors="ignore")
y = df[target].astype(int)

# Customer IDs are used only for grouping
groups = df["customer_id"]

# 5. Identify numerical and categorical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))

# 6. Handle missing values and encode categories
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 7. Create machine learning model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42
    ))
])

# 8. Split data by customer
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 9. Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 10. Make predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 11. Evaluate model
print("\nAccuracy:",
      accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:",
      roc_auc_score(y_test, y_probability))

# 12. Save trained model
joblib.dump(model, "customer_churn_model.pkl")

print("\nModel saved successfully!")