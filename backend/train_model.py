
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from xgboost import XGBClassifier

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("my_dataset_all_features.csv")

print("Dataset Shape:", df.shape)

target = "churn"

# ==========================================
# 2. SELECT FEATURES
# ==========================================

numeric_features = [
    "recency_days",
    "tenure_days",
    "visits_30d",
    "visits_60d",
    "visits_90d",
    "spend_30d",
    "spend_60d",
    "spend_90d",
    "avg_basket_value",
    "avg_items_per_basket",
    "avg_gap_days",
    "visit_change_ratio",
    "spend_change_ratio",
    "basket_size_change_ratio",
    "gap_trend",
    "recency_ratio",
    "top3_category_share",
    "fresh_food_share",
    "private_label_share",
    "repeat_item_rate",
    "discount_share",
    "coupon_visit_rate",
    "avg_basket_with_discount",
    "avg_basket_without_discount",
    "weekend_share",
    "preferred_weekday",
    "main_store_share",
    "n_stores_visited",
    "seasonality_flag",
    "distance_to_store_km",
    "offers_received_90d",
    "offers_received_total",
    "redemption_rate",
    "days_since_last_offer",
    "avg_margin_after_discount"
]

categorical_features = [
    "top_category",
    "preferred_time_of_day",
    "last_offer_type",
    "age_band",
    "income_band",
    "household_size"
]

features = numeric_features + categorical_features

# Check required columns
missing_columns = [
    col for col in features + [target]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

X = df[features]
y = df[target]

print("\nTarget Distribution:")
print(y.value_counts())

if y.nunique() != 2:
    raise ValueError("Churn target must contain exactly 2 classes.")

if set(y.unique()) != {0, 1}:
    raise ValueError(
        "Churn target must be encoded as 0 = Stay, 1 = Churn."
    )

# ==========================================
# 3. PREPROCESSING
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 5. HANDLE CLASS IMBALANCE
# ==========================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_weight = negative_count / positive_count

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Scale Positive Weight:", round(scale_weight, 2))

# ==========================================
# 6. XGBOOST MODEL
# ==========================================

classifier = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\nTraining XGBoost Model...")

model.fit(X_train, y_train)

print("\nTraining Completed!")

# ==========================================
# 8. PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# ==========================================
# 9. EVALUATION
# ==========================================

print("\n========== XGBOOST MODEL RESULTS ==========")

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

auc = roc_auc_score(y_test, y_prob)

print("\nROC-AUC:", round(auc, 4))

# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(model, "churn_model.pkl")

print("\nModel saved successfully!")
print("File: churn_model.pkl")
print("Algorithm: XGBoost")
