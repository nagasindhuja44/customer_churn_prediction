"""ChurnIQ Flask Backend API.

Preserves existing routes (/, /overview, /customers, /customer/<id>/predict, /predict)
and existing trained XGBoost pipeline (churn_model.pkl) while adding:
- Automatic configurable CSV dataset loading, status, summary, reload, and fallback upload
- SQLite persistence via SQLAlchemy (Customers, RetentionOffers, Campaigns, CustomerTimeline, PredictionHistory)
- Complete Customer Explorer, Risk Analysis, Retention Analytics, Offer History, Campaign Management
- Real ML Model Performance metrics (no fabricated values)
"""

import json
import os
import threading
import uuid
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy import desc, func
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from database import (
    Campaign,
    Customer,
    CustomerTimeline,
    PredictionHistory,
    RetentionOffer,
    SessionLocal,
    init_db,
    utcnow,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB CSV upload limit

# ------------------------------------------
# Model Feature Definitions (matching churn_model.pkl)
# ------------------------------------------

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
    "avg_margin_after_discount",
]

categorical_features = [
    "top_category",
    "preferred_time_of_day",
    "last_offer_type",
    "age_band",
    "income_band",
    "household_size",
]

features = numeric_features + categorical_features

defaults = {
    "recency_days": 30,
    "tenure_days": 365,
    "visits_30d": 5,
    "visits_60d": 10,
    "visits_90d": 15,
    "spend_30d": 1500,
    "spend_60d": 3000,
    "spend_90d": 4500,
    "avg_basket_value": 300,
    "avg_items_per_basket": 10,
    "avg_gap_days": 6,
    "visit_change_ratio": 1,
    "spend_change_ratio": 1,
    "basket_size_change_ratio": 1,
    "gap_trend": 1,
    "recency_ratio": 1,
    "top3_category_share": 0.5,
    "fresh_food_share": 0.3,
    "private_label_share": 0.2,
    "repeat_item_rate": 0.2,
    "discount_share": 0.2,
    "coupon_visit_rate": 0.1,
    "avg_basket_with_discount": 300,
    "avg_basket_without_discount": 300,
    "weekend_share": 0.3,
    "preferred_weekday": 1,
    "main_store_share": 1,
    "n_stores_visited": 1,
    "seasonality_flag": 0,
    "distance_to_store_km": 5,
    "offers_received_90d": 2,
    "offers_received_total": 5,
    "redemption_rate": 0.3,
    "days_since_last_offer": 30,
    "avg_margin_after_discount": 2.65,
    "top_category": "DAIRY",
    "preferred_time_of_day": "afternoon",
    "last_offer_type": "Dairy offer",
    "age_band": "Unknown",
    "income_band": "Unknown",
    "household_size": "Unknown",
}

ALLOWED_OFFER_STATUSES = {
    "Draft",
    "Sent",
    "Viewed",
    "Accepted",
    "Rejected",
    "Expired",
    "Cancelled",
}

ALLOWED_CAMPAIGN_STATUSES = {"Draft", "Active", "Paused", "Completed"}

# ------------------------------------------
# Global State (thread-safe cache)
# ------------------------------------------

state_lock = threading.RLock()
model = None
model_info = {
    "loaded": False,
    "path": None,
    "name": "XGBoost Churn Pipeline",
    "algorithm": "XGBClassifier",
    "error": None,
}
dataset_state = {
    "loaded": False,
    "status": "uninitialized",
    "path": None,
    "filename": None,
    "row_count": 0,
    "column_count": 0,
    "unique_customers": 0,
    "duplicate_customer_rows": 0,
    "missing_values_total": 0,
    "columns": [],
    "missing_by_column": {},
    "cutoff_days": [],
    "missing_required_features": [],
    "last_loaded_at": None,
    "error": None,
}
df = pd.DataFrame()
latest_df = pd.DataFrame()
model_metrics_cache = None

# ------------------------------------------
# Helpers
# ------------------------------------------


def clean_val(val):
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 4)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def df_records_clean(frame):
    if frame is None or frame.empty:
        return []
    records = frame.to_dict(orient="records")
    return [{k: clean_val(v) for k, v in row.items()} for row in records]


def classify_risk(probability_pct):
    if probability_pct >= 65:
        return "High"
    elif probability_pct >= 35:
        return "Medium"
    return "Low"


def recommend_action(risk_level):
    if risk_level == "High":
        return "Personalized discount offer"
    elif risk_level == "Medium":
        return "Loyalty points offer"
    return "Regular loyalty rewards"


def resolve_model_path():
    env_path = os.getenv("MODEL_PATH", "").strip()
    if env_path:
        return env_path if os.path.isabs(env_path) else os.path.join(BASE_DIR, env_path)
    return os.path.join(BASE_DIR, "churn_model.pkl")


def resolve_dataset_path():
    env_path = os.getenv("DATASET_PATH", "").strip()
    candidates = []
    if env_path:
        candidates.append(
            env_path if os.path.isabs(env_path) else os.path.join(BASE_DIR, env_path)
        )
    candidates.extend(
        [
            os.path.join(BASE_DIR, "data", "my_dataset_all_features_modified.csv"),
            os.path.join(BASE_DIR, "my_dataset_all_features_modified.csv"),
            os.path.join(BASE_DIR, "data", "my_dataset_all_features.csv"),
            os.path.join(BASE_DIR, "my_dataset_all_features.csv"),
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0] if candidates else os.path.join(BASE_DIR, "my_dataset_all_features.csv")


def load_ml_model():
    global model, model_info, model_metrics_cache
    with state_lock:
        path = resolve_model_path()
        model_info["path"] = path
        if not os.path.isfile(path):
            model = None
            model_info["loaded"] = False
            model_info["error"] = f"Model file not found at {path}"
            model_metrics_cache = None
            return False
        try:
            loaded = joblib.load(path)
            model = loaded
            model_info["loaded"] = True
            model_info["error"] = None
            clf = loaded.named_steps.get("classifier") if hasattr(loaded, "named_steps") else loaded
            algo = type(clf).__name__
            model_info["algorithm"] = algo
            model_info["name"] = (
                "XGBoost Churn Pipeline" if "XGB" in algo else f"{algo} Churn Pipeline"
            )
            model_metrics_cache = None
            return True
        except Exception as exc:
            model = None
            model_info["loaded"] = False
            model_info["error"] = str(exc)
            model_metrics_cache = None
            return False


def compute_latest_customers_frame(source_df):
    if source_df.empty:
        return pd.DataFrame()
    if "cutoff_day" in source_df.columns:
        latest = (
            source_df.sort_values("cutoff_day", ascending=True)
            .drop_duplicates(subset="customer_id", keep="last")
            .copy()
        )
    else:
        latest = source_df.drop_duplicates(subset="customer_id", keep="last").copy()

    if model is not None and all(col in latest.columns for col in features):
        probs = model.predict_proba(latest[features])[:, 1]
        latest["churn_probability"] = np.round(probs * 100.0, 2)
        latest["prediction"] = (probs >= 0.5).astype(int)
        latest["risk_level"] = latest["churn_probability"].apply(classify_risk)
        latest["model_recommended_offer"] = latest["risk_level"].apply(recommend_action)
    else:
        latest["churn_probability"] = np.nan
        latest["prediction"] = np.nan
        latest["risk_level"] = "Unscored"
        latest["model_recommended_offer"] = "Model unavailable"

    spend_col = "spend_90d" if "spend_90d" in latest.columns else ("spend_30d" if "spend_30d" in latest.columns else None)
    if spend_col:
        latest["customer_value"] = pd.to_numeric(latest[spend_col], errors="coerce").fillna(0.0)
    else:
        latest["customer_value"] = 0.0

    prob_numeric = pd.to_numeric(latest["churn_probability"], errors="coerce").fillna(0.0)
    latest["priority_score"] = np.round((prob_numeric * latest["customer_value"]) / 100.0, 2)
    return latest


def _make_id(prefix):
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def _next_offer_id(db):
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    prefix = f"OFF-{date_part}-"
    existing_count = (
        db.query(func.count(RetentionOffer.id))
        .filter(RetentionOffer.offer_id.like(f"{prefix}%"))
        .scalar()
        or 0
    )
    candidate_num = existing_count + 1
    while True:
        offer_id = f"{prefix}{candidate_num:04d}"
        exists = db.query(RetentionOffer.id).filter(RetentionOffer.offer_id == offer_id).first()
        if not exists:
            return offer_id
        candidate_num += 1


def _next_campaign_id(db):
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    prefix = f"CMP-{date_part}-"
    existing_count = (
        db.query(func.count(Campaign.campaign_id))
        .filter(Campaign.campaign_id.like(f"{prefix}%"))
        .scalar()
        or 0
    )
    candidate_num = existing_count + 1
    while True:
        campaign_id = f"{prefix}{candidate_num:04d}"
        exists = db.query(Campaign.campaign_id).filter(Campaign.campaign_id == campaign_id).first()
        if not exists:
            return campaign_id
        candidate_num += 1


def add_timeline_event(db, customer_id, event_type, title, description="", metadata=None):
    ev = CustomerTimeline(
        event_id=_make_id("EVT"),
        customer_id=int(customer_id),
        event_type=event_type,
        title=title,
        description=description,
        metadata_json=json.dumps(metadata) if metadata else None,
        created_at=utcnow(),
    )
    db.add(ev)
    return ev


def sync_customers_to_db(latest_frame):
    """Sync unique customer records from latest CSV snapshot into SQLite without wiping offers/history."""
    if latest_frame.empty:
        return 0
    db = SessionLocal()
    try:
        existing_ids = {cid for (cid,) in db.query(Customer.customer_id).all()}
        now = utcnow()
        new_customers = 0

        records = latest_frame.to_dict(orient="records")
        for row in records:
            cid = int(row["customer_id"])
            rec_offer = row.get("recommended_offer")
            if pd.isna(rec_offer):
                rec_offer = row.get("model_recommended_offer")

            payload = {
                "latest_cutoff_day": int(row["cutoff_day"]) if "cutoff_day" in row and not pd.isna(row["cutoff_day"]) else None,
                "recency_days": clean_val(row.get("recency_days")),
                "tenure_days": clean_val(row.get("tenure_days")),
                "visits_30d": clean_val(row.get("visits_30d")),
                "visits_90d": clean_val(row.get("visits_90d")),
                "spend_30d": clean_val(row.get("spend_30d")),
                "spend_90d": clean_val(row.get("spend_90d")),
                "avg_basket_value": clean_val(row.get("avg_basket_value")),
                "offers_received_90d": clean_val(row.get("offers_received_90d")),
                "offers_received_total": clean_val(row.get("offers_received_total")),
                "offer_responded": int(row["offer_responded"]) if "offer_responded" in row and not pd.isna(row["offer_responded"]) else None,
                "recommended_offer": str(rec_offer) if rec_offer is not None and not pd.isna(rec_offer) else None,
                "customer_returned": int(row["customer_returned"]) if "customer_returned" in row and not pd.isna(row["customer_returned"]) else None,
                "churn": int(row["churn"]) if "churn" in row and not pd.isna(row["churn"]) else None,
                "churn_30d": int(row["churn_30d"]) if "churn_30d" in row and not pd.isna(row["churn_30d"]) else None,
                "churn_90d": int(row["churn_90d"]) if "churn_90d" in row and not pd.isna(row["churn_90d"]) else None,
                "churn_probability": clean_val(row.get("churn_probability")),
                "risk_level": str(row.get("risk_level") or "Unscored"),
                "customer_value": clean_val(row.get("customer_value")),
                "priority_score": clean_val(row.get("priority_score")),
                "top_category": str(row.get("top_category")) if not pd.isna(row.get("top_category")) else None,
                "age_band": str(row.get("age_band")) if not pd.isna(row.get("age_band")) else None,
                "income_band": str(row.get("income_band")) if not pd.isna(row.get("income_band")) else None,
                "household_size": str(row.get("household_size")) if not pd.isna(row.get("household_size")) else None,
                "updated_at": now,
            }

            if cid in existing_ids:
                db.query(Customer).filter(Customer.customer_id == cid).update(payload)
            else:
                db.add(Customer(customer_id=cid, imported_at=now, **payload))
                new_customers += 1

        db.commit()
        return new_customers
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def load_dataset(explicit_path=None):
    global df, latest_df, model_metrics_cache
    with state_lock:
        path = explicit_path or resolve_dataset_path()
        dataset_state["path"] = path
        dataset_state["filename"] = os.path.basename(path) if path else None

        if not path or not os.path.isfile(path):
            df = pd.DataFrame()
            latest_df = pd.DataFrame()
            dataset_state.update(
                {
                    "loaded": False,
                    "status": "missing",
                    "error": (
                        f"Dataset CSV not found at {path}. "
                        "Place my_dataset_all_features_modified.csv or my_dataset_all_features.csv "
                        "in the backend directory (or backend/data/) or upload it from the Dataset page."
                    ),
                    "row_count": 0,
                    "column_count": 0,
                    "unique_customers": 0,
                    "duplicate_customer_rows": 0,
                }
            )
            model_metrics_cache = None
            return False

        try:
            loaded_df = pd.read_csv(path)
        except Exception as exc:
            dataset_state.update(
                {
                    "loaded": False,
                    "status": "invalid",
                    "error": f"Failed to parse CSV file: {exc}",
                }
            )
            return False

        if loaded_df.empty:
            dataset_state.update(
                {
                    "loaded": False,
                    "status": "empty",
                    "error": "Dataset CSV contains no rows.",
                }
            )
            return False

        if "customer_id" not in loaded_df.columns:
            dataset_state.update(
                {
                    "loaded": False,
                    "status": "invalid",
                    "error": "Required column 'customer_id' is missing from CSV.",
                }
            )
            return False

        missing_req = [col for col in features if col not in loaded_df.columns]
        missing_by_col = {
            col: int(cnt)
            for col, cnt in loaded_df.isna().sum().items()
            if int(cnt) > 0
        }
        dup_rows = int(loaded_df.duplicated(subset=["customer_id"]).sum())
        unique_cust = int(loaded_df["customer_id"].nunique())
        cutoffs = (
            sorted([int(c) for c in loaded_df["cutoff_day"].dropna().unique().tolist()])
            if "cutoff_day" in loaded_df.columns
            else []
        )

        df = loaded_df
        latest_df = compute_latest_customers_frame(df)
        model_metrics_cache = None

        dataset_state.update(
            {
                "loaded": True,
                "status": "ready",
                "error": None,
                "row_count": int(len(df)),
                "column_count": int(df.shape[1]),
                "unique_customers": unique_cust,
                "duplicate_customer_rows": dup_rows,
                "missing_values_total": int(sum(missing_by_col.values())),
                "columns": list(df.columns),
                "missing_by_column": missing_by_col,
                "cutoff_days": cutoffs,
                "missing_required_features": missing_req,
                "last_loaded_at": utcnow().isoformat(),
            }
        )

        sync_customers_to_db(latest_df)
        return True


def compute_model_metrics():
    global model_metrics_cache
    if model_metrics_cache is not None:
        return model_metrics_cache

    if model is None:
        return {
            "available": False,
            "error": model_info["error"] or "Trained ML model is not loaded.",
        }
    if df.empty or "churn" not in df.columns or not all(c in df.columns for c in features):
        return {
            "available": False,
            "error": "Dataset with target column 'churn' and required model features is unavailable.",
        }

    eval_df = df.dropna(subset=["churn"]).copy()
    X_all = eval_df[features]
    y_all = pd.to_numeric(eval_df["churn"], errors="coerce").dropna().astype(int)
    X_all = X_all.loc[y_all.index]

    y_prob = model.predict_proba(X_all)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_all, y_pred).tolist()

    # Latest snapshot per customer evaluation
    latest_eval_metrics = None
    if not latest_df.empty and "churn" in latest_df.columns and latest_df["churn_probability"].notna().any():
        yl = pd.to_numeric(latest_df["churn"], errors="coerce").dropna().astype(int)
        pl = (latest_df.loc[yl.index, "churn_probability"] / 100.0).values
        predl = (pl >= 0.5).astype(int)
        latest_eval_metrics = {
            "samples": int(len(yl)),
            "accuracy": round(float(accuracy_score(yl, predl)) * 100, 2),
            "precision": round(float(precision_score(yl, predl, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(yl, predl, zero_division=0)) * 100, 2),
            "f1_score": round(float(f1_score(yl, predl, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(yl, pl)), 4),
            "confusion_matrix": confusion_matrix(yl, predl).tolist(),
        }

    # Feature importance aggregated back to base feature names
    feature_importances = []
    try:
        preprocessor = model.named_steps.get("preprocessor")
        clf = model.named_steps.get("classifier")
        if preprocessor is not None and clf is not None and hasattr(clf, "feature_importances_"):
            raw_names = preprocessor.get_feature_names_out()
            importances = clf.feature_importances_
            grouped = {}
            for raw_name, imp in zip(raw_names, importances):
                name = str(raw_name)
                if "__" in name:
                    name = name.split("__", 1)[1]
                base_match = name
                for cat_col in categorical_features:
                    if name.startswith(f"{cat_col}_"):
                        base_match = cat_col
                        break
                grouped[base_match] = grouped.get(base_match, 0.0) + float(imp)
            feature_importances = [
                {"feature": k, "importance": round(v * 100, 2)}
                for k, v in sorted(grouped.items(), key=lambda x: x[1], reverse=True)[:15]
            ]
    except Exception:
        feature_importances = []

    clf = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
    hyperparams = {
        "n_estimators": clean_val(getattr(clf, "n_estimators", None)),
        "max_depth": clean_val(getattr(clf, "max_depth", None)),
        "learning_rate": clean_val(getattr(clf, "learning_rate", None)),
        "subsample": clean_val(getattr(clf, "subsample", None)),
        "colsample_bytree": clean_val(getattr(clf, "colsample_bytree", None)),
    }

    result = {
        "available": True,
        "model_name": model_info["name"],
        "algorithm": model_info["algorithm"],
        "model_file": os.path.basename(model_info["path"]) if model_info["path"] else None,
        "feature_count": len(features),
        "numeric_feature_count": len(numeric_features),
        "categorical_feature_count": len(categorical_features),
        "hyperparameters": hyperparams,
        "evaluation_scope": (
            "Computed directly from the loaded churn_model.pkl against the current dataset. "
            "Because original train/test split indices were not stored with the .pkl file, "
            "these are in-sample evaluation metrics across all snapshot rows (and latest snapshot per customer below), "
            "not held-out test scores."
        ),
        "dataset": {
            "filename": dataset_state["filename"],
            "total_rows": int(len(y_all)),
            "unique_customers": dataset_state["unique_customers"],
            "positive_churn": int((y_all == 1).sum()),
            "negative_stay": int((y_all == 0).sum()),
            "churn_rate": round(float((y_all == 1).mean()) * 100, 2),
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(y_all, y_pred)) * 100, 2),
            "precision": round(float(precision_score(y_all, y_pred, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_all, y_pred, zero_division=0)) * 100, 2),
            "f1_score": round(float(f1_score(y_all, y_pred, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_all, y_prob)), 4),
            "confusion_matrix": cm,
        },
        "latest_snapshot_metrics": latest_eval_metrics,
        "feature_importances": feature_importances,
        "evaluated_at": utcnow().isoformat(),
    }
    model_metrics_cache = result
    return result


def ensure_customer_in_db(db, customer_id):
    cust = db.query(Customer).filter(Customer.customer_id == int(customer_id)).first()
    if cust is None:
        return None
    return cust


def predict_customer_data(customer_data):
    if model is None:
        raise RuntimeError(model_info["error"] or "ML model is not loaded")

    input_df = pd.DataFrame([customer_data])[features]
    for col in numeric_features:
        input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= 0.5)
    prob_pct = round(probability * 100, 2)
    risk = classify_risk(prob_pct)
    offer = recommend_action(risk)

    return {
        "prediction": prediction,
        "churn_probability": prob_pct,
        "risk_level": risk,
        "recommended_offer": offer,
        "model_name": model_info["name"],
        "predicted_at": utcnow().isoformat(),
        "message": (
            "Customer is likely to churn"
            if prediction == 1
            else "Customer is likely to stay"
        ),
    }


def get_latest_customers():
    if latest_df.empty and not df.empty:
        return compute_latest_customers_frame(df)
    return latest_df.copy()


def _offer_kpis(db):
    all_offers = db.query(RetentionOffer).all()
    total = len(all_offers)
    now = utcnow()
    today_str = now.date().isoformat()
    month_prefix = now.strftime("%Y-%m")

    sent_today = sum(
        1
        for o in all_offers
        if o.sent_at and o.sent_at.date().isoformat() == today_str
    )
    sent_this_month = sum(
        1
        for o in all_offers
        if o.sent_at and o.sent_at.strftime("%Y-%m") == month_prefix
    )
    sent_total = sum(
        1
        for o in all_offers
        if o.offer_status in ("Sent", "Viewed", "Accepted", "Rejected", "Expired")
    )
    accepted = sum(1 for o in all_offers if o.offer_status == "Accepted")
    rejected = sum(1 for o in all_offers if o.offer_status == "Rejected")
    pending = sum(1 for o in all_offers if o.offer_status in ("Draft", "Sent", "Viewed"))
    expired = sum(1 for o in all_offers if o.offer_status == "Expired")
    cancelled = sum(1 for o in all_offers if o.offer_status == "Cancelled")
    returned = sum(1 for o in all_offers if o.customer_returned is True)
    decided = accepted + rejected
    acceptance_rate = round((accepted / decided) * 100, 2) if decided > 0 else 0.0

    counts_by_customer = {}
    for o in all_offers:
        counts_by_customer[o.customer_id] = counts_by_customer.get(o.customer_id, 0) + 1
    multi_offer_customers = sum(1 for c in counts_by_customer.values() if c > 1)

    return {
        "total_offers": total,
        "offers_sent_total": sent_total,
        "offers_sent_today": sent_today,
        "offers_sent_this_month": sent_this_month,
        "accepted_offers": accepted,
        "rejected_offers": rejected,
        "pending_offers": pending,
        "expired_offers": expired,
        "cancelled_offers": cancelled,
        "customers_returned": returned,
        "acceptance_rate": acceptance_rate,
        "unique_customers_offered": len(counts_by_customer),
        "multi_offer_customers": multi_offer_customers,
    }


def _build_churn_reasons(latest, high_risk):
    reasons = []
    if high_risk.empty:
        return reasons

    if "recency_days" in latest.columns:
        hr_rec = float(high_risk["recency_days"].mean())
        med_rec = float(latest["recency_days"].median())
        if hr_rec > med_rec:
            reasons.append(
                {
                    "reason": "Long time since last purchase",
                    "average_value": round(hr_rec, 2),
                    "baseline_median": round(med_rec, 2),
                    "unit": "days",
                }
            )

    if "visits_30d" in latest.columns:
        hr_v = float(high_risk["visits_30d"].mean())
        med_v = float(latest["visits_30d"].median())
        if hr_v < med_v:
            reasons.append(
                {
                    "reason": "Low recent visit frequency",
                    "average_value": round(hr_v, 2),
                    "baseline_median": round(med_v, 2),
                    "unit": "visits",
                }
            )

    if "spend_30d" in latest.columns:
        hr_s = float(high_risk["spend_30d"].mean())
        med_s = float(latest["spend_30d"].median())
        if hr_s < med_s:
            reasons.append(
                {
                    "reason": "Reduced recent spending",
                    "average_value": round(hr_s, 2),
                    "baseline_median": round(med_s, 2),
                    "unit": "currency",
                }
            )

    if "avg_gap_days" in latest.columns:
        hr_g = float(high_risk["avg_gap_days"].mean())
        med_g = float(latest["avg_gap_days"].median())
        if hr_g > med_g:
            reasons.append(
                {
                    "reason": "Increasing gap between shopping trips",
                    "average_value": round(hr_g, 2),
                    "baseline_median": round(med_g, 2),
                    "unit": "days",
                }
            )
    return reasons


# ------------------------------------------
# Initialize DB, Model & Dataset on Startup
# ------------------------------------------

init_db()
load_ml_model()
load_dataset()

# ------------------------------------------
# Health / Home API
# ------------------------------------------


@app.route("/")
def home():
    return jsonify(
        {
            "message": "ChurnIQ Customer Churn Prediction API is running!",
            "model_loaded": model_info["loaded"],
            "model_name": model_info["name"],
            "dataset_loaded": dataset_state["loaded"],
            "dataset_rows": dataset_state["row_count"],
            "unique_customers": dataset_state["unique_customers"],
            "endpoints": [
                "/",
                "/overview",
                "/customers",
                "/customers/<customer_id>",
                "/customers/<customer_id>/offers",
                "/customers/<customer_id>/timeline",
                "/customer/<customer_id>/predict",
                "/predict",
                "/predictions",
                "/dataset/status",
                "/dataset/summary",
                "/dataset/reload",
                "/dataset/upload",
                "/offers",
                "/offers/historical",
                "/offers/<offer_id>",
                "/campaigns",
                "/campaigns/<campaign_id>",
                "/analytics/churn",
                "/analytics/retention",
                "/model/performance",
            ],
        }
    )


# ------------------------------------------
# Dataset Management Endpoints
# ------------------------------------------


@app.route("/dataset/status", methods=["GET"])
def get_dataset_status():
    return jsonify(
        {
            **dataset_state,
            "model": model_info,
        }
    )


@app.route("/dataset/summary", methods=["GET"])
def get_dataset_summary():
    if not dataset_state["loaded"] or df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    latest = get_latest_customers()
    summary = {
        "filename": dataset_state["filename"],
        "row_count": dataset_state["row_count"],
        "column_count": dataset_state["column_count"],
        "unique_customers": dataset_state["unique_customers"],
        "duplicate_customer_rows": dataset_state["duplicate_customer_rows"],
        "cutoff_days": dataset_state["cutoff_days"],
        "missing_values_total": dataset_state["missing_values_total"],
        "missing_by_column": dataset_state["missing_by_column"],
        "last_loaded_at": dataset_state["last_loaded_at"],
        "columns": dataset_state["columns"],
        "target_distribution": {},
        "numeric_summary": {},
    }

    for col in ("churn", "churn_30d", "churn_90d"):
        if col in df.columns:
            vc = df[col].value_counts(dropna=False).to_dict()
            summary["target_distribution"][col] = {
                str(k): int(v) for k, v in vc.items()
            }

    for col in ("recency_days", "spend_30d", "spend_90d", "visits_30d", "visits_90d", "avg_basket_value"):
        if col in latest.columns:
            s = pd.to_numeric(latest[col], errors="coerce").dropna()
            if not s.empty:
                summary["numeric_summary"][col] = {
                    "min": round(float(s.min()), 2),
                    "median": round(float(s.median()), 2),
                    "mean": round(float(s.mean()), 2),
                    "max": round(float(s.max()), 2),
                }

    return jsonify(summary)


@app.route("/dataset/reload", methods=["POST"])
def reload_dataset():
    ok = load_dataset()
    status_code = 200 if ok else 503
    return (
        jsonify(
            {
                "success": ok,
                "message": "Dataset reloaded successfully" if ok else dataset_state["error"],
                "dataset": dataset_state,
            }
        ),
        status_code,
    )


@app.route("/dataset/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded (expected form field 'file')"}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only .csv files are supported"}), 400

    safe_name = secure_filename(file.filename)
    dest = os.path.join(UPLOAD_DIR, safe_name)
    file.save(dest)

    ok = load_dataset(explicit_path=dest)
    if not ok:
        return jsonify({"success": False, "error": dataset_state["error"]}), 400

    return jsonify(
        {
            "success": True,
            "message": f"Uploaded and loaded {safe_name}",
            "dataset": dataset_state,
        }
    )


# ------------------------------------------
# Overview API (Backward-Compatible + Enhanced)
# ------------------------------------------


@app.route("/overview", methods=["GET"])
def churn_overview():
    if not dataset_state["loaded"] or latest_df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503
    if not model_info["loaded"]:
        return jsonify({"error": model_info["error"] or "ML model not loaded"}), 503

    try:
        latest = get_latest_customers()
        high_risk = latest[latest["risk_level"] == "High"]

        total_customers = int(len(latest))
        high_risk_count = int(len(high_risk))
        average_risk = round(float(latest["churn_probability"].mean()), 2)

        historical_offers_received = (
            int(pd.to_numeric(df["offers_received_total"], errors="coerce").fillna(0).sum())
            if "offers_received_total" in df.columns
            else 0
        )
        unique_customer_offers_total = (
            int(pd.to_numeric(latest["offers_received_total"], errors="coerce").fillna(0).sum())
            if "offers_received_total" in latest.columns
            else 0
        )
        churned_customers = (
            int((pd.to_numeric(latest["churn"], errors="coerce") == 1).sum())
            if "churn" in latest.columns
            else 0
        )
        avg_spend_90d = (
            round(float(pd.to_numeric(latest["spend_90d"], errors="coerce").mean()), 2)
            if "spend_90d" in latest.columns
            else 0.0
        )

        db = SessionLocal()
        try:
            offer_stats = _offer_kpis(db)
        finally:
            db.close()

        risk_bands = {
            "Low": int((latest["risk_level"] == "Low").sum()),
            "Medium": int((latest["risk_level"] == "Medium").sum()),
            "High": int((latest["risk_level"] == "High").sum()),
        }

        churn_distribution = {
            "retained": int((pd.to_numeric(latest["churn"], errors="coerce") == 0).sum())
            if "churn" in latest.columns
            else 0,
            "churned": churned_customers,
        }

        reasons = _build_churn_reasons(latest, high_risk)

        priority_cols = [
            c
            for c in [
                "customer_id",
                "churn_probability",
                "risk_level",
                "customer_value",
                "priority_score",
                "recency_days",
                "visits_30d",
                "recommended_offer",
                "model_recommended_offer",
            ]
            if c in latest.columns
        ]
        priority_customers = (
            latest.sort_values("priority_score", ascending=False).head(15)[priority_cols]
        )

        return jsonify(
            {
                "title": "Customer Churn Overview",
                "definition": (
                    "Churn risk represents the estimated probability that a customer "
                    "may stop purchasing based on their latest behavioral snapshot."
                ),
                "dataset_name": dataset_state["filename"],
                "last_updated": dataset_state["last_loaded_at"],
                "model_name": model_info["name"],
                "kpis": {
                    "total_snapshot_records": dataset_state["row_count"],
                    "customers_scored": total_customers,
                    "high_risk_customers": high_risk_count,
                    "average_churn_risk": average_risk,
                    "churned_customers": churned_customers,
                    "historical_offers_received": historical_offers_received,
                    "unique_customer_offers_total": unique_customer_offers_total,
                    "retention_offers_sent": offer_stats["offers_sent_total"],
                    "total_db_offers": offer_stats["total_offers"],
                    "avg_spend_90d": avg_spend_90d,
                },
                "risk_bands": risk_bands,
                "churn_distribution": churn_distribution,
                "offer_kpis": offer_stats,
                "top_churn_reasons": reasons,
                "priority_customers": df_records_clean(priority_customers),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ------------------------------------------
# Customer Explorer & Profile APIs
# ------------------------------------------


@app.route("/customers", methods=["GET"])
def get_customers():
    if not dataset_state["loaded"] or latest_df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    try:
        search = request.args.get("search", "").strip()
        risk_filter = request.args.get("risk", "").strip()
        churn_filter = request.args.get("churn", "").strip()
        segment_filter = request.args.get("category", "").strip()
        sort_by = request.args.get("sort_by", "priority_score").strip()
        sort_dir = request.args.get("sort_dir", "desc").strip().lower()
        page = max(1, int(request.args.get("page", 1)))
        limit = min(500, max(1, int(request.args.get("limit", 25))))

        customers = get_latest_customers()

        if search:
            cids = customers["customer_id"].astype(str)
            exact = customers[cids == search]
            if not exact.empty:
                customers = exact
            else:
                mask = cids.str.contains(search, case=False, na=False, regex=False)
                for col in ("recommended_offer", "top_category", "age_band", "income_band"):
                    if col in customers.columns:
                        mask = mask | customers[col].astype(str).str.contains(
                            search, case=False, na=False, regex=False
                        )
                customers = customers[mask]

        if risk_filter and risk_filter.lower() != "all":
            customers = customers[
                customers["risk_level"].astype(str).str.lower() == risk_filter.lower()
            ]

        if churn_filter in ("0", "1") and "churn" in customers.columns:
            customers = customers[
                pd.to_numeric(customers["churn"], errors="coerce") == int(churn_filter)
            ]

        if segment_filter and segment_filter.lower() != "all" and "top_category" in customers.columns:
            customers = customers[
                customers["top_category"].astype(str).str.lower() == segment_filter.lower()
            ]

        total_matched = int(len(customers))

        allowed_sorts = {
            "customer_id",
            "churn_probability",
            "priority_score",
            "spend_90d",
            "spend_30d",
            "visits_30d",
            "visits_90d",
            "recency_days",
            "tenure_days",
            "offers_received_90d",
            "churn",
        }
        if sort_by not in allowed_sorts or sort_by not in customers.columns:
            sort_by = "priority_score" if "priority_score" in customers.columns else "customer_id"

        customers = customers.sort_values(sort_by, ascending=(sort_dir == "asc"))

        start = (page - 1) * limit
        page_df = customers.iloc[start : start + limit]

        display_cols = [
            c
            for c in [
                "customer_id",
                "cutoff_day",
                "churn",
                "churn_30d",
                "churn_90d",
                "churn_probability",
                "risk_level",
                "priority_score",
                "customer_value",
                "spend_30d",
                "spend_90d",
                "visits_30d",
                "visits_90d",
                "recency_days",
                "tenure_days",
                "avg_basket_value",
                "offers_received_90d",
                "offers_received_total",
                "offer_responded",
                "recommended_offer",
                "model_recommended_offer",
                "customer_returned",
                "top_category",
                "age_band",
                "income_band",
                "household_size",
            ]
            if c in page_df.columns
        ]

        return jsonify(
            {
                "total": total_matched,
                "page": page,
                "limit": limit,
                "total_pages": max(1, (total_matched + limit - 1) // limit),
                "customers": df_records_clean(page_df[display_cols]),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/customers/<int:customer_id>", methods=["GET"])
def get_customer_detail(customer_id):
    if not dataset_state["loaded"] or df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    try:
        snapshots_df = df[df["customer_id"] == customer_id].copy()
        if snapshots_df.empty:
            return jsonify({"error": f"Customer #{customer_id} not found"}), 404

        if "cutoff_day" in snapshots_df.columns:
            snapshots_df = snapshots_df.sort_values("cutoff_day", ascending=True)

        latest_row = get_latest_customers()
        latest_match = latest_row[latest_row["customer_id"] == customer_id]
        profile = (
            df_records_clean(latest_match)[0]
            if not latest_match.empty
            else df_records_clean(snapshots_df.tail(1))[0]
        )

        snap_cols = [
            c
            for c in [
                "cutoff_day",
                "recency_days",
                "visits_30d",
                "visits_90d",
                "spend_30d",
                "spend_90d",
                "avg_basket_value",
                "offers_received_90d",
                "churn",
                "churn_30d",
                "churn_90d",
                "offer_responded",
                "customer_returned",
            ]
            if c in snapshots_df.columns
        ]

        db = SessionLocal()
        try:
            offers = (
                db.query(RetentionOffer)
                .filter(RetentionOffer.customer_id == customer_id)
                .order_by(desc(RetentionOffer.created_at))
                .all()
            )
            timeline = (
                db.query(CustomerTimeline)
                .filter(CustomerTimeline.customer_id == customer_id)
                .order_by(desc(CustomerTimeline.created_at))
                .all()
            )
            predictions = (
                db.query(PredictionHistory)
                .filter(PredictionHistory.customer_id == customer_id)
                .order_by(desc(PredictionHistory.created_at))
                .limit(20)
                .all()
            )
            return jsonify(
                {
                    "customer_id": customer_id,
                    "profile": profile,
                    "snapshots": df_records_clean(snapshots_df[snap_cols]),
                    "offers": [o.to_dict() for o in offers],
                    "timeline": [t.to_dict() for t in timeline],
                    "predictions": [p.to_dict() for p in predictions],
                }
            )
        finally:
            db.close()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/customers/<int:customer_id>/offers", methods=["GET"])
def get_customer_offers(customer_id):
    db = SessionLocal()
    try:
        offers = (
            db.query(RetentionOffer)
            .filter(RetentionOffer.customer_id == customer_id)
            .order_by(desc(RetentionOffer.created_at))
            .all()
        )
        return jsonify(
            {
                "customer_id": customer_id,
                "total": len(offers),
                "offers": [o.to_dict() for o in offers],
            }
        )
    finally:
        db.close()


@app.route("/customers/<int:customer_id>/timeline", methods=["GET"])
def get_customer_timeline(customer_id):
    db = SessionLocal()
    try:
        events = (
            db.query(CustomerTimeline)
            .filter(CustomerTimeline.customer_id == customer_id)
            .order_by(desc(CustomerTimeline.created_at))
            .all()
        )
        return jsonify(
            {
                "customer_id": customer_id,
                "total": len(events),
                "events": [e.to_dict() for e in events],
            }
        )
    finally:
        db.close()


# ------------------------------------------
# ML Prediction APIs (Preserved + Persisted)
# ------------------------------------------


@app.route("/predict", methods=["POST"])
def predict():
    if not model_info["loaded"]:
        return jsonify({"error": model_info["error"] or "ML model not loaded"}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Please provide customer data"}), 400

        customer_id = data.get("customer_id")
        input_source = "manual"
        customer_snapshot = None

        if customer_id is not None and str(customer_id).strip() != "":
            cid = int(customer_id)
            if not df.empty:
                matched = df[df["customer_id"] == cid]
                if not matched.empty:
                    if "cutoff_day" in matched.columns:
                        matched = matched.sort_values("cutoff_day", ascending=True)
                    customer_snapshot = matched.tail(1).to_dict(orient="records")[0]
                    input_source = "customer"

        if customer_snapshot is not None:
            merged = defaults.copy()
            merged.update({k: v for k, v in customer_snapshot.items() if k in features and not pd.isna(v)})
            # Allow explicit overrides from payload
            for k, v in data.items():
                if k in features and v is not None and v != "":
                    merged[k] = v
            result = predict_customer_data(merged)
            result["customer_id"] = int(customer_id)
            result["activity"] = {
                "recency_days": clean_val(merged.get("recency_days")),
                "visits_30d": clean_val(merged.get("visits_30d")),
                "visits_90d": clean_val(merged.get("visits_90d")),
                "spend_30d": clean_val(merged.get("spend_30d")),
                "spend_90d": clean_val(merged.get("spend_90d")),
                "avg_basket_value": clean_val(merged.get("avg_basket_value")),
                "top_category": clean_val(merged.get("top_category")),
            }
        else:
            merged = defaults.copy()
            for k, v in data.items():
                if k in features and v is not None and v != "":
                    merged[k] = v
            result = predict_customer_data(merged)

        # Persist prediction history
        db = SessionLocal()
        try:
            valid_cid = None
            if customer_id is not None and str(customer_id).strip() != "":
                cid_int = int(customer_id)
                if ensure_customer_in_db(db, cid_int) is not None:
                    valid_cid = cid_int

            pred_rec = PredictionHistory(
                prediction_id=_make_id("PRD"),
                customer_id=valid_cid,
                model_name=result["model_name"],
                churn_probability=result["churn_probability"],
                prediction=result["prediction"],
                risk_level=result["risk_level"],
                recommended_offer=result["recommended_offer"],
                input_source=input_source,
                created_at=utcnow(),
            )
            db.add(pred_rec)

            if valid_cid is not None:
                add_timeline_event(
                    db,
                    valid_cid,
                    "prediction_generated",
                    f"Churn prediction generated ({result['churn_probability']}%)",
                    f"Model: {result['model_name']} | Risk: {result['risk_level']} | Recommended: {result['recommended_offer']}",
                    {
                        "prediction_id": pred_rec.prediction_id,
                        "churn_probability": result["churn_probability"],
                        "risk_level": result["risk_level"],
                    },
                )
                if result["risk_level"] == "High":
                    add_timeline_event(
                        db,
                        valid_cid,
                        "high_risk_identified",
                        "Customer identified as High Risk",
                        f"Predicted churn probability reached {result['churn_probability']}%.",
                    )

            db.commit()
            result["prediction_id"] = pred_rec.prediction_id
        except Exception:
            db.rollback()
        finally:
            db.close()

        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/customer/<int:customer_id>/predict", methods=["GET"])
def predict_selected_customer(customer_id):
    if not model_info["loaded"]:
        return jsonify({"error": model_info["error"] or "ML model not loaded"}), 503
    if df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    try:
        customer = df[df["customer_id"] == customer_id]
        if customer.empty:
            return jsonify({"error": "Customer not found"}), 404
        if "cutoff_day" in customer.columns:
            customer = customer.sort_values("cutoff_day", ascending=True)
        row = customer.tail(1).to_dict(orient="records")[0]
        result = predict_customer_data(row)
        result["customer_id"] = customer_id

        db = SessionLocal()
        try:
            if ensure_customer_in_db(db, customer_id) is not None:
                pred_rec = PredictionHistory(
                    prediction_id=_make_id("PRD"),
                    customer_id=customer_id,
                    model_name=result["model_name"],
                    churn_probability=result["churn_probability"],
                    prediction=result["prediction"],
                    risk_level=result["risk_level"],
                    recommended_offer=result["recommended_offer"],
                    input_source="customer",
                    created_at=utcnow(),
                )
                db.add(pred_rec)
                add_timeline_event(
                    db,
                    customer_id,
                    "prediction_generated",
                    f"Churn prediction generated ({result['churn_probability']}%)",
                    f"Model: {result['model_name']} | Risk: {result['risk_level']}",
                )
                db.commit()
                result["prediction_id"] = pred_rec.prediction_id
        except Exception:
            db.rollback()
        finally:
            db.close()

        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/predictions", methods=["GET"])
def get_prediction_history():
    limit = min(200, max(1, int(request.args.get("limit", 50))))
    customer_id = request.args.get("customer_id", "").strip()
    db = SessionLocal()
    try:
        query = db.query(PredictionHistory).order_by(desc(PredictionHistory.created_at))
        if customer_id:
            query = query.filter(PredictionHistory.customer_id == int(customer_id))
        items = query.limit(limit).all()
        return jsonify(
            {
                "total": len(items),
                "predictions": [p.to_dict() for p in items],
            }
        )
    finally:
        db.close()


# ------------------------------------------
# Analytics Endpoints
# ------------------------------------------


@app.route("/analytics/churn", methods=["GET"])
def analytics_churn():
    if not dataset_state["loaded"] or latest_df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    latest = get_latest_customers()
    high_risk = latest[latest["risk_level"] == "High"]

    risk_distribution = [
        {"name": "High Risk", "value": int((latest["risk_level"] == "High").sum()), "key": "High"},
        {"name": "Medium Risk", "value": int((latest["risk_level"] == "Medium").sum()), "key": "Medium"},
        {"name": "Low Risk", "value": int((latest["risk_level"] == "Low").sum()), "key": "Low"},
    ]

    historical_churn = []
    for col, label in [("churn", "Overall Churn"), ("churn_30d", "30-Day Churn"), ("churn_90d", "90-Day Churn")]:
        if col in latest.columns:
            s = pd.to_numeric(latest[col], errors="coerce").dropna()
            historical_churn.append(
                {
                    "metric": label,
                    "churned": int((s == 1).sum()),
                    "retained": int((s == 0).sum()),
                    "churn_rate": round(float((s == 1).mean()) * 100, 2) if len(s) else 0,
                }
            )

    # Spend & Activity by Risk Level
    spend_by_risk = []
    activity_by_risk = []
    for level in ("Low", "Medium", "High"):
        sub = latest[latest["risk_level"] == level]
        if sub.empty:
            continue
        spend_by_risk.append(
            {
                "risk_level": level,
                "avg_spend_30d": round(float(pd.to_numeric(sub["spend_30d"], errors="coerce").mean()), 2) if "spend_30d" in sub.columns else 0,
                "avg_spend_90d": round(float(pd.to_numeric(sub["spend_90d"], errors="coerce").mean()), 2) if "spend_90d" in sub.columns else 0,
                "total_spend_90d": round(float(pd.to_numeric(sub["spend_90d"], errors="coerce").sum()), 2) if "spend_90d" in sub.columns else 0,
                "customers": int(len(sub)),
            }
        )
        activity_by_risk.append(
            {
                "risk_level": level,
                "avg_visits_30d": round(float(pd.to_numeric(sub["visits_30d"], errors="coerce").mean()), 2) if "visits_30d" in sub.columns else 0,
                "avg_visits_90d": round(float(pd.to_numeric(sub["visits_90d"], errors="coerce").mean()), 2) if "visits_90d" in sub.columns else 0,
                "avg_recency_days": round(float(pd.to_numeric(sub["recency_days"], errors="coerce").mean()), 2) if "recency_days" in sub.columns else 0,
            }
        )

    # Recency distribution bins
    recency_bins = []
    if "recency_days" in latest.columns:
        bins = [-1, 7, 14, 30, 60, 90, 9999]
        labels = ["0-7d", "8-14d", "15-30d", "31-60d", "61-90d", "90+d"]
        cats = pd.cut(pd.to_numeric(latest["recency_days"], errors="coerce"), bins=bins, labels=labels)
        counts = cats.value_counts().reindex(labels, fill_value=0)
        recency_bins = [{"bucket": str(k), "customers": int(v)} for k, v in counts.items()]

    # Historical dataset offer response & return analysis
    historical_offer_return = []
    if "offer_responded" in latest.columns:
        resp = pd.to_numeric(latest["offer_responded"], errors="coerce").dropna()
        historical_offer_return.append(
            {
                "name": "Responded",
                "value": int((resp == 1).sum()),
            }
        )
        historical_offer_return.append(
            {
                "name": "No Response",
                "value": int((resp == 0).sum()),
            }
        )

    customer_return_dist = []
    if "customer_returned" in latest.columns:
        ret = pd.to_numeric(latest["customer_returned"], errors="coerce").dropna()
        customer_return_dist = [
            {"name": "Returned", "value": int((ret == 1).sum())},
            {"name": "Did Not Return", "value": int((ret == 0).sum())},
        ]

    # Top categories by average risk
    category_risk = []
    if "top_category" in latest.columns and latest["churn_probability"].notna().any():
        grp = (
            latest.groupby("top_category")
            .agg(
                customers=("customer_id", "count"),
                avg_risk=("churn_probability", "mean"),
                avg_spend=("spend_90d", "mean") if "spend_90d" in latest.columns else ("customer_id", "count"),
            )
            .sort_values("customers", ascending=False)
            .head(8)
        )
        for cat, row in grp.iterrows():
            category_risk.append(
                {
                    "category": str(cat),
                    "customers": int(row["customers"]),
                    "avg_risk": round(float(row["avg_risk"]), 2),
                    "avg_spend": round(float(row["avg_spend"]), 2),
                }
            )

    # Top segments by risk band
    risk_tables = {}
    cols = [
        c
        for c in [
            "customer_id",
            "churn_probability",
            "risk_level",
            "customer_value",
            "priority_score",
            "recency_days",
            "visits_30d",
            "spend_90d",
            "churn",
            "recommended_offer",
            "model_recommended_offer",
        ]
        if c in latest.columns
    ]
    for level in ("High", "Medium", "Low"):
        risk_tables[level] = df_records_clean(
            latest[latest["risk_level"] == level]
            .sort_values("priority_score", ascending=False)
            .head(50)[cols]
        )

    return jsonify(
        {
            "dataset_name": dataset_state["filename"],
            "model_available": model_info["loaded"],
            "model_name": model_info["name"],
            "risk_distribution": risk_distribution,
            "historical_churn": historical_churn,
            "spend_by_risk": spend_by_risk,
            "activity_by_risk": activity_by_risk,
            "recency_distribution": recency_bins,
            "historical_offer_response": historical_offer_return,
            "historical_customer_return": customer_return_dist,
            "category_risk": category_risk,
            "top_churn_reasons": _build_churn_reasons(latest, high_risk),
            "risk_tables": risk_tables,
        }
    )


@app.route("/analytics/retention", methods=["GET"])
def analytics_retention():
    db = SessionLocal()
    try:
        kpis = _offer_kpis(db)
        offers = db.query(RetentionOffer).order_by(RetentionOffer.created_at.asc()).all()
        campaigns = db.query(Campaign).all()

        # Offers sent over time (by date)
        over_time_map = {}
        type_map = {}
        status_map = {}
        return_counts = {"Returned": 0, "Did Not Return": 0, "Pending / Unknown": 0}

        for o in offers:
            day_key = (o.sent_at or o.created_at).strftime("%Y-%m-%d")
            over_time_map[day_key] = over_time_map.get(day_key, 0) + 1
            type_map[o.offer_type] = type_map.get(o.offer_type, 0) + 1
            status_map[o.offer_status] = status_map.get(o.offer_status, 0) + 1
            if o.customer_returned is True:
                return_counts["Returned"] += 1
            elif o.customer_returned is False:
                return_counts["Did Not Return"] += 1
            else:
                return_counts["Pending / Unknown"] += 1

        campaign_perf = [c.to_dict(include_stats=True) for c in campaigns]

        return jsonify(
            {
                "has_data": len(offers) > 0,
                "kpis": kpis,
                "offers_over_time": [
                    {"date": k, "offers": v} for k, v in sorted(over_time_map.items())
                ],
                "offer_type_distribution": [
                    {"offer_type": k, "count": v}
                    for k, v in sorted(type_map.items(), key=lambda x: x[1], reverse=True)
                ],
                "offer_status_distribution": [
                    {"status": k, "count": v} for k, v in status_map.items()
                ],
                "customer_return_analysis": [
                    {"name": k, "value": v} for k, v in return_counts.items()
                ],
                "campaign_performance": campaign_perf,
            }
        )
    finally:
        db.close()


# ------------------------------------------
# Model Performance Endpoint
# ------------------------------------------


@app.route("/model/performance", methods=["GET"])
def model_performance():
    return jsonify(compute_model_metrics())


# ------------------------------------------
# Historical Dataset Offers API (Read-Only CSV Aggregates)
# ------------------------------------------


@app.route("/offers/historical", methods=["GET"])
def historical_offers():
    if not dataset_state["loaded"] or df.empty:
        return jsonify({"error": dataset_state["error"] or "Dataset not loaded"}), 503

    try:
        search = request.args.get("search", "").strip()
        offer_type = request.args.get("offer_type", "").strip()
        outcome = request.args.get("outcome", "").strip()
        response_flag = request.args.get("response_flag", "").strip()
        view = request.args.get("view", "customers").strip().lower()
        sort_by = request.args.get("sort_by", "offers_received_total").strip()
        sort_dir = request.args.get("sort_dir", "desc").strip().lower()
        page = max(1, int(request.args.get("page", 1)))
        limit = min(500, max(1, int(request.args.get("limit", 25))))

        latest = get_latest_customers()

        # Real dataset KPIs (clearly distinguishing all-snapshot sum vs unique-customer latest sum)
        snapshot_sum_total = (
            int(pd.to_numeric(df["offers_received_total"], errors="coerce").fillna(0).sum())
            if "offers_received_total" in df.columns
            else 0
        )
        unique_sum_total = (
            int(pd.to_numeric(latest["offers_received_total"], errors="coerce").fillna(0).sum())
            if "offers_received_total" in latest.columns
            else 0
        )
        offers_90d_latest_sum = (
            int(pd.to_numeric(latest["offers_received_90d"], errors="coerce").fillna(0).sum())
            if "offers_received_90d" in latest.columns
            else 0
        )
        offers_90d_snapshot_sum = (
            int(pd.to_numeric(df["offers_received_90d"], errors="coerce").fillna(0).sum())
            if "offers_received_90d" in df.columns
            else 0
        )
        customers_with_offers = (
            int((pd.to_numeric(latest["offers_received_total"], errors="coerce").fillna(0) > 0).sum())
            if "offers_received_total" in latest.columns
            else 0
        )
        multi_offer_customers = (
            int((pd.to_numeric(latest["offers_received_total"], errors="coerce").fillna(0) > 1).sum())
            if "offers_received_total" in latest.columns
            else 0
        )
        avg_offers = (
            round(float(pd.to_numeric(latest["offers_received_total"], errors="coerce").mean()), 2)
            if "offers_received_total" in latest.columns
            else 0.0
        )
        avg_redemption_pct = (
            round(float(pd.to_numeric(latest["redemption_rate"], errors="coerce").mean()) * 100, 2)
            if "redemption_rate" in latest.columns
            else 0.0
        )
        avg_discount_share_pct = (
            round(float(pd.to_numeric(latest["discount_share"], errors="coerce").mean()) * 100, 2)
            if "discount_share" in latest.columns
            else 0.0
        )
        avg_coupon_visit_rate_pct = (
            round(float(pd.to_numeric(latest["coupon_visit_rate"], errors="coerce").mean()) * 100, 2)
            if "coupon_visit_rate" in latest.columns
            else 0.0
        )
        avg_days_since_offer = (
            round(float(pd.to_numeric(latest["days_since_last_offer"], errors="coerce").mean()), 1)
            if "days_since_last_offer" in latest.columns
            else 0.0
        )
        latest_responded = (
            int((pd.to_numeric(latest["offer_responded"], errors="coerce") == 1).sum())
            if "offer_responded" in latest.columns
            else 0
        )
        latest_returned = (
            int((pd.to_numeric(latest["customer_returned"], errors="coerce") == 1).sum())
            if "customer_returned" in latest.columns
            else 0
        )
        responded_rate_pct = (
            round((latest_responded / len(latest)) * 100, 2) if len(latest) else 0.0
        )

        # Distributions from latest snapshot (2,496 unique customers) + all snapshot counts
        def _dist(col, label_key):
            if col not in latest.columns:
                return []
            vc_latest = latest[col].fillna("Unknown").astype(str).value_counts()
            vc_all = df[col].fillna("Unknown").astype(str).value_counts()
            return [
                {
                    label_key: k,
                    "customers": int(v),
                    "snapshot_rows": int(vc_all.get(k, 0)),
                }
                for k, v in vc_latest.items()
            ]

        offer_type_dist = _dist("last_offer_type", "offer_type")
        outcome_dist = _dist("last_offer_outcome", "outcome")
        response_flag_dist = _dist("response_flag", "response_flag")
        recommended_dist = _dist("recommended_offer", "offer_type")

        distinct_types = (
            sorted(df["last_offer_type"].dropna().astype(str).unique().tolist())
            if "last_offer_type" in df.columns
            else []
        )
        distinct_outcomes = (
            sorted(df["last_offer_outcome"].dropna().astype(str).unique().tolist())
            if "last_offer_outcome" in df.columns
            else []
        )
        distinct_flags = (
            sorted(df["response_flag"].dropna().astype(str).unique().tolist())
            if "response_flag" in df.columns
            else []
        )

        # Select source frame for table view
        source_frame = df.copy() if view == "snapshots" else latest.copy()

        if search:
            cids = source_frame["customer_id"].astype(str)
            stripped = search.lstrip("#")
            exact = source_frame[cids == stripped]
            if not exact.empty:
                source_frame = exact
            else:
                mask = cids.str.contains(stripped, case=False, na=False, regex=False)
                for col in ("last_offer_type", "last_offer_outcome", "recommended_offer"):
                    if col in source_frame.columns:
                        mask = mask | source_frame[col].astype(str).str.contains(
                            search, case=False, na=False, regex=False
                        )
                source_frame = source_frame[mask]

        if offer_type and offer_type.lower() != "all" and "last_offer_type" in source_frame.columns:
            source_frame = source_frame[source_frame["last_offer_type"].astype(str) == offer_type]

        if outcome and outcome.lower() != "all" and "last_offer_outcome" in source_frame.columns:
            source_frame = source_frame[source_frame["last_offer_outcome"].astype(str) == outcome]

        if response_flag and response_flag.lower() != "all" and "response_flag" in source_frame.columns:
            source_frame = source_frame[source_frame["response_flag"].astype(str) == response_flag]

        total_matched = int(len(source_frame))

        allowed_sorts = {
            "customer_id",
            "cutoff_day",
            "offers_received_total",
            "offers_received_90d",
            "days_since_last_offer",
            "redemption_rate",
            "discount_share",
            "offer_responded",
            "customer_returned",
        }
        if sort_by not in allowed_sorts or sort_by not in source_frame.columns:
            sort_by = "offers_received_total" if "offers_received_total" in source_frame.columns else "customer_id"

        source_frame = source_frame.sort_values(
            [sort_by, "customer_id"] if sort_by != "customer_id" else ["customer_id"],
            ascending=(sort_dir == "asc"),
        )

        start = (page - 1) * limit
        page_df = source_frame.iloc[start : start + limit]

        cols = [
            c
            for c in [
                "customer_id",
                "cutoff_day",
                "offers_received_total",
                "offers_received_90d",
                "days_since_last_offer",
                "last_offer_type",
                "last_offer_outcome",
                "redemption_rate",
                "discount_share",
                "coupon_visit_rate",
                "avg_basket_with_discount",
                "avg_basket_without_discount",
                "offer_responded",
                "customer_returned",
                "response_flag",
                "recommended_offer",
            ]
            if c in page_df.columns
        ]

        return jsonify(
            {
                "available": True,
                "data_source": dataset_state["filename"],
                "view": view,
                "reconstruction_possible": False,
                "reconstruction_note": (
                    f"Source CSV '{dataset_state['filename']}' contains customer-snapshot aggregate fields "
                    "(offers_received_total, offers_received_90d, last_offer_type, last_offer_outcome, "
                    "days_since_last_offer, redemption_rate), NOT individual offer transaction IDs or exact calendar send dates. "
                    f"The sum of offers_received_total across all {dataset_state['row_count']:,} snapshot rows is {snapshot_sum_total:,}, "
                    f"while the deduplicated sum across {dataset_state['unique_customers']:,} unique customers' latest snapshots is {unique_sum_total:,}. "
                    "No individual offer IDs or dates have been fabricated."
                ),
                "kpis": {
                    "snapshot_sum_offers_total": snapshot_sum_total,
                    "unique_customer_offers_total": unique_sum_total,
                    "offers_90d_latest_sum": offers_90d_latest_sum,
                    "offers_90d_snapshot_sum": offers_90d_snapshot_sum,
                    "unique_customers_with_offers": customers_with_offers,
                    "multi_offer_customers": multi_offer_customers,
                    "avg_offers_per_customer": avg_offers,
                    "avg_redemption_rate_pct": avg_redemption_pct,
                    "avg_discount_share_pct": avg_discount_share_pct,
                    "avg_coupon_visit_rate_pct": avg_coupon_visit_rate_pct,
                    "avg_days_since_last_offer": avg_days_since_offer,
                    "latest_responded_count": latest_responded,
                    "latest_returned_count": latest_returned,
                    "responded_rate_pct": responded_rate_pct,
                    "snapshot_records_total": dataset_state["row_count"],
                },
                "offer_type_distribution": offer_type_dist,
                "outcome_distribution": outcome_dist,
                "response_flag_distribution": response_flag_dist,
                "recommended_offer_distribution": recommended_dist,
                "filter_options": {
                    "offer_types": distinct_types,
                    "outcomes": distinct_outcomes,
                    "response_flags": distinct_flags,
                },
                "total": total_matched,
                "page": page,
                "limit": limit,
                "total_pages": max(1, (total_matched + limit - 1) // limit),
                "items": df_records_clean(page_df[cols]),
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ------------------------------------------
# Retention Offers & Permanent History APIs
# ------------------------------------------


@app.route("/offers", methods=["GET"])
def list_offers():
    search = request.args.get("search", "").strip()
    status_filter = request.args.get("status", "").strip()
    offer_type = request.args.get("offer_type", "").strip()
    campaign_id = request.args.get("campaign_id", "").strip()
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    sort_dir = request.args.get("sort_dir", "desc").strip().lower()
    page = max(1, int(request.args.get("page", 1)))
    limit = min(200, max(1, int(request.args.get("limit", 25))))

    db = SessionLocal()
    try:
        query = db.query(RetentionOffer)

        if search:
            like = f"%{search}%"
            filters = [RetentionOffer.offer_id.ilike(like), RetentionOffer.offer_type.ilike(like)]
            if search.isdigit():
                filters.append(RetentionOffer.customer_id == int(search))
            else:
                # allow searching '#123'
                stripped = search.lstrip("#")
                if stripped.isdigit():
                    filters.append(RetentionOffer.customer_id == int(stripped))
            from sqlalchemy import or_

            query = query.filter(or_(*filters))

        if status_filter and status_filter.lower() != "all":
            query = query.filter(RetentionOffer.offer_status == status_filter)

        if offer_type and offer_type.lower() != "all":
            query = query.filter(RetentionOffer.offer_type == offer_type)

        if campaign_id and campaign_id.lower() != "all":
            query = query.filter(RetentionOffer.campaign_id == campaign_id)

        if date_from:
            try:
                dt_from = datetime.fromisoformat(date_from).replace(tzinfo=timezone.utc)
                query = query.filter(RetentionOffer.created_at >= dt_from)
            except ValueError:
                pass

        if date_to:
            try:
                dt_to = datetime.fromisoformat(date_to).replace(
                    hour=23, minute=59, second=59, tzinfo=timezone.utc
                )
                query = query.filter(RetentionOffer.created_at <= dt_to)
            except ValueError:
                pass

        total_matched = query.count()
        order_col = (
            RetentionOffer.created_at.asc()
            if sort_dir == "asc"
            else RetentionOffer.created_at.desc()
        )
        rows = (
            query.order_by(order_col, RetentionOffer.id.desc())
            .offset((page - 1) * limit)
            .limit(limit)
            .all()
        )

        # Count offers per customer across ALL history (for multi-offer badge)
        all_counts = dict(
            db.query(RetentionOffer.customer_id, func.count(RetentionOffer.id))
            .group_by(RetentionOffer.customer_id)
            .all()
        )

        offers_out = []
        for r in rows:
            d = r.to_dict()
            d["customer_offer_count"] = int(all_counts.get(r.customer_id, 1))
            offers_out.append(d)

        distinct_types = [
            t for (t,) in db.query(RetentionOffer.offer_type).distinct().order_by(RetentionOffer.offer_type).all()
        ]

        return jsonify(
            {
                "total": total_matched,
                "page": page,
                "limit": limit,
                "total_pages": max(1, (total_matched + limit - 1) // limit),
                "kpis": _offer_kpis(db),
                "offer_types": distinct_types,
                "offers": offers_out,
            }
        )
    finally:
        db.close()


@app.route("/offers", methods=["POST"])
def create_offer():
    data = request.get_json() or {}
    customer_id = data.get("customer_id")
    offer_type = str(data.get("offer_type") or "").strip()

    if customer_id is None or str(customer_id).strip() == "":
        return jsonify({"error": "customer_id is required"}), 400
    if not offer_type:
        return jsonify({"error": "offer_type is required"}), 400

    try:
        cid = int(customer_id)
    except ValueError:
        return jsonify({"error": "customer_id must be a valid integer"}), 400

    status = str(data.get("offer_status") or "Draft").strip()
    if status not in ALLOWED_OFFER_STATUSES:
        return jsonify({"error": f"Invalid offer_status. Allowed: {sorted(ALLOWED_OFFER_STATUSES)}"}), 400

    db = SessionLocal()
    try:
        customer = ensure_customer_in_db(db, cid)
        if customer is None:
            return jsonify({"error": f"Customer #{cid} not found in database"}), 404

        campaign_id = str(data.get("campaign_id") or "").strip() or None
        if campaign_id:
            campaign = db.query(Campaign).filter(Campaign.campaign_id == campaign_id).first()
            if campaign is None:
                return jsonify({"error": f"Campaign {campaign_id} not found"}), 404

        prior_count = (
            db.query(func.count(RetentionOffer.id))
            .filter(RetentionOffer.customer_id == cid)
            .scalar()
            or 0
        )

        now = utcnow()
        offer_id = _next_offer_id(db)
        sent_at = now if status in ("Sent", "Viewed", "Accepted", "Rejected") else None
        response_date = now if status in ("Accepted", "Rejected") else None

        returned_raw = data.get("customer_returned")
        customer_returned = None
        if isinstance(returned_raw, bool):
            customer_returned = returned_raw
        elif isinstance(returned_raw, str) and returned_raw.lower() in ("true", "yes", "1"):
            customer_returned = True
        elif isinstance(returned_raw, str) and returned_raw.lower() in ("false", "no", "0"):
            customer_returned = False

        churn_risk = data.get("churn_risk_at_offer")
        if churn_risk is None or churn_risk == "":
            churn_risk = customer.churn_probability

        offer = RetentionOffer(
            offer_id=offer_id,
            customer_id=cid,
            offer_type=offer_type,
            offer_description=str(data.get("offer_description") or "").strip(),
            campaign_id=campaign_id,
            created_at=now,
            sent_at=sent_at,
            expiry_date=str(data.get("expiry_date") or "").strip() or None,
            churn_risk_at_offer=float(churn_risk) if churn_risk is not None else None,
            offer_status=status,
            customer_response=str(data.get("customer_response") or "").strip() or None,
            response_date=response_date,
            customer_returned=customer_returned,
            notes=str(data.get("notes") or "").strip() or None,
            updated_at=now,
        )
        db.add(offer)

        ev_type = "followup_offer_created" if prior_count > 0 else "offer_created"
        ev_title = (
            f"Follow-up offer created ({offer_id})"
            if prior_count > 0
            else f"Retention offer created ({offer_id})"
        )
        add_timeline_event(
            db,
            cid,
            ev_type,
            ev_title,
            f"Type: {offer_type}" + (f" | {offer.offer_description}" if offer.offer_description else ""),
            {"offer_id": offer_id, "offer_type": offer_type, "status": status},
        )
        if status == "Sent":
            add_timeline_event(
                db,
                cid,
                "offer_sent",
                f"Retention offer sent ({offer_id})",
                f"Status recorded as Sent for {offer_type}.",
                {"offer_id": offer_id},
            )

        db.commit()
        db.refresh(offer)
        out = offer.to_dict()
        out["customer_offer_count"] = prior_count + 1
        return jsonify(out), 201
    except Exception as exc:
        db.rollback()
        return jsonify({"error": str(exc)}), 500
    finally:
        db.close()


@app.route("/offers/<string:offer_id>", methods=["GET"])
def get_offer(offer_id):
    db = SessionLocal()
    try:
        offer = db.query(RetentionOffer).filter(RetentionOffer.offer_id == offer_id).first()
        if offer is None:
            return jsonify({"error": f"Offer {offer_id} not found"}), 404
        return jsonify(offer.to_dict())
    finally:
        db.close()


@app.route("/offers/<string:offer_id>", methods=["PATCH"])
def update_offer(offer_id):
    data = request.get_json() or {}
    db = SessionLocal()
    try:
        offer = db.query(RetentionOffer).filter(RetentionOffer.offer_id == offer_id).first()
        if offer is None:
            return jsonify({"error": f"Offer {offer_id} not found"}), 404

        now = utcnow()
        old_status = offer.offer_status
        old_returned = offer.customer_returned

        if "offer_status" in data and data["offer_status"]:
            new_status = str(data["offer_status"]).strip()
            if new_status not in ALLOWED_OFFER_STATUSES:
                return jsonify({"error": f"Invalid offer_status. Allowed: {sorted(ALLOWED_OFFER_STATUSES)}"}), 400
            offer.offer_status = new_status
            if new_status in ("Sent", "Viewed", "Accepted", "Rejected") and offer.sent_at is None:
                offer.sent_at = now
            if new_status in ("Accepted", "Rejected") and offer.response_date is None:
                offer.response_date = now

        if "customer_response" in data:
            offer.customer_response = str(data["customer_response"] or "").strip() or None
            if offer.customer_response and offer.response_date is None:
                offer.response_date = now

        if "customer_returned" in data:
            raw = data["customer_returned"]
            if raw is None or raw == "":
                offer.customer_returned = None
            elif isinstance(raw, bool):
                offer.customer_returned = raw
            else:
                offer.customer_returned = str(raw).lower() in ("true", "yes", "1")

        if "notes" in data:
            offer.notes = str(data["notes"] or "").strip() or None
        if "offer_description" in data:
            offer.offer_description = str(data["offer_description"] or "").strip()
        if "expiry_date" in data:
            offer.expiry_date = str(data["expiry_date"] or "").strip() or None

        offer.updated_at = now

        if offer.offer_status != old_status:
            status_map = {
                "Sent": ("offer_sent", f"Retention offer sent ({offer.offer_id})"),
                "Viewed": ("offer_viewed", f"Offer viewed by customer ({offer.offer_id})"),
                "Accepted": ("offer_accepted", f"Offer accepted ({offer.offer_id})"),
                "Rejected": ("offer_rejected", f"Offer rejected ({offer.offer_id})"),
                "Expired": ("offer_expired", f"Offer expired ({offer.offer_id})"),
                "Cancelled": ("offer_cancelled", f"Offer cancelled ({offer.offer_id})"),
            }
            ev_type, ev_title = status_map.get(
                offer.offer_status, ("offer_updated", f"Offer updated ({offer.offer_id})")
            )
            add_timeline_event(
                db,
                offer.customer_id,
                ev_type,
                ev_title,
                f"Status changed from {old_status} to {offer.offer_status}."
                + (f" Response: {offer.customer_response}" if offer.customer_response else ""),
                {"offer_id": offer.offer_id, "old_status": old_status, "new_status": offer.offer_status},
            )

        if offer.customer_returned is True and old_returned is not True:
            add_timeline_event(
                db,
                offer.customer_id,
                "customer_returned",
                f"Customer returned after offer ({offer.offer_id})",
                f"Recorded customer return following {offer.offer_type}.",
                {"offer_id": offer.offer_id},
            )

        db.commit()
        db.refresh(offer)
        return jsonify(offer.to_dict())
    except Exception as exc:
        db.rollback()
        return jsonify({"error": str(exc)}), 500
    finally:
        db.close()


# ------------------------------------------
# Campaign Management APIs
# ------------------------------------------


@app.route("/campaigns", methods=["GET"])
def list_campaigns():
    db = SessionLocal()
    try:
        campaigns = db.query(Campaign).order_by(desc(Campaign.created_at)).all()
        return jsonify(
            {
                "total": len(campaigns),
                "campaigns": [c.to_dict(include_stats=True) for c in campaigns],
            }
        )
    finally:
        db.close()


@app.route("/campaigns", methods=["POST"])
def create_campaign():
    data = request.get_json() or {}
    name = str(data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Campaign name is required"}), 400

    status = str(data.get("status") or "Draft").strip()
    if status not in ALLOWED_CAMPAIGN_STATUSES:
        return jsonify({"error": f"Invalid status. Allowed: {sorted(ALLOWED_CAMPAIGN_STATUSES)}"}), 400

    target_segment = str(data.get("target_segment") or "High Risk").strip()
    targeted_count = data.get("targeted_count")
    if targeted_count is None or targeted_count == "":
        # Compute real target count from latest dataset segment
        if not latest_df.empty:
            if "high" in target_segment.lower():
                targeted_count = int((latest_df["risk_level"] == "High").sum())
            elif "medium" in target_segment.lower():
                targeted_count = int((latest_df["risk_level"] == "Medium").sum())
            elif "low" in target_segment.lower():
                targeted_count = int((latest_df["risk_level"] == "Low").sum())
            else:
                targeted_count = int(len(latest_df))
        else:
            targeted_count = 0

    db = SessionLocal()
    try:
        campaign = Campaign(
            campaign_id=_next_campaign_id(db),
            name=name,
            description=str(data.get("description") or "").strip(),
            start_date=str(data.get("start_date") or "").strip() or None,
            end_date=str(data.get("end_date") or "").strip() or None,
            target_segment=target_segment,
            offer_type=str(data.get("offer_type") or "Personalized discount offer").strip(),
            status=status,
            targeted_count=int(targeted_count),
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(campaign)
        db.commit()
        db.refresh(campaign)
        return jsonify(campaign.to_dict(include_stats=True)), 201
    except Exception as exc:
        db.rollback()
        return jsonify({"error": str(exc)}), 500
    finally:
        db.close()


@app.route("/campaigns/<string:campaign_id>", methods=["GET"])
def get_campaign(campaign_id):
    db = SessionLocal()
    try:
        campaign = db.query(Campaign).filter(Campaign.campaign_id == campaign_id).first()
        if campaign is None:
            return jsonify({"error": f"Campaign {campaign_id} not found"}), 404
        out = campaign.to_dict(include_stats=True)
        out["offers"] = [o.to_dict() for o in campaign.offers]
        return jsonify(out)
    finally:
        db.close()


@app.route("/campaigns/<string:campaign_id>", methods=["PATCH"])
def update_campaign(campaign_id):
    data = request.get_json() or {}
    db = SessionLocal()
    try:
        campaign = db.query(Campaign).filter(Campaign.campaign_id == campaign_id).first()
        if campaign is None:
            return jsonify({"error": f"Campaign {campaign_id} not found"}), 404

        if "name" in data and str(data["name"]).strip():
            campaign.name = str(data["name"]).strip()
        if "description" in data:
            campaign.description = str(data["description"] or "").strip()
        if "start_date" in data:
            campaign.start_date = str(data["start_date"] or "").strip() or None
        if "end_date" in data:
            campaign.end_date = str(data["end_date"] or "").strip() or None
        if "target_segment" in data and str(data["target_segment"]).strip():
            campaign.target_segment = str(data["target_segment"]).strip()
        if "offer_type" in data and str(data["offer_type"]).strip():
            campaign.offer_type = str(data["offer_type"]).strip()
        if "targeted_count" in data and data["targeted_count"] is not None:
            campaign.targeted_count = int(data["targeted_count"])
        if "status" in data and data["status"]:
            new_status = str(data["status"]).strip()
            if new_status not in ALLOWED_CAMPAIGN_STATUSES:
                return jsonify({"error": f"Invalid status. Allowed: {sorted(ALLOWED_CAMPAIGN_STATUSES)}"}), 400
            campaign.status = new_status

        campaign.updated_at = utcnow()
        db.commit()
        db.refresh(campaign)
        return jsonify(campaign.to_dict(include_stats=True))
    except Exception as exc:
        db.rollback()
        return jsonify({"error": str(exc)}), 500
    finally:
        db.close()


# ------------------------------------------
# Run Flask Server
# ------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() in ("true", "1", "yes")
    app.run(debug=debug, host="127.0.0.1", port=port)
