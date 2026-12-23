
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)

# Load trained model and dataset
model = joblib.load("churn_model.pkl")
df = pd.read_csv("my_dataset_all_features.csv")

# Numeric model features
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

# Categorical model features
categorical_features = [
    "top_category",
    "preferred_time_of_day",
    "last_offer_type",
    "age_band",
    "income_band",
    "household_size"
]

# Exact feature order used by the model
features = numeric_features + categorical_features


# Default values for prediction form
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
    "household_size": "Unknown"
}


# Home API
@app.route("/")
def home():
    return jsonify({
        "message": "Customer Churn Prediction API is running!"
    })


# Predict churn from entered customer data
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "error": "Please provide customer data"
            }), 400

        customer = defaults.copy()
        customer.update(data)

        input_df = pd.DataFrame([customer])[features]

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        prediction = int(probability >= 0.5)

        if probability >= 0.65:
            risk = "High"
            offer = "Personalized discount offer"
        elif probability >= 0.35:
            risk = "Medium"
            offer = "Loyalty points offer"
        else:
            risk = "Low"
            offer = "Regular loyalty rewards"

        return jsonify({
            "prediction": prediction,
            "churn_probability": round(
                probability * 100, 2
            ),
            "risk_level": risk,
            "recommended_offer": offer,
            "message": (
                "Customer is likely to churn"
                if prediction == 1
                else "Customer is likely to stay"
            )
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Get unique customers for dashboard dropdown/search
@app.route("/customers", methods=["GET"])
def get_customers():
    try:
        search = request.args.get("search", "").strip()

        # Keep latest record for each customer
        customers = (
            df.sort_values("cutoff_day", ascending=True)
            .drop_duplicates(
                subset="customer_id",
                keep="last"
            )
        )

        customers = customers[
            [
                "customer_id",
                "recency_days",
                "tenure_days",
                "visits_30d",
                "spend_30d"
            ]
        ].copy()

        if search:
            customer_ids = customers["customer_id"].astype(str)

            # Exact ID match first
            exact = customers[
                customer_ids == search
            ]

            if not exact.empty:
                customers = exact
            else:
                # Search IDs containing entered text
                customers = customers[
                    customer_ids.str.contains(
                        search,
                        case=False,
                        na=False,
                        regex=False
                    )
                ]

        customers = customers.head(100)

        return jsonify({
            "total": len(customers),
            "customers": customers.to_dict(
                orient="records"
            )
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Predict churn for selected dataset customer
@app.route("/customer/<int:customer_id>/predict", methods=["GET"])
def predict_customer(customer_id):
    try:
        # Find customer and select latest record
        customer = (
            df[df["customer_id"] == customer_id]
            .sort_values("cutoff_day", ascending=True)
            .tail(1)
        )

        if customer.empty:
            return jsonify({
                "error": "Customer not found"
            }), 404

        input_df = customer[features]

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        prediction = int(probability >= 0.5)

        if probability >= 0.65:
            risk = "High"
            offer = "Personalized discount offer"
        elif probability >= 0.35:
            risk = "Medium"
            offer = "Loyalty points offer"
        else:
            risk = "Low"
            offer = "Regular loyalty rewards"

        return jsonify({
            "customer_id": customer_id,
            "prediction": prediction,
            "churn_probability": round(
                probability * 100, 2
            ),
            "risk_level": risk,
            "recommended_offer": offer,
            "message": (
                "Customer is likely to churn"
                if prediction == 1
                else "Customer is likely to stay"
            )
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
