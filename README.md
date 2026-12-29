# ChurnIQ – Backend API (Flask + SQLite + XGBoost)

Customer churn prediction, analytics, retention offers, permanent offer history, campaign management, and customer timeline API.

## Preserved Files
- `churn_model.pkl` – Existing trained XGBoost pipeline (not overwritten)
- `my_dataset_all_features.csv` – 12,473 snapshot records × 56 features (2,496 unique customers across 5 cutoff days)
- `app_backup.py`, `app_backup_before_offer_update.py` – Original backups

## Setup & Run (VS Code Terminal)

```powershell
cd C:\Users\Lenovo\churn-backend
.\venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

By default the backend runs at `http://127.0.0.1:5000` and automatically:
1. Initializes `churniq.db` (SQLite via SQLAlchemy)
2. Loads `churn_model.pkl`
3. Loads `my_dataset_all_features.csv` (or `my_dataset_all_features_modified.csv` / `DATASET_PATH` from `.env`)
4. Syncs unique customers into SQLite without overwriting offers, history, or campaigns

## Environment Variables
Copy `.env.example` to `.env` to customize:
- `DATASET_PATH`
- `MODEL_PATH`
- `DATABASE_URL`
- `PORT`

## Key API Routes
- `GET /` – Health check & endpoint list
- `GET /overview` – Churn KPIs, risk bands, top churn reasons (with accurate units), priority customers
- `GET /dataset/status`, `GET /dataset/summary`, `POST /dataset/reload`, `POST /dataset/upload`
- `GET /customers`, `GET /customers/<id>`, `GET /customers/<id>/offers`, `GET /customers/<id>/timeline`
- `POST /predict`, `GET /customer/<id>/predict`, `GET /predictions`
- `GET /offers`, `POST /offers`, `GET /offers/<offer_id>`, `PATCH /offers/<offer_id>`
- `GET /campaigns`, `POST /campaigns`, `GET /campaigns/<id>`, `PATCH /campaigns/<id>`
- `GET /analytics/churn`, `GET /analytics/retention`
- `GET /model/performance`
