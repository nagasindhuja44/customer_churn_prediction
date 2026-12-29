"""SQLAlchemy database models and session management for ChurnIQ."""

import json
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import declarative_base, relationship, scoped_session, sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "churniq.db")
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DEFAULT_DB_PATH}"

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record):
    if DATABASE_URL.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


SessionLocal = scoped_session(
    sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
)
Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


def iso_or_none(dt):
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.isoformat()


class Customer(Base):
    __tablename__ = "customers"

    customer_id = Column(Integer, primary_key=True, index=True)
    latest_cutoff_day = Column(Integer, nullable=True)
    recency_days = Column(Float, nullable=True)
    tenure_days = Column(Float, nullable=True)
    visits_30d = Column(Float, nullable=True)
    visits_90d = Column(Float, nullable=True)
    spend_30d = Column(Float, nullable=True)
    spend_90d = Column(Float, nullable=True)
    avg_basket_value = Column(Float, nullable=True)
    offers_received_90d = Column(Float, nullable=True)
    offers_received_total = Column(Float, nullable=True)
    offer_responded = Column(Integer, nullable=True)
    recommended_offer = Column(String(255), nullable=True)
    customer_returned = Column(Integer, nullable=True)
    churn = Column(Integer, nullable=True)
    churn_30d = Column(Integer, nullable=True)
    churn_90d = Column(Integer, nullable=True)
    churn_probability = Column(Float, nullable=True)
    risk_level = Column(String(20), nullable=True, index=True)
    customer_value = Column(Float, nullable=True)
    priority_score = Column(Float, nullable=True, index=True)
    top_category = Column(String(120), nullable=True)
    age_band = Column(String(60), nullable=True)
    income_band = Column(String(60), nullable=True)
    household_size = Column(String(60), nullable=True)
    imported_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    offers = relationship(
        "RetentionOffer",
        back_populates="customer",
        cascade="all, delete-orphan",
        order_by="desc(RetentionOffer.created_at)",
    )
    timeline_events = relationship(
        "CustomerTimeline",
        back_populates="customer",
        cascade="all, delete-orphan",
        order_by="desc(CustomerTimeline.created_at)",
    )
    predictions = relationship(
        "PredictionHistory",
        back_populates="customer",
        order_by="desc(PredictionHistory.created_at)",
    )

    def to_dict(self):
        return {
            "customer_id": self.customer_id,
            "latest_cutoff_day": self.latest_cutoff_day,
            "recency_days": self.recency_days,
            "tenure_days": self.tenure_days,
            "visits_30d": self.visits_30d,
            "visits_90d": self.visits_90d,
            "spend_30d": self.spend_30d,
            "spend_90d": self.spend_90d,
            "avg_basket_value": self.avg_basket_value,
            "offers_received_90d": self.offers_received_90d,
            "offers_received_total": self.offers_received_total,
            "offer_responded": self.offer_responded,
            "recommended_offer": self.recommended_offer,
            "customer_returned": self.customer_returned,
            "churn": self.churn,
            "churn_30d": self.churn_30d,
            "churn_90d": self.churn_90d,
            "churn_probability": round(self.churn_probability, 2)
            if self.churn_probability is not None
            else None,
            "risk_level": self.risk_level,
            "customer_value": round(self.customer_value, 2)
            if self.customer_value is not None
            else None,
            "priority_score": round(self.priority_score, 2)
            if self.priority_score is not None
            else None,
            "top_category": self.top_category,
            "age_band": self.age_band,
            "income_band": self.income_band,
            "household_size": self.household_size,
            "imported_at": iso_or_none(self.imported_at),
            "updated_at": iso_or_none(self.updated_at),
        }


class Campaign(Base):
    __tablename__ = "campaigns"

    campaign_id = Column(String(64), primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    start_date = Column(String(32), nullable=True)
    end_date = Column(String(32), nullable=True)
    target_segment = Column(String(120), nullable=False, default="High Risk")
    offer_type = Column(String(150), nullable=False, default="Personalized discount offer")
    status = Column(String(32), nullable=False, default="Draft", index=True)
    targeted_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    offers = relationship("RetentionOffer", back_populates="campaign")

    def to_dict(self, include_stats=False):
        data = {
            "campaign_id": self.campaign_id,
            "name": self.name,
            "description": self.description or "",
            "start_date": self.start_date,
            "end_date": self.end_date,
            "target_segment": self.target_segment,
            "offer_type": self.offer_type,
            "status": self.status,
            "targeted_count": self.targeted_count or 0,
            "created_at": iso_or_none(self.created_at),
            "updated_at": iso_or_none(self.updated_at),
        }
        if include_stats:
            offers = list(self.offers or [])
            total = len(offers)
            sent = sum(1 for o in offers if o.offer_status in ("Sent", "Viewed", "Accepted", "Rejected", "Expired"))
            accepted = sum(1 for o in offers if o.offer_status == "Accepted")
            rejected = sum(1 for o in offers if o.offer_status == "Rejected")
            pending = sum(1 for o in offers if o.offer_status in ("Draft", "Sent", "Viewed"))
            returned = sum(1 for o in offers if o.customer_returned is True)
            decided = accepted + rejected
            data["offers_total"] = total
            data["offers_sent"] = sent
            data["offers_accepted"] = accepted
            data["offers_rejected"] = rejected
            data["offers_pending"] = pending
            data["customers_returned"] = returned
            data["acceptance_rate"] = round((accepted / decided) * 100, 2) if decided > 0 else 0.0
        return data


class RetentionOffer(Base):
    __tablename__ = "retention_offers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    offer_id = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    offer_type = Column(String(150), nullable=False, index=True)
    offer_description = Column(Text, nullable=True)
    campaign_id = Column(String(64), ForeignKey("campaigns.campaign_id"), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    sent_at = Column(DateTime(timezone=True), nullable=True)
    expiry_date = Column(String(32), nullable=True)
    churn_risk_at_offer = Column(Float, nullable=True)
    offer_status = Column(String(32), nullable=False, default="Draft", index=True)
    customer_response = Column(String(200), nullable=True)
    response_date = Column(DateTime(timezone=True), nullable=True)
    customer_returned = Column(Boolean, nullable=True)
    notes = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    customer = relationship("Customer", back_populates="offers")
    campaign = relationship("Campaign", back_populates="offers")

    def to_dict(self):
        return {
            "id": self.id,
            "offer_id": self.offer_id,
            "customer_id": self.customer_id,
            "customer_label": f"Customer #{self.customer_id}",
            "offer_type": self.offer_type,
            "offer_description": self.offer_description or "",
            "campaign_id": self.campaign_id,
            "campaign_name": self.campaign.name if self.campaign else None,
            "created_at": iso_or_none(self.created_at),
            "sent_at": iso_or_none(self.sent_at),
            "expiry_date": self.expiry_date,
            "churn_risk_at_offer": round(self.churn_risk_at_offer, 2)
            if self.churn_risk_at_offer is not None
            else None,
            "offer_status": self.offer_status,
            "customer_response": self.customer_response or "",
            "response_date": iso_or_none(self.response_date),
            "customer_returned": self.customer_returned,
            "notes": self.notes or "",
            "updated_at": iso_or_none(self.updated_at),
        }


class CustomerTimeline(Base):
    __tablename__ = "customer_timeline"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(Integer, ForeignKey("customers.customer_id"), nullable=False, index=True)
    event_type = Column(String(64), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    customer = relationship("Customer", back_populates="timeline_events")

    def to_dict(self):
        metadata = None
        if self.metadata_json:
            try:
                metadata = json.loads(self.metadata_json)
            except ValueError:
                metadata = {"raw": self.metadata_json}
        return {
            "event_id": self.event_id,
            "customer_id": self.customer_id,
            "event_type": self.event_type,
            "title": self.title,
            "description": self.description or "",
            "metadata": metadata,
            "created_at": iso_or_none(self.created_at),
        }


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(Integer, ForeignKey("customers.customer_id"), nullable=True, index=True)
    model_name = Column(String(120), nullable=False)
    churn_probability = Column(Float, nullable=False)
    prediction = Column(Integer, nullable=False)
    risk_level = Column(String(20), nullable=False)
    recommended_offer = Column(String(255), nullable=False)
    input_source = Column(String(32), nullable=False, default="customer")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    customer = relationship("Customer", back_populates="predictions")

    def to_dict(self):
        return {
            "prediction_id": self.prediction_id,
            "customer_id": self.customer_id,
            "model_name": self.model_name,
            "churn_probability": round(self.churn_probability, 2),
            "prediction": self.prediction,
            "risk_level": self.risk_level,
            "recommended_offer": self.recommended_offer,
            "input_source": self.input_source,
            "created_at": iso_or_none(self.created_at),
        }


def init_db():
    Base.metadata.create_all(bind=engine)
