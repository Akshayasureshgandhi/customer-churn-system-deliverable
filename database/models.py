"""
Phase 17: SQLAlchemy models mirroring database/schema.sql.

Connection string is read from the DATABASE_URL environment variable
(see .env.example) -- never hardcoded.
"""
import os

from sqlalchemy import (
    Column, String, Integer, Numeric, Text, TIMESTAMP, BigInteger,
    ForeignKey, create_engine, func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


class Customer(Base):
    __tablename__ = "customers"

    customer_id = Column(String(20), primary_key=True)
    monthlycharges = Column(Numeric(10, 2))
    totalcharges = Column(Numeric(12, 2))
    tenure = Column(Integer)
    contract_type = Column(String(20))
    customer_satisfaction = Column(Numeric(4, 2))
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now())

    predictions = relationship("Prediction", back_populates="customer")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    customer_id = Column(String(20), ForeignKey("customers.customer_id"), nullable=False)
    churn_probability = Column(Numeric(6, 4), nullable=False)
    risk_level = Column(String(10), nullable=False)
    top_risk_factors = Column(JSONB)
    protective_factors = Column(JSONB)
    revenue_at_risk = Column(Numeric(12, 2))
    recommended_action = Column(Text)
    model_name = Column(String(50))
    model_version = Column(String(20))
    predicted_at = Column(TIMESTAMP(timezone=True), server_default=func.now())

    customer = relationship("Customer", back_populates="predictions")


def get_engine():
    url = os.environ.get(
        "DATABASE_URL", "postgresql://churn_user:changeme@localhost:5432/churn_db"
    )
    return create_engine(url)


def get_session_factory(engine=None):
    engine = engine or get_engine()
    return sessionmaker(bind=engine)


def init_db():
    """Creates tables if they don't already exist. Prefer schema.sql / a
    migration tool (e.g. Alembic) for production use."""
    engine = get_engine()
    Base.metadata.create_all(engine)
