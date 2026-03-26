"""Pydantic models for input validation and response types."""
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


class RiskTier(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Decision(str, Enum):
    AUTO_APPROVE = "AUTO-APPROVE"
    MANUAL_REVIEW = "MANUAL REVIEW"
    AUTO_REJECT = "AUTO-REJECT"


class ApplicationInput(BaseModel):
    """Single loan application input with validation."""
    # Financial
    amt_income_total: float = Field(..., gt=0, le=1e8, description="Annual income")
    amt_credit: float = Field(..., gt=0, le=1e8, description="Credit amount")
    amt_annuity: Optional[float] = Field(None, ge=0, le=1e7, description="Monthly annuity")
    amt_goods_price: Optional[float] = Field(None, ge=0, le=1e8, description="Goods price")

    # External scores (0-1 range, may be missing)
    ext_source_1: Optional[float] = Field(None, ge=0, le=1, description="External score 1")
    ext_source_2: Optional[float] = Field(None, ge=0, le=1, description="External score 2")
    ext_source_3: Optional[float] = Field(None, ge=0, le=1, description="External score 3")

    # Demographics
    days_birth: float = Field(..., le=-6570, ge=-36500, description="Days before application (negative)")
    days_employed: Optional[float] = Field(None, le=0, ge=-36500, description="Days employed (negative)")
    cnt_children: int = Field(0, ge=0, le=20, description="Number of children")

    # Categorical
    code_gender: str = Field(..., pattern="^(M|F)$", description="Gender: M or F")
    name_education_type: str = Field("Secondary / secondary special", description="Education level")
    name_family_status: str = Field("Married", description="Family status")
    flag_own_car: str = Field("N", pattern="^(Y|N)$", description="Owns car: Y or N")
    flag_own_realty: str = Field("Y", pattern="^(Y|N)$", description="Owns property: Y or N")

    # Bureau summary (optional — may not be available)
    bureau_loan_count: Optional[int] = Field(None, ge=0, description="Number of bureau credits")
    bureau_active_count: Optional[int] = Field(None, ge=0, description="Active bureau credits")
    bureau_overdue_count: Optional[int] = Field(None, ge=0, description="Overdue bureau credits")

    # Payment history summary (optional)
    inst_late_ratio: Optional[float] = Field(None, ge=0, le=1, description="Ratio of late installments")
    inst_days_late_mean: Optional[float] = Field(None, description="Average days late on installments")

    @field_validator('code_gender')
    @classmethod
    def validate_gender(cls, v):
        return v.upper()

    @field_validator('flag_own_car', 'flag_own_realty')
    @classmethod
    def validate_flags(cls, v):
        return v.upper()


class BatchInput(BaseModel):
    """Batch prediction input."""
    applications: list[ApplicationInput] = Field(..., min_length=1, max_length=100)


class FactorExplanation(BaseModel):
    """Single SHAP factor in the explanation."""
    feature: str
    impact: float
    direction: str
    value: Optional[float] = None


class PredictionResult(BaseModel):
    """Single prediction response."""
    probability: float
    decision: Decision
    risk_tier: RiskTier
    top_factors: list[FactorExplanation]


class BatchResult(BaseModel):
    """Batch prediction response."""
    predictions: list[PredictionResult]
    summary: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model: str
    n_features: int
    auc_roc: float
