"""Pydantic request/response contracts for the churn API.

Validation policy
  * Unknown/extra fields          -> 422 (extra="forbid": catches typos)
  * Wrong types / negative values -> 422
  * Physically impossible values  -> 422 (e.g. tenure > 1200 months)
  * Missing numeric value (null)  -> accepted, imputed, flagged in `warnings`
  * Unseen category string        -> accepted, encoded as all-zeros, flagged
  * Value outside training range  -> accepted, flagged in `warnings`
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Cat = Field(min_length=1, max_length=64)


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True,
                              json_schema_extra={"example": {
                                  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0,
                                  "Partner": "Yes", "Dependents": "No", "tenure": 1,
                                  "PhoneService": "No", "MultipleLines": "No phone service",
                                  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
                                  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
                                  "StreamingMovies": "No", "Contract": "Month-to-month",
                                  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
                                  "MonthlyCharges": 29.85, "TotalCharges": 29.85}})

    customerID: Optional[str] = Field(default=None, max_length=64, coerce_numbers_to_str=True)
    gender: str = Cat
    SeniorCitizen: Literal[0, 1]
    Partner: str = Cat
    Dependents: str = Cat
    tenure: Optional[int] = Field(default=None, ge=0, le=1200, description="months")
    PhoneService: str = Cat
    MultipleLines: str = Cat
    InternetService: str = Cat
    OnlineSecurity: str = Cat
    OnlineBackup: str = Cat
    DeviceProtection: str = Cat
    TechSupport: str = Cat
    StreamingTV: str = Cat
    StreamingMovies: str = Cat
    Contract: str = Cat
    PaperlessBilling: str = Cat
    PaymentMethod: str = Cat
    MonthlyCharges: Optional[float] = Field(default=None, ge=0, le=10_000, allow_inf_nan=False)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=1_000_000, allow_inf_nan=False)

    @model_validator(mode="after")
    def total_consistent(self):
        # Total charges cannot be far above what tenure x monthly allows.
        if None not in (self.tenure, self.MonthlyCharges, self.TotalCharges):
            cap = max(self.tenure, 1) * self.MonthlyCharges * 2 + 100
            if self.TotalCharges > cap:
                raise ValueError("TotalCharges inconsistent with tenure x MonthlyCharges")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customerID: Optional[str]
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: bool
    threshold: float
    scorer: Literal["model", "fallback_heuristic"]
    model_version: str
    warnings: list[str] = []


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    uptime_s: float
    requests_served: int
    fallback_count: int


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    details: list = []
