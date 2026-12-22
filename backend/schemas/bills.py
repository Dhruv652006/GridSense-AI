"""Pydantic v2 schemas for AI Electricity Bill Scanner, review, confirmation & billing analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


FieldVerificationStatus = Literal[
    "extracted",
    "missing",
    "low_confidence",
    "invalid",
    "corrected",
    "confirmed",
]

BillProcessingStatus = Literal[
    "Uploaded",
    "Processing",
    "Extraction complete",
    "Needs correction",
    "Awaiting confirmation",
    "Confirmed",
    "Failed",
]

DataQualityLabel = Literal["Complete", "Partially complete", "Needs attention"]


class ExtractedField(BaseModel):
    """Single extracted field carrying value, source evidence, confidence & verification status."""

    value: Optional[Union[str, float, int]] = None
    evidence: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verification_status: FieldVerificationStatus = "missing"


class ProviderInfo(BaseModel):
    electricity_provider: ExtractedField = Field(default_factory=ExtractedField)
    country: ExtractedField = Field(default_factory=ExtractedField)
    state_region: ExtractedField = Field(default_factory=ExtractedField)
    tariff_category: ExtractedField = Field(default_factory=ExtractedField)
    bill_id_number: ExtractedField = Field(default_factory=ExtractedField)


class MeterInfo(BaseModel):
    meter_number: ExtractedField = Field(default_factory=ExtractedField)
    previous_reading: ExtractedField = Field(default_factory=ExtractedField)
    current_reading: ExtractedField = Field(default_factory=ExtractedField)
    reading_dates: ExtractedField = Field(default_factory=ExtractedField)
    meter_multiplier: ExtractedField = Field(default_factory=ExtractedField)


class EnergyInfo(BaseModel):
    total_kwh: ExtractedField = Field(default_factory=ExtractedField)
    billing_start_date: ExtractedField = Field(default_factory=ExtractedField)
    billing_end_date: ExtractedField = Field(default_factory=ExtractedField)
    billing_days: ExtractedField = Field(default_factory=ExtractedField)
    previous_period_kwh: ExtractedField = Field(default_factory=ExtractedField)
    exported_kwh: ExtractedField = Field(default_factory=ExtractedField)


class FinancialInfo(BaseModel):
    currency: ExtractedField = Field(default_factory=ExtractedField)
    total_bill_amount: ExtractedField = Field(default_factory=ExtractedField)
    energy_charges: ExtractedField = Field(default_factory=ExtractedField)
    fixed_charges: ExtractedField = Field(default_factory=ExtractedField)
    taxes: ExtractedField = Field(default_factory=ExtractedField)
    additional_charges: ExtractedField = Field(default_factory=ExtractedField)
    payment_due_date: ExtractedField = Field(default_factory=ExtractedField)


class ExtractedBillPayload(BaseModel):
    """Complete structured bill payload validated by Pydantic v2."""

    provider: ProviderInfo = Field(default_factory=ProviderInfo)
    meter: MeterInfo = Field(default_factory=MeterInfo)
    energy: EnergyInfo = Field(default_factory=EnergyInfo)
    financial: FinancialInfo = Field(default_factory=FinancialInfo)


class BillReviewRequest(BaseModel):
    """User corrections submitted during review before confirmation."""

    electricity_provider: Optional[str] = Field(default=None, max_length=160)
    country: Optional[str] = Field(default=None, max_length=100)
    state_region: Optional[str] = Field(default=None, max_length=120)
    tariff_category: Optional[str] = Field(default=None, max_length=120)
    bill_id_number: Optional[str] = Field(default=None, max_length=120)

    meter_number: Optional[str] = Field(default=None, max_length=120)
    previous_reading: Optional[float] = Field(default=None, ge=0.0)
    current_reading: Optional[float] = Field(default=None, ge=0.0)
    reading_dates: Optional[str] = Field(default=None, max_length=120)
    meter_multiplier: Optional[float] = Field(default=None, gt=0.0)

    total_kwh: Optional[float] = Field(default=None, ge=0.0)
    billing_start_date: Optional[str] = Field(default=None, max_length=32)
    billing_end_date: Optional[str] = Field(default=None, max_length=32)
    billing_days: Optional[int] = Field(default=None, ge=1, le=400)
    previous_period_kwh: Optional[float] = Field(default=None, ge=0.0)
    exported_kwh: Optional[float] = Field(default=None, ge=0.0)

    currency: Optional[str] = Field(default=None, max_length=16)
    total_bill_amount: Optional[float] = Field(default=None, ge=0.0)
    energy_charges: Optional[float] = Field(default=None, ge=0.0)
    fixed_charges: Optional[float] = Field(default=None, ge=0.0)
    taxes: Optional[float] = Field(default=None, ge=0.0)
    additional_charges: Optional[float] = Field(default=None, ge=0.0)
    payment_due_date: Optional[str] = Field(default=None, max_length=32)

    @field_validator(
        "electricity_provider",
        "country",
        "state_region",
        "tariff_category",
        "bill_id_number",
        "meter_number",
        "reading_dates",
        "billing_start_date",
        "billing_end_date",
        "currency",
        "payment_due_date",
        mode="before",
    )
    @classmethod
    def _strip_empty(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s if s else None


class BillConfirmRequest(BaseModel):
    """Confirmation payload requiring explicit user sign-off."""

    confirm_accurate: bool = True
    note: Optional[str] = Field(default=None, max_length=500)


class BillUploadResponse(BaseModel):
    bill_id: int
    job_id: Optional[str] = None
    status: str
    is_duplicate: bool = False
    duplicate_of_id: Optional[int] = None
    duplicate_warning: Optional[str] = None
    message: str


class BillStatusResponse(BaseModel):
    bill_id: int
    job_id: Optional[str] = None
    status: str
    progress_pct: int = 0
    stage: str = "Queued"
    data_quality: str = "Needs attention"
    is_duplicate: bool = False
    duplicate_of_id: Optional[int] = None
    error_message: Optional[str] = None
    updated_at: datetime


class BillExtractionResponse(BaseModel):
    bill_id: int
    original_filename: str
    mime_type: str
    status: str
    data_quality: str
    overall_confidence: float
    is_duplicate: bool
    duplicate_of_id: Optional[int] = None
    duplicate_warning: Optional[str] = None
    ocr_engine: Optional[str] = None
    ai_engine: Optional[str] = None
    preprocessing_info: Dict[str, Any] = Field(default_factory=dict)
    masked_ocr_preview: str = ""
    extracted: ExtractedBillPayload
    validation_warnings: List[str] = Field(default_factory=list)
    owner_username: str
    submitted_at: datetime
    confirmed_at: Optional[datetime] = None


class BillHistoryItem(BaseModel):
    bill_id: int
    user_id: int
    owner_username: str
    original_filename: str
    provider_name: Optional[str] = None
    country: Optional[str] = None
    billing_start_date: Optional[str] = None
    billing_end_date: Optional[str] = None
    total_kwh: Optional[float] = None
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    status: str
    data_quality: str
    is_duplicate: bool
    submitted_at: datetime
    confirmed_at: Optional[datetime] = None


class BillHistoryResponse(BaseModel):
    items: List[BillHistoryItem]
    total: int


class BillProviderConfigOut(BaseModel):
    id: int
    provider_code: str
    display_name: str
    country: str
    state_region: Optional[str] = None
    default_currency: str
    priority_order: int
    is_enabled: bool


class BillSettingsUpdateRequest(BaseModel):
    retention_days: int = Field(default=365, ge=7, le=3650)
    max_file_mb: int = Field(default=10, ge=1, le=25)
    enable_bescom_priority: bool = True


class TariffSlab(BaseModel):
    upto_kwh: Optional[float] = Field(default=None, gt=0)
    rate_per_kwh: float = Field(ge=0)


class ProviderTariffOut(BaseModel):
    provider_code: str
    display_name: str
    tariff_category: str
    country: str
    state_region: Optional[str] = None
    currency: str
    slab_rates: List[TariffSlab] = Field(default_factory=list)
    fixed_charge: float
    tax_pct: float
    priority_order: int
    source_note: str
    updated_at: Optional[datetime] = None


class ProviderTariffUpdateRequest(BaseModel):
    tariff_category: Optional[str] = Field(default=None, max_length=120)
    slab_rates: List[TariffSlab] = Field(min_length=1)
    fixed_charge: float = Field(default=0.0, ge=0.0, le=1000000.0)
    tax_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    source_note: Optional[str] = Field(default=None, max_length=255)


class BillPredictionRequest(BaseModel):
    provider_code: Optional[str] = None
    dataset_id: Optional[int] = None
    billing_days: int = Field(default=30, ge=7, le=90)
    use_verified_bill_tariff_if_available: bool = True


class BillPredictionFactor(BaseModel):
    factor: str
    impact: str
    explanation: str


class BillComparisonItem(BaseModel):
    label: str
    period_label: str
    provider: str
    is_predicted: bool
    kind: str
    kwh: Optional[float] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    billing_days: Optional[int] = None
    data_source: str


class RecommendationSavingsEstimate(BaseModel):
    available: bool
    optimization_run_id: Optional[int] = None
    estimated_kwh_saved: Optional[float] = None
    estimated_cost_saved: Optional[float] = None
    predicted_bill_after_savings: Optional[float] = None
    savings_pct: Optional[float] = None
    currency: Optional[str] = None
    actions: List[Dict[str, Any]] = Field(default_factory=list)
    note: str


class BillPredictionResponse(BaseModel):
    status: str  # "ready", "partial_no_tariff", "insufficient_data"
    provider_code: str
    provider_name: str
    tariff_category: Optional[str] = None
    tariff_available: bool
    tariff_source: Optional[str] = None
    currency: Optional[str] = None
    billing_days: int
    consumption_source: str
    verified_bills_used: int = 0
    historical_dataset_used: Optional[str] = None
    predicted_kwh: Optional[float] = None
    predicted_kwh_low: Optional[float] = None
    predicted_kwh_high: Optional[float] = None
    predicted_energy_charges: Optional[float] = None
    predicted_fixed_charges: Optional[float] = None
    predicted_taxes: Optional[float] = None
    predicted_total_amount: Optional[float] = None
    previous_actual_kwh: Optional[float] = None
    previous_actual_amount: Optional[float] = None
    delta_kwh: Optional[float] = None
    delta_amount: Optional[float] = None
    delta_pct: Optional[float] = None
    comparison_rows: List[BillComparisonItem] = Field(default_factory=list)
    monthly_expenditure_trend: List[BillComparisonItem] = Field(default_factory=list)
    recommendation_savings: RecommendationSavingsEstimate
    factors: List[BillPredictionFactor] = Field(default_factory=list)
    separation_notice: str
    warnings: List[str] = Field(default_factory=list)
