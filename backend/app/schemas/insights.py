"""
Pydantic schemas for Module 09 — Research Insights (/api/insights).

Currently implements the read-only full-dataset sensor diagnostics endpoint:
  GET /api/insights/dataset-profile

Scientific guarantees:
- Diagnostics cover ALL assigned sensor columns (including zero-variance,
  near-constant, and NaN/Inf-containing channels — never silently dropped).
- Metadata columns (sample_id, category, ignored) never enter numeric sensor
  statistics or Pearson correlations.
- Correlation matrices use the full dataset (not paginated previews) and
  report pairwise linear associations only — never causal claims.
- Undefined/non-finite statistics and zero-mean CVs return null instead of
  NaN, Infinity, or fabricated zero values.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

InputType = Literal["raw_dataset", "processed_dataset"]


class DatasetProfileMetadata(BaseModel):
    """Dataset identity, provenance, dimensions, and category summary."""

    input_type:            InputType
    input_id:              str
    source_dataset_id:     str
    dataset_name:          str
    measurement_type:      str | None     = None
    source_attribution:    str | None     = None
    preprocessing_summary: str | None     = None
    scaler_type:           str | None     = None
    sample_count:          int
    sensor_feature_count:  int
    sensor_columns:        list[str]
    category_column:       str | None     = None
    sample_id_column:      str | None     = None
    category_counts:       dict[str, int] = Field(default_factory=dict)
    column_units:          dict[str, str] = Field(default_factory=dict)


class SensorChannelDiagnostics(BaseModel):
    """Full-dataset descriptive & variability diagnostics for one sensor channel."""

    column:           str
    unit:             str | None   = None
    valid_count:      int
    missing_count:    int
    invalid_count:    int
    unique_count:     int
    mean:             float | None = None
    std:              float | None = None   # sample std (ddof=1)
    variance:         float | None = None   # sample variance (ddof=1)
    min:              float | None = None
    q1:               float | None = None
    median:           float | None = None
    q3:               float | None = None
    max:              float | None = None
    iqr:              float | None = None
    range:            float | None = None
    skewness:         float | None = None
    kurtosis:         float | None = None   # Fisher excess kurtosis
    cv:               float | None = None   # std / abs(mean); null if mean ~ 0
    is_zero_variance: bool         = False
    is_near_constant: bool         = False


class HighCorrelationPair(BaseModel):
    """Sensor pair whose pairwise linear correlation meets |r| >= threshold."""

    sensor_a:          str
    sensor_b:          str
    correlation:       float
    abs_correlation:   float
    observation_count: int


class CorrelationDiagnostics(BaseModel):
    """Full-dataset pairwise Pearson linear correlation diagnostics."""

    sensor_columns:         list[str]
    threshold:              float
    method:                 Literal["pearson"] = "pearson"
    association_note:       str = (
        "Pairwise Pearson correlation measures linear statistical association "
        "between numeric sensor channels only. High correlation indicates "
        "redundant linear co-variation and does not imply causal or biological "
        "relationships."
    )
    matrix:                 list[list[float | None]]
    observation_counts:     list[list[int]]
    high_correlation_pairs: list[HighCorrelationPair] = Field(default_factory=list)


class ColumnQualityDiagnostic(BaseModel):
    """Per-channel missingness, invalid-value, and uniqueness summary."""

    column:           str
    missing_count:    int
    missing_pct:      float
    invalid_count:    int
    invalid_pct:      float
    unique_count:     int
    is_zero_variance: bool = False
    is_near_constant: bool = False
    iqr_outlier_count:    int = 0
    zscore_outlier_count: int = 0


class DatasetQualityDiagnostics(BaseModel):
    """Dataset-wide missing, invalid, duplicate, constant, and outlier flags."""

    total_missing:            int
    total_invalid:            int
    duplicate_rows:           int
    duplicate_row_sample_ids: list[str]                 = Field(default_factory=list)
    duplicate_id_count:       int                       = 0
    duplicate_ids:            list[str]                 = Field(default_factory=list)
    zero_variance_channels:   list[str]                 = Field(default_factory=list)
    near_constant_channels:   list[str]                 = Field(default_factory=list)
    columns:                  list[ColumnQualityDiagnostic] = Field(default_factory=list)


class DatasetProfileResponse(BaseModel):
    """Complete read-only research profile for a raw or processed dataset."""

    std_convention: str = "sample (ddof=1)"
    metadata:       DatasetProfileMetadata
    sensors:        list[SensorChannelDiagnostics]
    correlations:   CorrelationDiagnostics
    quality:        DatasetQualityDiagnostics
    warnings:       list[str] = Field(default_factory=list)
