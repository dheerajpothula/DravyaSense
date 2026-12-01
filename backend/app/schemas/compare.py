"""
Pydantic schemas for Module 06 — PCA vs t-SNE Comparison Snapshot API.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.pca import PcaResult
from app.schemas.tsne import TsneResult

InputType = Literal["raw_dataset", "processed_dataset"]


class CompareSnapshotCreateRequest(BaseModel):
    """
    Request body to persist a comparison snapshot.

    Can either reference already-saved `pca_experiment_id` and
    `tsne_experiment_id` records, or supply the comparison parameters so the
    backend creates and links completed PcaExperiment + TsneExperiment records
    atomically after verifying sample alignment.
    """
    snapshot_name: str = Field(..., min_length=1, max_length=255)

    input_type:      InputType
    input_id:        str
    feature_columns: list[str] | None = None

    # Optional pre-saved experiment references
    pca_experiment_id:  str | None = None
    tsne_experiment_id: str | None = None

    # PCA parameters (used when creating PCA experiment)
    pca_n_components: int = Field(default=2, ge=2)

    # t-SNE parameters (used when creating t-SNE experiment)
    tsne_n_components:       int   = Field(default=2, ge=2, le=3)
    tsne_perplexity:         float = Field(default=30.0, gt=0.0)
    tsne_learning_rate:      float | Literal["auto"] = "auto"
    tsne_early_exaggeration: float = Field(default=12.0, gt=0.0)
    tsne_max_iter:           int   = Field(default=1000, ge=250)
    tsne_random_state:       int   = Field(default=42, ge=0)
    tsne_metric:             str   = "euclidean"
    tsne_init:               Literal["pca", "random"] = "pca"

    @field_validator("snapshot_name")
    @classmethod
    def snapshot_name_not_blank(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Comparison name cannot be empty.")
        return trimmed

    @field_validator("tsne_learning_rate")
    @classmethod
    def learning_rate_valid(cls, v: float | str) -> float | str:
        if isinstance(v, str) and v != "auto":
            raise ValueError("tsne_learning_rate must be a positive number or 'auto'.")
        if isinstance(v, (int, float)) and float(v) <= 0:
            raise ValueError("tsne_learning_rate must be positive.")
        return v


class CompareSnapshotSummary(BaseModel):
    """Lightweight listing item for the saved comparisons history panel."""
    model_config = ConfigDict(from_attributes=True)

    id:                    str
    snapshot_name:         str | None
    pca_experiment_id:     str
    tsne_experiment_id:    str
    input_type:            str
    input_id:              str
    source_filename:       str
    preprocessing_summary: str | None
    n_samples:             int
    n_features:            int
    pca_n_components:      int
    tsne_n_components:     int
    tsne_perplexity:       float
    tsne_learning_rate:    float
    tsne_max_iter:         int
    tsne_random_state:     int
    sklearn_version:       str
    created_at:            datetime


class CompareSnapshotDetail(BaseModel):
    """
    Full saved comparison snapshot reconstructed strictly from stored
    PcaExperiment and TsneExperiment records without rerunning either algorithm.
    """
    id:                    str
    snapshot_name:         str | None
    pca_experiment_id:     str
    tsne_experiment_id:    str
    input_type:            InputType
    input_id:              str
    source_dataset_id:     str | None
    source_filename:       str
    preprocessing_summary: str | None
    preprocessing_config:  dict[str, Any] | None
    n_samples:             int
    n_features:            int
    feature_columns:       list[str]
    sample_ids:            list[str]
    sklearn_version:       str
    created_at:            datetime
    pca:                   PcaResult
    tsne:                  TsneResult


class DeleteSnapshotResponse(BaseModel):
    deleted_id: str
    message:    str
