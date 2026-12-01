"""
Pydantic schemas for Module 08 — Unified Experiment History (/api/history).

Aggregates persisted records from:
  - pca_experiments       (prefix: pca:<uuid>,        Module 04)
  - tsne_experiments      (prefix: tsne:<uuid>,       Module 05)
  - comparison_snapshots  (prefix: comparison:<uuid>, Module 06)
  - evaluation_experiments(prefix: evaluation:<uuid>, Module 07)

No existing table schema is modified and prefixed identifiers never replace raw
UUIDs stored in underlying tables.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ExperimentType = Literal["pca", "tsne", "comparison", "evaluation"]
HistorySortBy  = Literal["created_at", "name", "dataset", "experiment_type"]
SortOrder      = Literal["asc", "desc"]
HistoryStatus  = Literal["complete", "warning", "broken_reference"]
InputType      = Literal["raw_dataset", "processed_dataset"]


class DependencyRef(BaseModel):
    """Reference to a linked upstream or dependent experiment/snapshot."""

    history_id:      str
    experiment_type: ExperimentType
    raw_id:          str
    name:            str | None = None
    available:       bool       = True


class UnifiedHistoryItem(BaseModel):
    """Normalized summary item across PCA, t-SNE, Comparison, and Evaluation."""

    history_id:                str
    raw_id:                    str
    experiment_type:           ExperimentType
    experiment_name:           str | None = None
    display_name:              str
    dataset_id:                str | None = None
    input_type:                InputType
    input_id:                  str
    dataset_name:              str
    dataset_available:         bool       = True
    preprocessing_summary:     str | None = None
    n_samples:                 int
    n_features:                int
    algorithm_or_method:       str
    status:                    HistoryStatus
    summary_metrics:           dict[str, Any]
    source_module:             str
    origin_route:              str
    referenced_experiment_ids: list[str]  = Field(default_factory=list)
    dependents_count:          int        = 0
    dependencies_available:    bool       = True
    sklearn_version:           str
    created_at:                datetime


class UnifiedHistoryListResponse(BaseModel):
    """Paginated normalized history listing response."""

    items:          list[UnifiedHistoryItem]
    total:          int
    page:           int
    page_size:      int
    total_pages:    int
    counts_by_type: dict[ExperimentType, int]
    timezone_note:  str = (
        "SQLite stores created_at as naive UTC (CURRENT_TIMESTAMP). "
        "Naive date/datetime bounds are interpreted as UTC."
    )


class UnifiedHistoryDetail(BaseModel):
    """Full experiment detail payload dispatched by type-prefixed history_id."""

    history_id:                str
    raw_id:                    str
    experiment_type:           ExperimentType
    source_module:             str
    origin_route:              str
    metadata:                  UnifiedHistoryItem
    parameters:                dict[str, Any]
    metrics:                   dict[str, Any]
    warnings:                  list[str]            = Field(default_factory=list)
    dataset_provenance:        dict[str, Any]
    referenced_experiment_ids: list[str]            = Field(default_factory=list)
    dependencies:              list[DependencyRef]  = Field(default_factory=list)
    dependents_count:          int                  = 0
    dependent_snapshots:       list[DependencyRef]  = Field(default_factory=list)
    dependency_status:         Literal["satisfied", "broken_reference", "not_applicable"]
    broken_reason:             str | None           = None
    result:                    dict[str, Any] | None = None


class DeleteHistoryResponse(BaseModel):
    """Response when an unreferenced experiment or snapshot is safely deleted."""

    deleted_history_id:   str
    experiment_type:      ExperimentType
    raw_id:               str
    message:              str
    preserved_references: list[str] = Field(default_factory=list)
