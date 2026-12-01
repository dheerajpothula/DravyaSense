"""
Pydantic schemas for Module 07 — Category Separation Analysis (/api/evaluation).

Scientific guarantees:
- Clustering runs strictly on the numerical sensor feature matrix provided by
  feature_loader (never sample_id or botanical category labels).
- Internal clustering metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
  are computed in the original numerical sensor feature space, never on t-SNE
  coordinates.
- Known-category metrics and contingency agreement indices are clearly marked
  as label-assisted / post-hoc descriptive evaluations, never supervised
  classification predictions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

InputType            = Literal["raw_dataset", "processed_dataset"]
ClusteringAlgorithm  = Literal["kmeans", "agglomerative", "dbscan"]
AgglomerativeLinkage = Literal["ward", "complete", "average", "single"]
DistanceMetric       = Literal["euclidean", "manhattan", "cosine"]


class EvaluationRunRequest(BaseModel):
    """Request body for POST /api/evaluation/run and POST /api/evaluation/save."""

    input_type:      InputType
    input_id:        str
    feature_columns: list[str] | None = None
    experiment_name: str | None = None

    algorithm: ClusteringAlgorithm = "kmeans"

    # K-Means & Agglomerative parameters
    n_clusters:   int = Field(default=2, ge=2)
    random_state: int = Field(default=42, ge=0)
    n_init:       int = Field(default=10, ge=1, le=100)

    # Agglomerative & DBSCAN parameters
    linkage: AgglomerativeLinkage = "ward"
    metric:  DistanceMetric       = "euclidean"

    # DBSCAN parameters
    eps:         float = Field(default=0.5, gt=0.0)
    min_samples: int   = Field(default=5, ge=1)

    # Optional compatible embedding attachment (never recomputed on parameter change)
    pca_experiment_id:             str | None = None
    tsne_experiment_id:            str | None = None
    include_compatible_embeddings: bool       = True

    @model_validator(mode="after")
    def validate_algorithm_constraints(self) -> "EvaluationRunRequest":
        if self.algorithm == "agglomerative" and self.linkage == "ward" and self.metric != "euclidean":
            raise ValueError(
                "Agglomerative Clustering with 'ward' linkage requires 'euclidean' metric."
            )
        return self


class InternalClusteringMetrics(BaseModel):
    """Internal cluster validity metrics computed in sensor feature space."""

    valid:                   bool
    distance_metric:         str
    evaluated_sample_count:  int
    excluded_noise_count:    int
    silhouette_score:        float | None = None
    davies_bouldin_index:    float | None = None
    calinski_harabasz_index: float | None = None
    note:                    str | None   = None


class CategorySeparationMetrics(BaseModel):
    """
    Label-assisted evaluation of known botanical categories in the numerical
    sensor feature space.  Separate from unsupervised clustering.
    """

    available:               bool
    evaluation_type:         Literal["label_assisted_post_hoc"] = "label_assisted_post_hoc"
    category_column:         str | None
    n_categories:            int
    category_counts:         dict[str, int]
    valid:                   bool
    silhouette_score:        float | None = None
    davies_bouldin_index:    float | None = None
    calinski_harabasz_index: float | None = None
    note:                    str | None   = None


class ContingencyAgreementResult(BaseModel):
    """
    Post-hoc descriptive comparison between discovered unsupervised clusters
    and known botanical categories.  Not a supervised classification metric.
    """

    available:              bool
    evaluation_type:        Literal["post_hoc_descriptive_agreement"] = "post_hoc_descriptive_agreement"
    cluster_names:          list[str]
    category_names:         list[str]
    matrix:                 list[list[int]]   # rows=clusters, cols=categories
    adjusted_rand_index:    float | None = None
    normalized_mutual_info: float | None = None
    v_measure:              float | None = None
    homogeneity:            float | None = None
    completeness:           float | None = None
    note:                   str | None   = None


class PcaEmbeddingAttachment(BaseModel):
    """Compatible saved PCA 2D coordinates aligned by sample_id (never fabricated)."""

    available:                bool
    experiment_id:            str | None         = None
    experiment_name:          str | None         = None
    n_components:             int | None         = None
    explained_variance_ratio: list[float]        = Field(default_factory=list)
    sample_ids:               list[str]          = Field(default_factory=list)
    coordinates_2d:           list[list[float]]  = Field(default_factory=list)
    reason:                   str | None         = None


class TsneEmbeddingAttachment(BaseModel):
    """Compatible saved t-SNE 2D coordinates aligned by sample_id (never fabricated)."""

    available:       bool
    experiment_id:   str | None        = None
    experiment_name: str | None        = None
    perplexity:      float | None      = None
    learning_rate:   float | None      = None
    max_iter:        int | None        = None
    random_state:    int | None        = None
    sample_ids:      list[str]         = Field(default_factory=list)
    coordinates_2d:  list[list[float]] = Field(default_factory=list)
    reason:          str | None        = None


class EvaluationEmbeddings(BaseModel):
    """Visualization attachments for Phase 7B scatter plots."""

    pca:  PcaEmbeddingAttachment
    tsne: TsneEmbeddingAttachment


class EvaluationResult(BaseModel):
    """Full Category Separation & Clustering evaluation result."""

    experiment_id:   str | None
    experiment_name: str | None

    # Provenance
    input_type:            InputType
    input_id:              str
    source_dataset_id:     str | None
    source_filename:       str
    preprocessing_summary: str | None
    preprocessing_config:  dict[str, Any] | None

    # Feature matrix description
    n_samples:       int
    n_features:      int
    feature_columns: list[str]

    # Metadata (never entered clustering)
    sample_ids:      list[str]
    category_labels: list[str]
    category_column: str | None

    # Algorithm & clustering outputs
    algorithm:        ClusteringAlgorithm
    algorithm_params: dict[str, Any]
    cluster_labels:   list[int]
    n_clusters_found: int
    n_noise_samples:  int
    noise_percentage: float
    cluster_counts:   dict[str, int]

    # Metrics & evaluations
    internal_metrics:     InternalClusteringMetrics
    category_evaluation:  CategorySeparationMetrics
    contingency_analysis: ContingencyAgreementResult

    # Visualization coordinates (compatible saved embeddings only)
    embeddings: EvaluationEmbeddings

    # Reproducibility & diagnostics
    warnings:        list[str]
    sklearn_version: str
    created_at:      datetime | None


class EvaluationExperimentSummary(BaseModel):
    """Lightweight listing item for saved evaluation experiments."""
    model_config = ConfigDict(from_attributes=True)

    id:               str
    experiment_name:  str | None
    input_type:       str
    input_id:         str
    source_filename:  str
    n_samples:        int
    n_features:       int
    algorithm:        str
    n_clusters_found: int
    n_noise_samples:  int
    sklearn_version:  str
    created_at:       datetime


class DeleteEvaluationResponse(BaseModel):
    deleted_id: str
    message:    str
