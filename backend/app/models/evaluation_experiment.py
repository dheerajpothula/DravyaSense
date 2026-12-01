"""
EvaluationExperiment ORM model (Module 07 — Category Separation Analysis).

Stores unsupervised clustering results, internal cluster validity metrics,
label-assisted botanical category evaluation, post-hoc cluster-category
agreement indices, and compatible PCA/t-SNE embedding references as readable
JSON text.

No sklearn estimator objects are ever pickled.
Source datasets and historical PCA/t-SNE experiments are never modified.
"""
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class EvaluationExperiment(Base):
    __tablename__ = "evaluation_experiments"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )

    # ── Optional user-supplied label ───────────────────────────
    experiment_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # ── Input & source identity ────────────────────────────────
    # input_type: "raw_dataset" | "processed_dataset"
    input_type:            Mapped[str]        = mapped_column(String(32),  nullable=False)
    input_id:              Mapped[str]        = mapped_column(String(36),  nullable=False)
    source_dataset_id:     Mapped[str | None] = mapped_column(String(36),  nullable=True)
    source_filename:       Mapped[str]        = mapped_column(String(255), nullable=False)
    preprocessing_summary: Mapped[str | None] = mapped_column(Text,        nullable=True)
    preprocessing_config:  Mapped[str | None] = mapped_column(Text,        nullable=True)

    # ── Feature matrix description ─────────────────────────────
    n_samples:       Mapped[int] = mapped_column(Integer, nullable=False)
    n_features:      Mapped[int] = mapped_column(Integer, nullable=False)
    feature_columns: Mapped[str] = mapped_column(Text,    nullable=False)  # JSON list

    # ── Metadata arrays (never entered clustering) ─────────────
    sample_ids:      Mapped[str]        = mapped_column(Text,       nullable=False)  # JSON list
    category_labels: Mapped[str]        = mapped_column(Text,       nullable=False)  # JSON list
    category_column: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # ── Clustering algorithm & parameters ──────────────────────
    algorithm:        Mapped[str] = mapped_column(String(32), nullable=False)
    algorithm_params: Mapped[str] = mapped_column(Text,       nullable=False)  # JSON object

    # ── Clustering results ─────────────────────────────────────
    cluster_labels:   Mapped[str] = mapped_column(Text,    nullable=False)  # JSON list[int]
    n_clusters_found: Mapped[int] = mapped_column(Integer, nullable=False)
    n_noise_samples:  Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # ── Evaluation metrics & post-hoc comparison (JSON) ────────
    internal_metrics:     Mapped[str] = mapped_column(Text, nullable=False)  # JSON object
    category_evaluation:  Mapped[str] = mapped_column(Text, nullable=False)  # JSON object
    contingency_analysis: Mapped[str] = mapped_column(Text, nullable=False)  # JSON object

    # ── Compatible embedding references / coordinates (JSON) ───
    pca_experiment_id:  Mapped[str | None] = mapped_column(String(36), nullable=True)
    tsne_experiment_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    embedding_data:     Mapped[str]        = mapped_column(Text,       nullable=False)  # JSON object

    # ── Diagnostics & reproducibility ──────────────────────────
    warnings:        Mapped[str]      = mapped_column(Text,       nullable=False, default="[]")
    sklearn_version: Mapped[str]      = mapped_column(String(32), nullable=False)
    created_at:      Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return (
            f"<EvaluationExperiment id={self.id!r} "
            f"algo={self.algorithm!r} clusters={self.n_clusters_found}>"
        )
