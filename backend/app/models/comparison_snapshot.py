"""
ComparisonSnapshot ORM model.

Maps directly to the existing `comparison_snapshots` SQLite table without
introducing schema changes or migrations.  A snapshot stores auditable
provenance, alignment metadata, and references to persisted PcaExperiment
and TsneExperiment records so saved comparisons can be reopened without
rerunning either algorithm.
"""
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ComparisonSnapshot(Base):
    __tablename__ = "comparison_snapshots"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )

    # ── User-supplied label ────────────────────────────────────
    snapshot_name: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # ── Referenced completed experiments ───────────────────────
    pca_experiment_id:  Mapped[str] = mapped_column(String(36), nullable=False)
    tsne_experiment_id: Mapped[str] = mapped_column(String(36), nullable=False)

    # ── Input reference ────────────────────────────────────────
    # input_type: "raw_dataset" | "processed_dataset"
    input_type:            Mapped[str]        = mapped_column(String(32),  nullable=False)
    input_id:              Mapped[str]        = mapped_column(String(36),  nullable=False)
    source_filename:       Mapped[str]        = mapped_column(String(255), nullable=False)
    preprocessing_summary: Mapped[str | None] = mapped_column(Text,        nullable=True)

    # ── Feature matrix & auditable alignment reference ─────────
    n_samples:       Mapped[int] = mapped_column(Integer, nullable=False)
    n_features:      Mapped[int] = mapped_column(Integer, nullable=False)
    feature_columns: Mapped[str] = mapped_column(Text,    nullable=False)  # JSON list
    sample_ids:      Mapped[str] = mapped_column(Text,    nullable=False)  # JSON list

    # ── PCA summary parameters ─────────────────────────────────
    pca_n_components:             Mapped[int] = mapped_column(Integer, nullable=False)
    pca_explained_variance_ratio: Mapped[str] = mapped_column(Text,    nullable=False)  # JSON list

    # ── t-SNE summary parameters ───────────────────────────────
    tsne_n_components:  Mapped[int]   = mapped_column(Integer,    nullable=False)
    tsne_perplexity:    Mapped[float] = mapped_column(Float,      nullable=False)
    tsne_learning_rate: Mapped[float] = mapped_column(Float,      nullable=False)
    tsne_max_iter:      Mapped[int]   = mapped_column(Integer,    nullable=False)
    tsne_random_state:  Mapped[int]   = mapped_column(Integer,    nullable=False)
    tsne_metric:        Mapped[str]   = mapped_column(String(64), nullable=False)
    tsne_init:          Mapped[str]   = mapped_column(String(32), nullable=False)

    # ── Reproducibility & timestamp ────────────────────────────
    sklearn_version: Mapped[str]      = mapped_column(String(32), nullable=False)
    created_at:      Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return (
            f"<ComparisonSnapshot id={self.id!r} name={self.snapshot_name!r} "
            f"pca={self.pca_experiment_id[:8]} tsne={self.tsne_experiment_id[:8]}>"
        )
