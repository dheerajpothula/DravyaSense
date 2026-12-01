"""
Unified Experiment History service (Module 08 — /api/history).

Design guarantees:
- Read/aggregate from existing `pca_experiments`, `tsne_experiments`,
  `comparison_snapshots`, and `evaluation_experiments` tables without creating
  new tables or modifying existing schemas.
- List queries use explicit column projections to avoid loading large JSON arrays
  (PCA scores/loadings, t-SNE embeddings, Evaluation cluster_labels/embedding_data).
- Canonical type-prefixed IDs (`pca:<uuid>`, `tsne:<uuid>`, `comparison:<uuid>`,
  `evaluation:<uuid>`) prevent cross-table ID collisions at the API boundary.
- Deleting PCA or t-SNE records referenced by any ComparisonSnapshot raises
  DependencyConflictError (mapped to HTTP 409 Conflict) so saved comparisons are
  never silently broken.
- Evaluation references to PCA/t-SNE are soft provenance links (embedding data
  is self-contained inside `evaluation_experiments.embedding_data`) and never
  block deletion of upstream PCA/t-SNE records.
- Never modifies or deletes raw datasets, processed datasets, or CSV files.
"""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, time, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.comparison_snapshot import ComparisonSnapshot
from app.models.dataset import Dataset
from app.models.evaluation_experiment import EvaluationExperiment
from app.models.pca_experiment import PcaExperiment
from app.models.processed_dataset import ProcessedDataset
from app.models.tsne_experiment import TsneExperiment
from app.schemas.history import (
    DeleteHistoryResponse,
    DependencyRef,
    ExperimentType,
    HistorySortBy,
    HistoryStatus,
    SortOrder,
    UnifiedHistoryDetail,
    UnifiedHistoryItem,
    UnifiedHistoryListResponse,
)
from app.services import (
    compare_service,
    evaluation_service,
    pca_service,
    tsne_service,
)

VALID_TYPES: tuple[ExperimentType, ...] = ("pca", "tsne", "comparison", "evaluation")

MODULE_META: dict[ExperimentType, tuple[str, str]] = {
    "pca":        ("Module 04", "/dashboard/pca"),
    "tsne":       ("Module 05", "/dashboard/tsne"),
    "comparison": ("Module 06", "/dashboard/compare"),
    "evaluation": ("Module 07", "/dashboard/evaluation"),
}


class DependencyConflictError(Exception):
    """Raised when deleting an experiment that is referenced by comparison snapshots."""

    def __init__(
        self,
        message: str,
        *,
        history_id: str,
        dependent_snapshots: list[dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.history_id = history_id
        self.dependent_snapshots = dependent_snapshots


# ─────────────────────────────────────────────────────────────────
# Identifier & date helpers
# ─────────────────────────────────────────────────────────────────

def make_history_id(experiment_type: ExperimentType, raw_id: str) -> str:
    return f"{experiment_type}:{raw_id}"


def parse_history_id(history_id: str) -> tuple[ExperimentType, str]:
    """
    Validate and split `<type>:<uuid>`.
    Raises ValueError (HTTP 422) on missing/unsupported prefix or invalid UUID.
    """
    if not isinstance(history_id, str) or ":" not in history_id:
        raise ValueError(
            f"Malformed history_id '{history_id}'. Expected format '<type>:<uuid>' "
            f"where type is one of {', '.join(VALID_TYPES)}."
        )

    prefix, raw_part = history_id.split(":", 1)
    if prefix not in VALID_TYPES:
        raise ValueError(
            f"Unsupported experiment type prefix '{prefix}' in history_id '{history_id}'. "
            f"Must be one of {', '.join(VALID_TYPES)}."
        )

    try:
        parsed_uuid = uuid.UUID(raw_part)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(
            f"Invalid UUID '{raw_part}' in history_id '{history_id}'."
        ) from exc

    normalized_raw = str(parsed_uuid)
    if raw_part.lower() != normalized_raw:
        raise ValueError(
            f"Non-canonical UUID '{raw_part}' in history_id '{history_id}'."
        )

    return prefix, normalized_raw  # type: ignore[return-value]


def _normalize_dt_utc_naive(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _parse_date_bound(raw: str, *, end_of_day: bool) -> datetime:
    """
    Parse ISO-8601 date ('YYYY-MM-DD') or datetime into naive UTC for comparison
    against SQLite's naive UTC `created_at` values.
    """
    txt = raw.strip()
    if not txt:
        raise ValueError("Date filter cannot be empty.")

    # Handle pure calendar dates explicitly
    if len(txt) == 10 and txt[4] == "-" and txt[7] == "-":
        try:
            d = datetime.strptime(txt, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"Invalid calendar date '{raw}'. Use YYYY-MM-DD.") from exc
        t = time(23, 59, 59, 999999) if end_of_day else time(0, 0, 0, 0)
        return datetime.combine(d, t)

    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(txt)
    except ValueError as exc:
        raise ValueError(
            f"Invalid date/datetime filter '{raw}'. Use YYYY-MM-DD or ISO-8601 datetime."
        ) from exc
    return _normalize_dt_utc_naive(parsed)


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return fallback


def _parse_experiment_types_filter(raw_types: list[str] | None) -> set[ExperimentType] | None:
    if not raw_types:
        return None
    selected: set[ExperimentType] = set()
    for token in raw_types:
        for part in token.split(","):
            clean = part.strip().lower()
            if not clean:
                continue
            if clean not in VALID_TYPES:
                raise ValueError(
                    f"Unsupported experiment_type filter '{clean}'. "
                    f"Must be one of {', '.join(VALID_TYPES)}."
                )
            selected.add(clean)  # type: ignore[arg-type]
    return selected or None


# ─────────────────────────────────────────────────────────────────
# Dependency & provenance lookups (lightweight projected queries)
# ─────────────────────────────────────────────────────────────────

async def _load_lookup_context(db: AsyncSession) -> dict[str, Any]:
    raw_ids = set(
        (await db.execute(select(Dataset.id))).scalars().all()
    )
    proc_rows = (
        await db.execute(select(ProcessedDataset.id, ProcessedDataset.source_dataset_id))
    ).all()
    proc_to_source = {pid: sid for pid, sid in proc_rows}

    pca_ids = set(
        (await db.execute(select(PcaExperiment.id))).scalars().all()
    )
    tsne_ids = set(
        (await db.execute(select(TsneExperiment.id))).scalars().all()
    )
    snap_rows = (
        await db.execute(
            select(
                ComparisonSnapshot.id,
                ComparisonSnapshot.snapshot_name,
                ComparisonSnapshot.pca_experiment_id,
                ComparisonSnapshot.tsne_experiment_id,
            )
        )
    ).all()

    pca_dependents: dict[str, list[DependencyRef]] = {}
    tsne_dependents: dict[str, list[DependencyRef]] = {}
    for sid, sname, pid, tid in snap_rows:
        ref = DependencyRef(
            history_id=make_history_id("comparison", sid),
            experiment_type="comparison",
            raw_id=sid,
            name=sname,
            available=True,
        )
        pca_dependents.setdefault(pid, []).append(ref)
        tsne_dependents.setdefault(tid, []).append(ref)

    return {
        "raw_ids":         raw_ids,
        "proc_to_source":  proc_to_source,
        "pca_ids":         pca_ids,
        "tsne_ids":        tsne_ids,
        "pca_dependents":  pca_dependents,
        "tsne_dependents": tsne_dependents,
    }


def _resolve_dataset_provenance(
    input_type: str,
    input_id: str,
    ctx: dict[str, Any],
    explicit_source_dataset_id: str | None = None,
) -> tuple[str | None, bool]:
    if input_type == "raw_dataset":
        available = input_id in ctx["raw_ids"]
        return input_id, available

    proc_to_source: dict[str, str] = ctx["proc_to_source"]
    available = input_id in proc_to_source
    resolved_parent = proc_to_source.get(input_id, explicit_source_dataset_id)
    return resolved_parent, available


# ─────────────────────────────────────────────────────────────────
# Lightweight row builders (no heavy JSON arrays loaded)
# ─────────────────────────────────────────────────────────────────

async def _fetch_pca_items(db: AsyncSession, ctx: dict[str, Any]) -> list[UnifiedHistoryItem]:
    stmt = select(
        PcaExperiment.id,
        PcaExperiment.experiment_name,
        PcaExperiment.input_type,
        PcaExperiment.input_id,
        PcaExperiment.source_filename,
        PcaExperiment.preprocessing_summary,
        PcaExperiment.n_samples,
        PcaExperiment.n_features,
        PcaExperiment.n_components,
        PcaExperiment.explained_variance_ratio,
        PcaExperiment.cumulative_variance_ratio,
        PcaExperiment.warnings,
        PcaExperiment.sklearn_version,
        PcaExperiment.created_at,
    )
    rows = (await db.execute(stmt)).all()
    mod, route = MODULE_META["pca"]
    items: list[UnifiedHistoryItem] = []

    for r in rows:
        evr = _safe_json_loads(r.explained_variance_ratio, [])
        cvr = _safe_json_loads(r.cumulative_variance_ratio, [])
        warnings_list = _safe_json_loads(r.warnings, [])
        pc1 = float(evr[0]) if isinstance(evr, list) and len(evr) > 0 else None
        cum = float(cvr[-1]) if isinstance(cvr, list) and len(cvr) > 0 else (
            float(sum(evr)) if isinstance(evr, list) and len(evr) > 0 else None
        )
        dataset_id, dataset_avail = _resolve_dataset_provenance(r.input_type, r.input_id, ctx)
        deps = ctx["pca_dependents"].get(r.id, [])
        status: HistoryStatus = "warning" if warnings_list else "complete"

        items.append(
            UnifiedHistoryItem(
                history_id=make_history_id("pca", r.id),
                raw_id=r.id,
                experiment_type="pca",
                experiment_name=r.experiment_name,
                display_name=r.experiment_name or r.source_filename,
                dataset_id=dataset_id,
                input_type=r.input_type,
                input_id=r.input_id,
                dataset_name=r.source_filename,
                dataset_available=dataset_avail,
                preprocessing_summary=r.preprocessing_summary,
                n_samples=r.n_samples,
                n_features=r.n_features,
                algorithm_or_method=f"PCA ({r.n_components} components)",
                status=status,
                summary_metrics={
                    "n_components":            r.n_components,
                    "pc1_explained_variance":  pc1,
                    "pc1_explained_pct":       round(pc1 * 100.0, 2) if pc1 is not None else None,
                    "cumulative_variance":     cum,
                    "cumulative_variance_pct": round(cum * 100.0, 2) if cum is not None else None,
                },
                source_module=mod,
                origin_route=route,
                referenced_experiment_ids=[],
                dependents_count=len(deps),
                dependencies_available=True,
                sklearn_version=r.sklearn_version,
                created_at=_normalize_dt_utc_naive(r.created_at),
            )
        )
    return items


async def _fetch_tsne_items(db: AsyncSession, ctx: dict[str, Any]) -> list[UnifiedHistoryItem]:
    stmt = select(
        TsneExperiment.id,
        TsneExperiment.experiment_name,
        TsneExperiment.input_type,
        TsneExperiment.input_id,
        TsneExperiment.source_filename,
        TsneExperiment.preprocessing_summary,
        TsneExperiment.n_samples,
        TsneExperiment.n_features,
        TsneExperiment.n_components,
        TsneExperiment.perplexity,
        TsneExperiment.learning_rate,
        TsneExperiment.max_iter,
        TsneExperiment.random_state,
        TsneExperiment.metric,
        TsneExperiment.init,
        TsneExperiment.warnings,
        TsneExperiment.sklearn_version,
        TsneExperiment.created_at,
    )
    rows = (await db.execute(stmt)).all()
    mod, route = MODULE_META["tsne"]
    items: list[UnifiedHistoryItem] = []

    for r in rows:
        warnings_list = _safe_json_loads(r.warnings, [])
        dataset_id, dataset_avail = _resolve_dataset_provenance(r.input_type, r.input_id, ctx)
        deps = ctx["tsne_dependents"].get(r.id, [])
        status: HistoryStatus = "warning" if warnings_list else "complete"

        items.append(
            UnifiedHistoryItem(
                history_id=make_history_id("tsne", r.id),
                raw_id=r.id,
                experiment_type="tsne",
                experiment_name=r.experiment_name,
                display_name=r.experiment_name or r.source_filename,
                dataset_id=dataset_id,
                input_type=r.input_type,
                input_id=r.input_id,
                dataset_name=r.source_filename,
                dataset_available=dataset_avail,
                preprocessing_summary=r.preprocessing_summary,
                n_samples=r.n_samples,
                n_features=r.n_features,
                algorithm_or_method=f"t-SNE ({r.n_components}D, p={r.perplexity:g})",
                status=status,
                summary_metrics={
                    "n_components":  r.n_components,
                    "perplexity":    r.perplexity,
                    "learning_rate": r.learning_rate,
                    "max_iter":      r.max_iter,
                    "random_state":  r.random_state,
                    "metric":        r.metric,
                    "init":          r.init,
                },
                source_module=mod,
                origin_route=route,
                referenced_experiment_ids=[],
                dependents_count=len(deps),
                dependencies_available=True,
                sklearn_version=r.sklearn_version,
                created_at=_normalize_dt_utc_naive(r.created_at),
            )
        )
    return items


async def _fetch_comparison_items(db: AsyncSession, ctx: dict[str, Any]) -> list[UnifiedHistoryItem]:
    stmt = select(
        ComparisonSnapshot.id,
        ComparisonSnapshot.snapshot_name,
        ComparisonSnapshot.pca_experiment_id,
        ComparisonSnapshot.tsne_experiment_id,
        ComparisonSnapshot.input_type,
        ComparisonSnapshot.input_id,
        ComparisonSnapshot.source_filename,
        ComparisonSnapshot.preprocessing_summary,
        ComparisonSnapshot.n_samples,
        ComparisonSnapshot.n_features,
        ComparisonSnapshot.pca_n_components,
        ComparisonSnapshot.pca_explained_variance_ratio,
        ComparisonSnapshot.tsne_n_components,
        ComparisonSnapshot.tsne_perplexity,
        ComparisonSnapshot.tsne_learning_rate,
        ComparisonSnapshot.tsne_max_iter,
        ComparisonSnapshot.tsne_random_state,
        ComparisonSnapshot.sklearn_version,
        ComparisonSnapshot.created_at,
    )
    rows = (await db.execute(stmt)).all()
    mod, route = MODULE_META["comparison"]
    items: list[UnifiedHistoryItem] = []

    for r in rows:
        evr = _safe_json_loads(r.pca_explained_variance_ratio, [])
        pc1 = float(evr[0]) if isinstance(evr, list) and len(evr) > 0 else None
        cum = float(sum(evr)) if isinstance(evr, list) and len(evr) > 0 else None
        dataset_id, dataset_avail = _resolve_dataset_provenance(r.input_type, r.input_id, ctx)

        pca_ok = r.pca_experiment_id in ctx["pca_ids"]
        tsne_ok = r.tsne_experiment_id in ctx["tsne_ids"]
        deps_ok = pca_ok and tsne_ok
        status: HistoryStatus = "complete" if deps_ok else "broken_reference"

        items.append(
            UnifiedHistoryItem(
                history_id=make_history_id("comparison", r.id),
                raw_id=r.id,
                experiment_type="comparison",
                experiment_name=r.snapshot_name,
                display_name=r.snapshot_name or r.source_filename,
                dataset_id=dataset_id,
                input_type=r.input_type,
                input_id=r.input_id,
                dataset_name=r.source_filename,
                dataset_available=dataset_avail,
                preprocessing_summary=r.preprocessing_summary,
                n_samples=r.n_samples,
                n_features=r.n_features,
                algorithm_or_method=f"PCA ({r.pca_n_components}c) vs t-SNE (p={r.tsne_perplexity:g})",
                status=status,
                summary_metrics={
                    "pca_n_components":        r.pca_n_components,
                    "pca_pc1_explained_pct":   round(pc1 * 100.0, 2) if pc1 is not None else None,
                    "pca_cumulative_pct":      round(cum * 100.0, 2) if cum is not None else None,
                    "tsne_n_components":       r.tsne_n_components,
                    "tsne_perplexity":         r.tsne_perplexity,
                    "tsne_learning_rate":      r.tsne_learning_rate,
                    "tsne_max_iter":           r.tsne_max_iter,
                    "tsne_random_state":       r.tsne_random_state,
                    "pca_experiment_id":       make_history_id("pca", r.pca_experiment_id),
                    "tsne_experiment_id":      make_history_id("tsne", r.tsne_experiment_id),
                },
                source_module=mod,
                origin_route=route,
                referenced_experiment_ids=[
                    make_history_id("pca", r.pca_experiment_id),
                    make_history_id("tsne", r.tsne_experiment_id),
                ],
                dependents_count=0,
                dependencies_available=deps_ok,
                sklearn_version=r.sklearn_version,
                created_at=_normalize_dt_utc_naive(r.created_at),
            )
        )
    return items


async def _fetch_evaluation_items(db: AsyncSession, ctx: dict[str, Any]) -> list[UnifiedHistoryItem]:
    stmt = select(
        EvaluationExperiment.id,
        EvaluationExperiment.experiment_name,
        EvaluationExperiment.input_type,
        EvaluationExperiment.input_id,
        EvaluationExperiment.source_dataset_id,
        EvaluationExperiment.source_filename,
        EvaluationExperiment.preprocessing_summary,
        EvaluationExperiment.n_samples,
        EvaluationExperiment.n_features,
        EvaluationExperiment.algorithm,
        EvaluationExperiment.n_clusters_found,
        EvaluationExperiment.n_noise_samples,
        EvaluationExperiment.internal_metrics,
        EvaluationExperiment.contingency_analysis,
        EvaluationExperiment.pca_experiment_id,
        EvaluationExperiment.tsne_experiment_id,
        EvaluationExperiment.warnings,
        EvaluationExperiment.sklearn_version,
        EvaluationExperiment.created_at,
    )
    rows = (await db.execute(stmt)).all()
    mod, route = MODULE_META["evaluation"]
    items: list[UnifiedHistoryItem] = []

    algo_labels = {
        "kmeans":        "K-Means",
        "agglomerative": "Agglomerative",
        "dbscan":        "DBSCAN",
    }

    for r in rows:
        internal = _safe_json_loads(r.internal_metrics, {})
        contingency = _safe_json_loads(r.contingency_analysis, {})
        warnings_list = _safe_json_loads(r.warnings, [])
        dataset_id, dataset_avail = _resolve_dataset_provenance(
            r.input_type, r.input_id, ctx, explicit_source_dataset_id=r.source_dataset_id
        )

        refs: list[str] = []
        if r.pca_experiment_id:
            refs.append(make_history_id("pca", r.pca_experiment_id))
        if r.tsne_experiment_id:
            refs.append(make_history_id("tsne", r.tsne_experiment_id))

        status: HistoryStatus = "warning" if warnings_list else "complete"
        sil = internal.get("silhouette_score") if isinstance(internal, dict) else None
        ari = contingency.get("adjusted_rand_index") if isinstance(contingency, dict) else None

        items.append(
            UnifiedHistoryItem(
                history_id=make_history_id("evaluation", r.id),
                raw_id=r.id,
                experiment_type="evaluation",
                experiment_name=r.experiment_name,
                display_name=r.experiment_name or r.source_filename,
                dataset_id=dataset_id,
                input_type=r.input_type,
                input_id=r.input_id,
                dataset_name=r.source_filename,
                dataset_available=dataset_avail,
                preprocessing_summary=r.preprocessing_summary,
                n_samples=r.n_samples,
                n_features=r.n_features,
                algorithm_or_method=algo_labels.get(r.algorithm, r.algorithm),
                status=status,
                summary_metrics={
                    "algorithm":           r.algorithm,
                    "n_clusters_found":    r.n_clusters_found,
                    "n_noise_samples":     r.n_noise_samples,
                    "silhouette_score":    sil,
                    "adjusted_rand_index": ari,
                },
                source_module=mod,
                origin_route=route,
                referenced_experiment_ids=refs,
                dependents_count=0,
                dependencies_available=True,
                sklearn_version=r.sklearn_version,
                created_at=_normalize_dt_utc_naive(r.created_at),
            )
        )
    return items


# ─────────────────────────────────────────────────────────────────
# Public API: list / get detail / delete
# ─────────────────────────────────────────────────────────────────

async def list_history(
    db: AsyncSession,
    *,
    search: str | None = None,
    experiment_type: list[str] | None = None,
    source_dataset_id: str | None = None,
    input_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_by: HistorySortBy = "created_at",
    sort_order: SortOrder = "desc",
    page: int = 1,
    page_size: int = 20,
) -> UnifiedHistoryListResponse:
    if page < 1:
        raise ValueError("page must be >= 1.")
    if page_size < 1 or page_size > 200:
        raise ValueError("page_size must be between 1 and 200.")

    if input_type is not None and input_type not in ("raw_dataset", "processed_dataset"):
        raise ValueError(
            f"Invalid input_type '{input_type}'. Must be 'raw_dataset' or 'processed_dataset'."
        )

    dt_from = _parse_date_bound(date_from, end_of_day=False) if date_from else None
    dt_to = _parse_date_bound(date_to, end_of_day=True) if date_to else None
    if dt_from and dt_to and dt_from > dt_to:
        raise ValueError("date_from cannot be later than date_to.")

    type_filter = _parse_experiment_types_filter(experiment_type)
    ctx = await _load_lookup_context(db)

    all_items: list[UnifiedHistoryItem] = []
    if type_filter is None or "pca" in type_filter:
        all_items.extend(await _fetch_pca_items(db, ctx))
    if type_filter is None or "tsne" in type_filter:
        all_items.extend(await _fetch_tsne_items(db, ctx))
    if type_filter is None or "comparison" in type_filter:
        all_items.extend(await _fetch_comparison_items(db, ctx))
    if type_filter is None or "evaluation" in type_filter:
        all_items.extend(await _fetch_evaluation_items(db, ctx))

    # Apply metadata filters
    search_q = search.strip().lower() if search and search.strip() else None
    filtered: list[UnifiedHistoryItem] = []
    for item in all_items:
        if source_dataset_id and item.dataset_id != source_dataset_id and item.input_id != source_dataset_id:
            continue
        if input_type and item.input_type != input_type:
            continue
        if dt_from and item.created_at < dt_from:
            continue
        if dt_to and item.created_at > dt_to:
            continue
        if search_q:
            haystack = " ".join(
                [
                    item.experiment_name or "",
                    item.display_name,
                    item.dataset_name,
                    item.algorithm_or_method,
                    item.preprocessing_summary or "",
                    item.raw_id,
                    item.history_id,
                ]
            ).lower()
            if search_q not in haystack:
                continue
        filtered.append(item)

    counts_by_type: dict[ExperimentType, int] = {t: 0 for t in VALID_TYPES}
    for item in filtered:
        counts_by_type[item.experiment_type] += 1

    # Deterministic sorting: secondary sort by history_id ascending, then stable primary sort
    filtered.sort(key=lambda x: x.history_id)
    reverse = sort_order == "desc"

    if sort_by == "created_at":
        filtered.sort(key=lambda x: x.created_at, reverse=reverse)
    elif sort_by == "name":
        filtered.sort(key=lambda x: (x.display_name.lower(), x.created_at), reverse=reverse)
    elif sort_by == "dataset":
        filtered.sort(key=lambda x: (x.dataset_name.lower(), x.created_at), reverse=reverse)
    elif sort_by == "experiment_type":
        filtered.sort(key=lambda x: (x.experiment_type, x.created_at), reverse=reverse)
    else:
        raise ValueError(f"Unsupported sort_by '{sort_by}'.")

    total = len(filtered)
    total_pages = math.ceil(total / page_size) if total > 0 else 0
    start = (page - 1) * page_size
    page_items = filtered[start:start + page_size]

    return UnifiedHistoryListResponse(
        items=page_items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        counts_by_type=counts_by_type,
    )


async def get_history_detail(history_id: str, db: AsyncSession) -> UnifiedHistoryDetail:
    exp_type, raw_id = parse_history_id(history_id)
    ctx = await _load_lookup_context(db)
    mod, route = MODULE_META[exp_type]

    if exp_type == "pca":
        pca_res = await pca_service.get_experiment(raw_id, db)
        items = await _fetch_pca_items(db, ctx)
        meta = next((i for i in items if i.raw_id == raw_id), None)
        if meta is None:
            raise LookupError(f"PCA experiment '{raw_id}' not found.")
        dep_snaps = ctx["pca_dependents"].get(raw_id, [])
        dataset_id, dataset_avail = _resolve_dataset_provenance(pca_res.input_type, pca_res.input_id, ctx)

        return UnifiedHistoryDetail(
            history_id=make_history_id("pca", raw_id),
            raw_id=raw_id,
            experiment_type="pca",
            source_module=mod,
            origin_route=route,
            metadata=meta,
            parameters={
                "n_components":    pca_res.n_components,
                "feature_columns": pca_res.feature_columns,
            },
            metrics={
                "explained_variance_ratio":  pca_res.explained_variance_ratio,
                "cumulative_variance_ratio": pca_res.cumulative_variance_ratio,
            },
            warnings=pca_res.warnings,
            dataset_provenance={
                "input_type":            pca_res.input_type,
                "input_id":              pca_res.input_id,
                "source_dataset_id":     dataset_id,
                "dataset_available":     dataset_avail,
                "source_filename":       pca_res.source_filename,
                "preprocessing_summary": pca_res.preprocessing_summary,
                "n_samples":             pca_res.n_samples,
                "n_features":            pca_res.n_features,
                "category_column":       pca_res.category_column,
            },
            referenced_experiment_ids=[],
            dependencies=[],
            dependents_count=len(dep_snaps),
            dependent_snapshots=dep_snaps,
            dependency_status="not_applicable",
            result=pca_res.model_dump(mode="json"),
        )

    if exp_type == "tsne":
        tsne_res = await tsne_service.get_experiment(raw_id, db)
        items = await _fetch_tsne_items(db, ctx)
        meta = next((i for i in items if i.raw_id == raw_id), None)
        if meta is None:
            raise LookupError(f"t-SNE experiment '{raw_id}' not found.")
        dep_snaps = ctx["tsne_dependents"].get(raw_id, [])
        dataset_id, dataset_avail = _resolve_dataset_provenance(tsne_res.input_type, tsne_res.input_id, ctx)

        return UnifiedHistoryDetail(
            history_id=make_history_id("tsne", raw_id),
            raw_id=raw_id,
            experiment_type="tsne",
            source_module=mod,
            origin_route=route,
            metadata=meta,
            parameters={
                "n_components":       tsne_res.n_components,
                "perplexity":         tsne_res.perplexity,
                "learning_rate":      tsne_res.learning_rate,
                "early_exaggeration": tsne_res.early_exaggeration,
                "max_iter":           tsne_res.max_iter,
                "random_state":       tsne_res.random_state,
                "metric":             tsne_res.metric,
                "init":               tsne_res.init,
                "feature_columns":    tsne_res.feature_columns,
            },
            metrics={
                "n_samples":  tsne_res.n_samples,
                "n_features": tsne_res.n_features,
            },
            warnings=tsne_res.warnings,
            dataset_provenance={
                "input_type":            tsne_res.input_type,
                "input_id":              tsne_res.input_id,
                "source_dataset_id":     dataset_id,
                "dataset_available":     dataset_avail,
                "source_filename":       tsne_res.source_filename,
                "preprocessing_summary": tsne_res.preprocessing_summary,
                "n_samples":             tsne_res.n_samples,
                "n_features":            tsne_res.n_features,
                "category_column":       tsne_res.category_column,
            },
            referenced_experiment_ids=[],
            dependencies=[],
            dependents_count=len(dep_snaps),
            dependent_snapshots=dep_snaps,
            dependency_status="not_applicable",
            result=tsne_res.model_dump(mode="json"),
        )

    if exp_type == "comparison":
        snap_res = await db.execute(
            select(ComparisonSnapshot).where(ComparisonSnapshot.id == raw_id)
        )
        snap = snap_res.scalar_one_or_none()
        if snap is None:
            raise LookupError(f"Comparison snapshot '{raw_id}' not found.")

        items = await _fetch_comparison_items(db, ctx)
        meta = next((i for i in items if i.raw_id == raw_id), None)
        assert meta is not None

        pca_row = (
            await db.execute(
                select(PcaExperiment.id, PcaExperiment.experiment_name).where(
                    PcaExperiment.id == snap.pca_experiment_id
                )
            )
        ).one_or_none()
        tsne_row = (
            await db.execute(
                select(TsneExperiment.id, TsneExperiment.experiment_name).where(
                    TsneExperiment.id == snap.tsne_experiment_id
                )
            )
        ).one_or_none()

        deps = [
            DependencyRef(
                history_id=make_history_id("pca", snap.pca_experiment_id),
                experiment_type="pca",
                raw_id=snap.pca_experiment_id,
                name=pca_row.experiment_name if pca_row else None,
                available=pca_row is not None,
            ),
            DependencyRef(
                history_id=make_history_id("tsne", snap.tsne_experiment_id),
                experiment_type="tsne",
                raw_id=snap.tsne_experiment_id,
                name=tsne_row.experiment_name if tsne_row else None,
                available=tsne_row is not None,
            ),
        ]

        dataset_id, dataset_avail = _resolve_dataset_provenance(snap.input_type, snap.input_id, ctx)
        base_prov = {
            "input_type":            snap.input_type,
            "input_id":              snap.input_id,
            "source_dataset_id":     dataset_id,
            "dataset_available":     dataset_avail,
            "source_filename":       snap.source_filename,
            "preprocessing_summary": snap.preprocessing_summary,
            "n_samples":             snap.n_samples,
            "n_features":            snap.n_features,
        }
        base_params = {
            "feature_columns":    _safe_json_loads(snap.feature_columns, []),
            "pca_n_components":   snap.pca_n_components,
            "tsne_n_components":  snap.tsne_n_components,
            "tsne_perplexity":    snap.tsne_perplexity,
            "tsne_learning_rate": snap.tsne_learning_rate,
            "tsne_max_iter":      snap.tsne_max_iter,
            "tsne_random_state":  snap.tsne_random_state,
            "tsne_metric":        snap.tsne_metric,
            "tsne_init":          snap.tsne_init,
        }
        base_metrics = {
            "pca_explained_variance_ratio": _safe_json_loads(snap.pca_explained_variance_ratio, []),
        }

        missing_parts: list[str] = []
        if pca_row is None:
            missing_parts.append(f"referenced PCA experiment '{snap.pca_experiment_id}'")
        if tsne_row is None:
            missing_parts.append(f"referenced t-SNE experiment '{snap.tsne_experiment_id}'")

        if missing_parts:
            reason = (
                f"Cannot reconstruct full comparison coordinates for snapshot "
                f"'{snap.snapshot_name or snap.id}': missing {' and '.join(missing_parts)}."
            )
            return UnifiedHistoryDetail(
                history_id=make_history_id("comparison", raw_id),
                raw_id=raw_id,
                experiment_type="comparison",
                source_module=mod,
                origin_route=route,
                metadata=meta,
                parameters=base_params,
                metrics=base_metrics,
                warnings=[reason],
                dataset_provenance=base_prov,
                referenced_experiment_ids=[d.history_id for d in deps],
                dependencies=deps,
                dependents_count=0,
                dependent_snapshots=[],
                dependency_status="broken_reference",
                broken_reason=reason,
                result=None,
            )

        try:
            detail_obj = await compare_service.get_snapshot(raw_id, db)
            merged_warnings = list(dict.fromkeys([*detail_obj.pca.warnings, *detail_obj.tsne.warnings]))
            return UnifiedHistoryDetail(
                history_id=make_history_id("comparison", raw_id),
                raw_id=raw_id,
                experiment_type="comparison",
                source_module=mod,
                origin_route=route,
                metadata=meta,
                parameters=base_params,
                metrics={
                    **base_metrics,
                    "pca_cumulative_variance_ratio": detail_obj.pca.cumulative_variance_ratio,
                },
                warnings=merged_warnings,
                dataset_provenance={
                    **base_prov,
                    "preprocessing_config": detail_obj.preprocessing_config,
                    "category_column":      detail_obj.pca.category_column,
                },
                referenced_experiment_ids=[d.history_id for d in deps],
                dependencies=deps,
                dependents_count=0,
                dependent_snapshots=[],
                dependency_status="satisfied",
                result=detail_obj.model_dump(mode="json"),
            )
        except (LookupError, ValueError) as exc:
            reason = str(exc)
            return UnifiedHistoryDetail(
                history_id=make_history_id("comparison", raw_id),
                raw_id=raw_id,
                experiment_type="comparison",
                source_module=mod,
                origin_route=route,
                metadata=meta.model_copy(update={"status": "broken_reference", "dependencies_available": False}),
                parameters=base_params,
                metrics=base_metrics,
                warnings=[reason],
                dataset_provenance=base_prov,
                referenced_experiment_ids=[d.history_id for d in deps],
                dependencies=deps,
                dependents_count=0,
                dependent_snapshots=[],
                dependency_status="broken_reference",
                broken_reason=reason,
                result=None,
            )

    # exp_type == "evaluation"
    ev_res = await evaluation_service.get_experiment(raw_id, db)
    items = await _fetch_evaluation_items(db, ctx)
    meta = next((i for i in items if i.raw_id == raw_id), None)
    if meta is None:
        raise LookupError(f"Evaluation experiment '{raw_id}' not found.")

    deps: list[DependencyRef] = []
    if ev_res.embeddings.pca.experiment_id:
        pid = ev_res.embeddings.pca.experiment_id
        deps.append(
            DependencyRef(
                history_id=make_history_id("pca", pid),
                experiment_type="pca",
                raw_id=pid,
                name=ev_res.embeddings.pca.experiment_name,
                available=pid in ctx["pca_ids"],
            )
        )
    if ev_res.embeddings.tsne.experiment_id:
        tid = ev_res.embeddings.tsne.experiment_id
        deps.append(
            DependencyRef(
                history_id=make_history_id("tsne", tid),
                experiment_type="tsne",
                raw_id=tid,
                name=ev_res.embeddings.tsne.experiment_name,
                available=tid in ctx["tsne_ids"],
            )
        )

    dataset_id, dataset_avail = _resolve_dataset_provenance(
        ev_res.input_type,
        ev_res.input_id,
        ctx,
        explicit_source_dataset_id=ev_res.source_dataset_id,
    )

    return UnifiedHistoryDetail(
        history_id=make_history_id("evaluation", raw_id),
        raw_id=raw_id,
        experiment_type="evaluation",
        source_module=mod,
        origin_route=route,
        metadata=meta,
        parameters={
            "algorithm":        ev_res.algorithm,
            "algorithm_params": ev_res.algorithm_params,
            "feature_columns":  ev_res.feature_columns,
        },
        metrics={
            "n_clusters_found":     ev_res.n_clusters_found,
            "n_noise_samples":      ev_res.n_noise_samples,
            "noise_percentage":     ev_res.noise_percentage,
            "internal_metrics":     ev_res.internal_metrics.model_dump(mode="json"),
            "category_evaluation":  ev_res.category_evaluation.model_dump(mode="json"),
            "contingency_analysis": ev_res.contingency_analysis.model_dump(mode="json"),
        },
        warnings=ev_res.warnings,
        dataset_provenance={
            "input_type":            ev_res.input_type,
            "input_id":              ev_res.input_id,
            "source_dataset_id":     dataset_id,
            "dataset_available":     dataset_avail,
            "source_filename":       ev_res.source_filename,
            "preprocessing_summary": ev_res.preprocessing_summary,
            "preprocessing_config":  ev_res.preprocessing_config,
            "n_samples":             ev_res.n_samples,
            "n_features":            ev_res.n_features,
            "category_column":       ev_res.category_column,
        },
        referenced_experiment_ids=[d.history_id for d in deps],
        dependencies=deps,
        dependents_count=0,
        dependent_snapshots=[],
        dependency_status="satisfied" if deps else "not_applicable",
        result=ev_res.model_dump(mode="json"),
    )


async def delete_history_item(history_id: str, db: AsyncSession) -> DeleteHistoryResponse:
    """
    Safely delete an experiment or snapshot:
    - PCA / t-SNE referenced by any ComparisonSnapshot is blocked (DependencyConflictError -> 409).
    - Comparison snapshot delete preserves underlying PCA/t-SNE & datasets.
    - Evaluation delete preserves upstream PCA/t-SNE & datasets.
    - Never deletes raw or processed datasets.
    """
    exp_type, raw_id = parse_history_id(history_id)

    if exp_type == "pca":
        res = await db.execute(select(PcaExperiment.id).where(PcaExperiment.id == raw_id))
        if res.scalar_one_or_none() is None:
            raise LookupError(f"PCA experiment '{raw_id}' not found.")

        snaps = (
            await db.execute(
                select(ComparisonSnapshot.id, ComparisonSnapshot.snapshot_name).where(
                    ComparisonSnapshot.pca_experiment_id == raw_id
                )
            )
        ).all()
        if snaps:
            dep_list = [
                {
                    "history_id":    make_history_id("comparison", s.id),
                    "id":            s.id,
                    "snapshot_name": s.snapshot_name,
                }
                for s in snaps
            ]
            raise DependencyConflictError(
                f"Cannot delete PCA experiment '{raw_id}' because {len(snaps)} "
                "saved comparison snapshot(s) reference it. Delete the dependent "
                "comparison snapshot(s) first.",
                history_id=history_id,
                dependent_snapshots=dep_list,
            )

        await pca_service.delete_experiment(raw_id, db)
        return DeleteHistoryResponse(
            deleted_history_id=history_id,
            experiment_type="pca",
            raw_id=raw_id,
            message="PCA experiment deleted safely. Source datasets and evaluation copies remain preserved.",
        )

    if exp_type == "tsne":
        res = await db.execute(select(TsneExperiment.id).where(TsneExperiment.id == raw_id))
        if res.scalar_one_or_none() is None:
            raise LookupError(f"t-SNE experiment '{raw_id}' not found.")

        snaps = (
            await db.execute(
                select(ComparisonSnapshot.id, ComparisonSnapshot.snapshot_name).where(
                    ComparisonSnapshot.tsne_experiment_id == raw_id
                )
            )
        ).all()
        if snaps:
            dep_list = [
                {
                    "history_id":    make_history_id("comparison", s.id),
                    "id":            s.id,
                    "snapshot_name": s.snapshot_name,
                }
                for s in snaps
            ]
            raise DependencyConflictError(
                f"Cannot delete t-SNE experiment '{raw_id}' because {len(snaps)} "
                "saved comparison snapshot(s) reference it. Delete the dependent "
                "comparison snapshot(s) first.",
                history_id=history_id,
                dependent_snapshots=dep_list,
            )

        await tsne_service.delete_experiment(raw_id, db)
        return DeleteHistoryResponse(
            deleted_history_id=history_id,
            experiment_type="tsne",
            raw_id=raw_id,
            message="t-SNE experiment deleted safely. Source datasets and evaluation copies remain preserved.",
        )

    if exp_type == "comparison":
        res = await db.execute(
            select(
                ComparisonSnapshot.id,
                ComparisonSnapshot.pca_experiment_id,
                ComparisonSnapshot.tsne_experiment_id,
            ).where(ComparisonSnapshot.id == raw_id)
        )
        snap = res.one_or_none()
        if snap is None:
            raise LookupError(f"Comparison snapshot '{raw_id}' not found.")

        await compare_service.delete_snapshot(raw_id, db)
        return DeleteHistoryResponse(
            deleted_history_id=history_id,
            experiment_type="comparison",
            raw_id=raw_id,
            message="Comparison snapshot deleted safely. Referenced PCA/t-SNE experiments and datasets remain preserved.",
            preserved_references=[
                make_history_id("pca", snap.pca_experiment_id),
                make_history_id("tsne", snap.tsne_experiment_id),
            ],
        )

    # exp_type == "evaluation"
    res = await db.execute(
        select(
            EvaluationExperiment.id,
            EvaluationExperiment.pca_experiment_id,
            EvaluationExperiment.tsne_experiment_id,
        ).where(EvaluationExperiment.id == raw_id)
    )
    ev = res.one_or_none()
    if ev is None:
        raise LookupError(f"Evaluation experiment '{raw_id}' not found.")

    preserved: list[str] = []
    if ev.pca_experiment_id:
        preserved.append(make_history_id("pca", ev.pca_experiment_id))
    if ev.tsne_experiment_id:
        preserved.append(make_history_id("tsne", ev.tsne_experiment_id))

    await evaluation_service.delete_experiment(raw_id, db)
    return DeleteHistoryResponse(
        deleted_history_id=history_id,
        experiment_type="evaluation",
        raw_id=raw_id,
        message="Evaluation experiment deleted safely. Source datasets and upstream embeddings remain preserved.",
        preserved_references=preserved,
    )
