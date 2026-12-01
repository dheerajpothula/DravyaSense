"""
Comparison snapshot service — alignment validation, snapshot persistence,
reopening from stored PCA/t-SNE experiments, and safe deletion.

Design guarantees:
- Reopening a snapshot NEVER reruns PCA or t-SNE and NEVER generates new coordinates.
- If a referenced PCA or t-SNE experiment is missing, a clear LookupError (HTTP 404)
  is raised — another experiment is never substituted silently.
- Sample alignment between PCA and t-SNE is validated by unique sample_id and
  category consistency before persisting or returning a snapshot.
- Deleting a snapshot deletes ONLY the ComparisonSnapshot row; the referenced
  PcaExperiment, TsneExperiment, ProcessedDataset, and Dataset rows are untouched.
"""
from __future__ import annotations

import json
from typing import Any

import sklearn
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.comparison_snapshot import ComparisonSnapshot
from app.models.pca_experiment import PcaExperiment
from app.models.processed_dataset import ProcessedDataset
from app.models.tsne_experiment import TsneExperiment
from app.schemas.compare import (
    CompareSnapshotCreateRequest,
    CompareSnapshotDetail,
    CompareSnapshotSummary,
)
from app.schemas.pca import PcaResult, PcaRunRequest
from app.schemas.tsne import TsneResult, TsneRunRequest
from app.services import pca_service, tsne_service


def validate_experiment_alignment(pca: PcaResult, tsne: TsneResult) -> None:
    """
    Verify that PCA and t-SNE results belong to the same input, feature set,
    and aligned sample_id/category set before persisting or returning a snapshot.
    """
    if pca.input_type != tsne.input_type or pca.input_id != tsne.input_id:
        raise ValueError(
            "PCA and t-SNE experiments reference different inputs "
            f"({pca.input_type}:{pca.input_id} vs {tsne.input_type}:{tsne.input_id})."
        )

    if pca.feature_columns != tsne.feature_columns:
        raise ValueError(
            "PCA and t-SNE experiments used different feature columns or ordering."
        )

    if len(pca.sample_ids) != len(pca.scores):
        raise ValueError("PCA sample_ids length does not match scores length.")
    if len(tsne.sample_ids) != len(tsne.embedding):
        raise ValueError("t-SNE sample_ids length does not match embedding length.")
    if len(pca.sample_ids) == 0:
        raise ValueError("Comparison contains zero samples.")

    # Reject blank or duplicate sample_ids in either result
    pca_seen: set[str] = set()
    for sid in pca.sample_ids:
        if not sid or not sid.strip():
            raise ValueError("PCA contains an empty or missing sample_id.")
        if sid in pca_seen:
            raise ValueError(f"Duplicate sample_id '{sid}' detected in PCA results.")
        pca_seen.add(sid)

    tsne_seen: set[str] = set()
    for sid in tsne.sample_ids:
        if not sid or not sid.strip():
            raise ValueError("t-SNE contains an empty or missing sample_id.")
        if sid in tsne_seen:
            raise ValueError(f"Duplicate sample_id '{sid}' detected in t-SNE results.")
        tsne_seen.add(sid)

    if pca_seen != tsne_seen:
        only_pca = sorted(pca_seen - tsne_seen)[:5]
        only_tsne = sorted(tsne_seen - pca_seen)[:5]
        raise ValueError(
            "PCA and t-SNE sample_ids do not match one-to-one. "
            f"Only in PCA: {only_pca}; only in t-SNE: {only_tsne}."
        )

    # Check category/origin consistency per sample_id
    if pca.category_labels and len(pca.category_labels) != len(pca.sample_ids):
        raise ValueError("PCA category_labels length does not match sample_ids length.")
    if tsne.category_labels and len(tsne.category_labels) != len(tsne.sample_ids):
        raise ValueError("t-SNE category_labels length does not match sample_ids length.")

    pca_cat_map = {
        sid: (pca.category_labels[i] if pca.category_labels else "")
        for i, sid in enumerate(pca.sample_ids)
    }
    tsne_cat_map = {
        sid: (tsne.category_labels[i] if tsne.category_labels else "")
        for i, sid in enumerate(tsne.sample_ids)
    }
    for sid in pca.sample_ids:
        if pca_cat_map[sid] != tsne_cat_map[sid]:
            raise ValueError(
                f"Category/origin mismatch for sample '{sid}': "
                f"PCA='{pca_cat_map[sid]}' vs t-SNE='{tsne_cat_map[sid]}'."
            )


async def _resolve_source_metadata(
    input_type: str,
    input_id: str,
    db: AsyncSession,
) -> tuple[str | None, dict[str, Any] | None]:
    """
    Resolve raw source_dataset_id and preprocessing pipeline_config (when processed).
    Returns (source_dataset_id, preprocessing_config_dict_or_None).
    """
    if input_type == "raw_dataset":
        return input_id, None

    res = await db.execute(
        select(ProcessedDataset).where(ProcessedDataset.id == input_id)
    )
    proc = res.scalar_one_or_none()
    if proc is None:
        return None, None
    try:
        cfg = json.loads(proc.pipeline_config) if proc.pipeline_config else None
    except (json.JSONDecodeError, TypeError):
        cfg = None
    return proc.source_dataset_id, cfg


async def save_snapshot(
    req: CompareSnapshotCreateRequest,
    db: AsyncSession,
) -> CompareSnapshotDetail:
    """
    Persist a ComparisonSnapshot backed by completed PcaExperiment and
    TsneExperiment rows.

    If `pca_experiment_id` and `tsne_experiment_id` are provided, those existing
    experiments are validated and linked.  Otherwise, PCA and t-SNE are computed
    once using the existing services, alignment is verified, and both
    experiments plus the snapshot are persisted atomically.
    """
    pca_exp_id: str
    tsne_exp_id: str
    pca_res: PcaResult
    tsne_res: TsneResult

    if (req.pca_experiment_id is None) != (req.tsne_experiment_id is None):
        raise ValueError(
            "Both pca_experiment_id and tsne_experiment_id must be provided together, "
            "or both omitted."
        )

    if req.pca_experiment_id and req.tsne_experiment_id:
        pca_res = await pca_service.get_experiment(req.pca_experiment_id, db)
        tsne_res = await tsne_service.get_experiment(req.tsne_experiment_id, db)
        validate_experiment_alignment(pca_res, tsne_res)
        pca_exp_id = req.pca_experiment_id
        tsne_exp_id = req.tsne_experiment_id
    else:
        pca_req = PcaRunRequest(
            input_type=req.input_type,
            input_id=req.input_id,
            n_components=req.pca_n_components,
            feature_columns=req.feature_columns,
            experiment_name=f"{req.snapshot_name} (PCA)",
        )
        tsne_req = TsneRunRequest(
            input_type=req.input_type,
            input_id=req.input_id,
            n_components=req.tsne_n_components,
            perplexity=req.tsne_perplexity,
            learning_rate=req.tsne_learning_rate,
            early_exaggeration=req.tsne_early_exaggeration,
            max_iter=req.tsne_max_iter,
            random_state=req.tsne_random_state,
            metric=req.tsne_metric,
            init=req.tsne_init,
            feature_columns=req.feature_columns,
            experiment_name=f"{req.snapshot_name} (t-SNE)",
        )

        # Load & compute via existing engines without committing yet
        pca_bundle = await pca_service._load_bundle(pca_req, db)
        pca_computed = pca_service._compute_pca(pca_bundle, pca_req.n_components)

        tsne_bundle = await tsne_service._load_bundle(tsne_req, db)
        tsne_computed = tsne_service._compute_tsne(tsne_bundle, tsne_req)

        pca_res = PcaResult(
            experiment_id=None,
            input_type=pca_req.input_type,
            input_id=pca_req.input_id,
            source_filename=pca_bundle.source_filename,
            preprocessing_summary=pca_bundle.preprocessing_summary,
            experiment_name=pca_req.experiment_name,
            n_samples=pca_bundle.feature_matrix.shape[0],
            n_features=pca_bundle.feature_matrix.shape[1],
            n_components=pca_computed["n_components"],
            feature_columns=pca_bundle.feature_columns,
            sample_ids=pca_bundle.sample_ids,
            category_labels=pca_bundle.category_labels,
            category_column=pca_bundle.category_column,
            explained_variance_ratio=pca_computed["explained_variance_ratio"],
            cumulative_variance_ratio=pca_computed["cumulative_variance_ratio"],
            scores=pca_computed["scores"],
            loadings=pca_computed["loadings"],
            sklearn_version=sklearn.__version__,
            warnings=pca_computed["warnings"],
            created_at=None,
        )
        tsne_res = TsneResult(
            experiment_id=None,
            input_type=tsne_req.input_type,
            input_id=tsne_req.input_id,
            source_filename=tsne_bundle.source_filename,
            preprocessing_summary=tsne_bundle.preprocessing_summary,
            experiment_name=tsne_req.experiment_name,
            n_samples=tsne_bundle.feature_matrix.shape[0],
            n_features=tsne_bundle.feature_matrix.shape[1],
            n_components=tsne_req.n_components,
            feature_columns=tsne_req.feature_columns or tsne_bundle.feature_columns,
            sample_ids=tsne_bundle.sample_ids,
            category_labels=tsne_bundle.category_labels,
            category_column=tsne_bundle.category_column,
            perplexity=tsne_req.perplexity,
            learning_rate=tsne_computed["learning_rate"],
            early_exaggeration=tsne_req.early_exaggeration,
            max_iter=tsne_req.max_iter,
            random_state=tsne_req.random_state,
            metric=tsne_req.metric,
            init=tsne_req.init,
            embedding=tsne_computed["embedding"],
            sklearn_version=sklearn.__version__,
            warnings=tsne_computed["warnings"],
            created_at=None,
        )
        # Ensure exact bundle feature_columns on tsne_res before alignment check
        tsne_res.feature_columns = tsne_bundle.feature_columns
        validate_experiment_alignment(pca_res, tsne_res)

        pca_exp = PcaExperiment(
            experiment_name=pca_req.experiment_name,
            input_type=pca_req.input_type,
            input_id=pca_req.input_id,
            source_filename=pca_bundle.source_filename,
            preprocessing_summary=pca_bundle.preprocessing_summary,
            n_samples=pca_res.n_samples,
            n_features=pca_res.n_features,
            n_components=pca_res.n_components,
            feature_columns=json.dumps(pca_res.feature_columns),
            sample_ids=json.dumps(pca_res.sample_ids),
            category_labels=json.dumps(pca_res.category_labels),
            category_column=pca_res.category_column,
            explained_variance_ratio=json.dumps(pca_res.explained_variance_ratio),
            cumulative_variance_ratio=json.dumps(pca_res.cumulative_variance_ratio),
            scores=json.dumps(pca_res.scores),
            loadings=json.dumps(pca_res.loadings),
            sklearn_version=sklearn.__version__,
            warnings=json.dumps(pca_res.warnings),
        )
        tsne_exp = TsneExperiment(
            experiment_name=tsne_req.experiment_name,
            input_type=tsne_req.input_type,
            input_id=tsne_req.input_id,
            source_filename=tsne_bundle.source_filename,
            preprocessing_summary=tsne_bundle.preprocessing_summary,
            n_samples=tsne_res.n_samples,
            n_features=tsne_res.n_features,
            feature_columns=json.dumps(tsne_res.feature_columns),
            sample_ids=json.dumps(tsne_res.sample_ids),
            category_labels=json.dumps(tsne_res.category_labels),
            category_column=tsne_res.category_column,
            n_components=tsne_res.n_components,
            perplexity=tsne_res.perplexity,
            learning_rate=tsne_res.learning_rate,
            early_exaggeration=tsne_res.early_exaggeration,
            max_iter=tsne_res.max_iter,
            random_state=tsne_res.random_state,
            metric=tsne_res.metric,
            init=tsne_res.init,
            embedding=json.dumps(tsne_res.embedding),
            sklearn_version=sklearn.__version__,
            warnings=json.dumps(tsne_res.warnings),
        )
        db.add(pca_exp)
        db.add(tsne_exp)
        await db.flush()
        pca_exp_id = pca_exp.id
        tsne_exp_id = tsne_exp.id
        pca_res.experiment_id = pca_exp_id
        tsne_res.experiment_id = tsne_exp_id

    snapshot = ComparisonSnapshot(
        snapshot_name=req.snapshot_name,
        pca_experiment_id=pca_exp_id,
        tsne_experiment_id=tsne_exp_id,
        input_type=pca_res.input_type,
        input_id=pca_res.input_id,
        source_filename=pca_res.source_filename,
        preprocessing_summary=pca_res.preprocessing_summary,
        n_samples=pca_res.n_samples,
        n_features=pca_res.n_features,
        feature_columns=json.dumps(pca_res.feature_columns),
        sample_ids=json.dumps(pca_res.sample_ids),
        pca_n_components=pca_res.n_components,
        pca_explained_variance_ratio=json.dumps(pca_res.explained_variance_ratio),
        tsne_n_components=tsne_res.n_components,
        tsne_perplexity=tsne_res.perplexity,
        tsne_learning_rate=tsne_res.learning_rate,
        tsne_max_iter=tsne_res.max_iter,
        tsne_random_state=tsne_res.random_state,
        tsne_metric=tsne_res.metric,
        tsne_init=tsne_res.init,
        sklearn_version=pca_res.sklearn_version,
    )
    db.add(snapshot)
    await db.commit()
    await db.refresh(snapshot)

    # Re-read full persisted experiment timestamps if newly created
    pca_persisted = await pca_service.get_experiment(pca_exp_id, db)
    tsne_persisted = await tsne_service.get_experiment(tsne_exp_id, db)
    source_ds_id, proc_cfg = await _resolve_source_metadata(
        snapshot.input_type, snapshot.input_id, db
    )

    return CompareSnapshotDetail(
        id=snapshot.id,
        snapshot_name=snapshot.snapshot_name,
        pca_experiment_id=snapshot.pca_experiment_id,
        tsne_experiment_id=snapshot.tsne_experiment_id,
        input_type=snapshot.input_type,  # type: ignore[arg-type]
        input_id=snapshot.input_id,
        source_dataset_id=source_ds_id,
        source_filename=snapshot.source_filename,
        preprocessing_summary=snapshot.preprocessing_summary,
        preprocessing_config=proc_cfg,
        n_samples=snapshot.n_samples,
        n_features=snapshot.n_features,
        feature_columns=json.loads(snapshot.feature_columns),
        sample_ids=json.loads(snapshot.sample_ids),
        sklearn_version=snapshot.sklearn_version,
        created_at=snapshot.created_at,
        pca=pca_persisted,
        tsne=tsne_persisted,
    )


async def list_snapshots(db: AsyncSession) -> list[CompareSnapshotSummary]:
    """List saved comparison snapshots, most recent first."""
    stmt = select(ComparisonSnapshot).order_by(ComparisonSnapshot.created_at.desc())
    result = await db.execute(stmt)
    return [CompareSnapshotSummary.model_validate(s) for s in result.scalars().all()]


async def get_snapshot(
    snapshot_id: str,
    db: AsyncSession,
) -> CompareSnapshotDetail:
    """
    Reopen a saved comparison snapshot strictly from stored PCA and t-SNE
    experiments.  Never reruns PCA or t-SNE and never substitutes missing experiments.
    """
    snapshot = await _get_snapshot_or_404(snapshot_id, db)

    try:
        pca_res = await pca_service.get_experiment(snapshot.pca_experiment_id, db)
    except LookupError as exc:
        raise LookupError(
            f"Cannot reopen snapshot '{snapshot.snapshot_name or snapshot.id}': "
            f"referenced PCA experiment '{snapshot.pca_experiment_id}' is missing."
        ) from exc

    try:
        tsne_res = await tsne_service.get_experiment(snapshot.tsne_experiment_id, db)
    except LookupError as exc:
        raise LookupError(
            f"Cannot reopen snapshot '{snapshot.snapshot_name or snapshot.id}': "
            f"referenced t-SNE experiment '{snapshot.tsne_experiment_id}' is missing."
        ) from exc

    validate_experiment_alignment(pca_res, tsne_res)

    stored_sample_ids: list[str] = json.loads(snapshot.sample_ids)
    if set(stored_sample_ids) != set(pca_res.sample_ids):
        raise ValueError(
            "Snapshot sample alignment mismatch: stored sample_ids do not match "
            "referenced experiment sample_ids."
        )

    source_ds_id, proc_cfg = await _resolve_source_metadata(
        snapshot.input_type, snapshot.input_id, db
    )

    return CompareSnapshotDetail(
        id=snapshot.id,
        snapshot_name=snapshot.snapshot_name,
        pca_experiment_id=snapshot.pca_experiment_id,
        tsne_experiment_id=snapshot.tsne_experiment_id,
        input_type=snapshot.input_type,  # type: ignore[arg-type]
        input_id=snapshot.input_id,
        source_dataset_id=source_ds_id,
        source_filename=snapshot.source_filename,
        preprocessing_summary=snapshot.preprocessing_summary,
        preprocessing_config=proc_cfg,
        n_samples=snapshot.n_samples,
        n_features=snapshot.n_features,
        feature_columns=json.loads(snapshot.feature_columns),
        sample_ids=stored_sample_ids,
        sklearn_version=snapshot.sklearn_version,
        created_at=snapshot.created_at,
        pca=pca_res,
        tsne=tsne_res,
    )


async def delete_snapshot(snapshot_id: str, db: AsyncSession) -> str:
    """
    Delete a saved ComparisonSnapshot record.
    Associated PCA/t-SNE experiments and datasets are never deleted or modified.
    """
    await _get_snapshot_or_404(snapshot_id, db)
    await db.execute(
        delete(ComparisonSnapshot).where(ComparisonSnapshot.id == snapshot_id)
    )
    await db.commit()
    return snapshot_id


async def _get_snapshot_or_404(
    snapshot_id: str,
    db: AsyncSession,
) -> ComparisonSnapshot:
    result = await db.execute(
        select(ComparisonSnapshot).where(ComparisonSnapshot.id == snapshot_id)
    )
    snap = result.scalar_one_or_none()
    if snap is None:
        raise LookupError(f"Comparison snapshot '{snapshot_id}' not found.")
    return snap
