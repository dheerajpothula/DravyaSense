"""
Evaluation service — Category Separation & Unsupervised Clustering (Module 07).

Scientific guarantees
─────────────────────
• Clustering algorithms (K-Means, Agglomerative Clustering, DBSCAN) operate
  exclusively on the numerical sensor feature matrix from `feature_loader`.
• sample_id and botanical category labels NEVER enter clustering fit().
• Internal cluster validity metrics (Silhouette, Davies–Bouldin,
  Calinski–Harabasz) are computed in the original numerical sensor feature
  space — never in t-SNE coordinates.
• DBSCAN noise points (label = -1) are excluded from internal validity metrics;
  all-noise, single-cluster, and degenerate partitions return null metrics with
  clear diagnostic warnings instead of HTTP 500 errors.
• Known-category evaluation and contingency indices (ARI, NMI, V-measure) are
  strictly post-hoc / label-assisted descriptive diagnostics, never supervised
  prediction or classification accuracy.
• Compatible saved PCA and 2D t-SNE embeddings are attached by exact sample_id
  alignment when available — never recomputed on clustering changes and never
  fabricated when unavailable.
• Retrieving a saved evaluation returns stored results directly from the DB
  without rerunning clustering or dimensionality reduction.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np
import sklearn
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.evaluation_experiment import EvaluationExperiment
from app.models.pca_experiment import PcaExperiment
from app.models.processed_dataset import ProcessedDataset
from app.models.tsne_experiment import TsneExperiment
from app.schemas.evaluation import (
    CategorySeparationMetrics,
    ContingencyAgreementResult,
    EvaluationEmbeddings,
    EvaluationExperimentSummary,
    EvaluationResult,
    EvaluationRunRequest,
    InternalClusteringMetrics,
    PcaEmbeddingAttachment,
    TsneEmbeddingAttachment,
)
from app.services.feature_loader import (
    FeatureBundle,
    load_processed_dataset,
    load_raw_dataset,
)


# ─────────────────────────────────────────────────────────────────
# Internal clustering execution
# ─────────────────────────────────────────────────────────────────

def _run_clustering(
    X: np.ndarray,
    req: EvaluationRunRequest,
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """
    Execute the requested clustering algorithm strictly on numerical matrix X.
    Returns (labels_array, algorithm_params_dict, warnings_list).
    """
    n_samples = X.shape[0]
    warnings_out: list[str] = []

    if req.algorithm in ("kmeans", "agglomerative"):
        if n_samples < 3:
            raise ValueError(
                f"At least 3 samples are required for {req.algorithm} evaluation "
                f"(received {n_samples})."
            )
        if req.n_clusters < 2 or req.n_clusters >= n_samples:
            raise ValueError(
                f"Invalid cluster count n_clusters={req.n_clusters}. "
                f"Must satisfy 2 <= n_clusters < n_samples ({n_samples})."
            )

    if req.algorithm == "kmeans":
        estimator = KMeans(
            n_clusters=req.n_clusters,
            n_init=req.n_init,
            random_state=req.random_state,
        )
        labels = estimator.fit_predict(X)
        params = {
            "n_clusters":   req.n_clusters,
            "random_state": req.random_state,
            "n_init":       req.n_init,
        }
        return labels.astype(int), params, warnings_out

    if req.algorithm == "agglomerative":
        if req.linkage == "ward" and req.metric != "euclidean":
            raise ValueError(
                "Agglomerative Clustering with 'ward' linkage requires 'euclidean' metric."
            )
        if req.metric == "cosine":
            norms = np.linalg.norm(X, axis=1)
            if np.any(norms == 0):
                raise ValueError(
                    "Cosine distance is undefined for samples with all-zero feature vectors."
                )

        estimator = AgglomerativeClustering(
            n_clusters=req.n_clusters,
            linkage=req.linkage,
            metric=req.metric,
        )
        labels = estimator.fit_predict(X)
        params = {
            "n_clusters": req.n_clusters,
            "linkage":    req.linkage,
            "metric":     req.metric,
        }
        return labels.astype(int), params, warnings_out

    if req.algorithm == "dbscan":
        if n_samples < 2:
            raise ValueError(
                f"At least 2 samples are required for DBSCAN (received {n_samples})."
            )
        if req.metric == "cosine":
            norms = np.linalg.norm(X, axis=1)
            if np.any(norms == 0):
                raise ValueError(
                    "Cosine distance is undefined for samples with all-zero feature vectors."
                )

        estimator = DBSCAN(
            eps=req.eps,
            min_samples=req.min_samples,
            metric=req.metric,
        )
        labels = estimator.fit_predict(X)
        params = {
            "eps":         float(req.eps),
            "min_samples": int(req.min_samples),
            "metric":      req.metric,
        }
        return labels.astype(int), params, warnings_out

    raise ValueError(f"Unsupported clustering algorithm: {req.algorithm}")


# ─────────────────────────────────────────────────────────────────
# Internal validity metrics (original numerical feature space)
# ─────────────────────────────────────────────────────────────────

def _safe_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    exclude_noise: bool = False,
) -> tuple[InternalClusteringMetrics, list[str]]:
    """
    Compute Silhouette, Davies–Bouldin, and Calinski–Harabasz in original
    numerical feature space X.  Noise points (label == -1) are excluded when
    `exclude_noise=True`.  Never raises on degenerate partitions.
    """
    warnings_out: list[str] = []

    if exclude_noise:
        noise_mask = labels == -1
        excluded_noise = int(noise_mask.sum())
        eval_mask = ~noise_mask
    else:
        excluded_noise = 0
        eval_mask = np.ones(len(labels), dtype=bool)

    X_eval = X[eval_mask]
    y_eval = labels[eval_mask]
    n_eval = int(len(y_eval))
    unique_labels = sorted({int(v) for v in y_eval}) if n_eval > 0 else []
    n_clusters = len(unique_labels)

    if exclude_noise and excluded_noise > 0:
        pct = round(excluded_noise / len(labels) * 100.0, 2) if len(labels) > 0 else 0.0
        if n_clusters == 0:
            msg = (
                f"DBSCAN classified all {excluded_noise} sample(s) (100.0%) as noise (label -1). "
                "No clusters were discovered; internal metrics are unavailable. "
                "Increase eps or decrease min_samples."
            )
            warnings_out.append(msg)
            return InternalClusteringMetrics(
                valid=False,
                distance_metric="euclidean",
                evaluated_sample_count=0,
                excluded_noise_count=excluded_noise,
                note=msg,
            ), warnings_out
        else:
            warnings_out.append(
                f"DBSCAN identified {excluded_noise} noise sample(s) ({pct:.2f}%). "
                "Noise points (label -1) were excluded from internal cluster validity metrics."
            )

    if n_clusters < 2:
        msg = (
            f"Only {n_clusters} non-noise cluster found across {n_eval} evaluated sample(s). "
            "At least 2 distinct clusters are required to compute Silhouette, "
            "Davies–Bouldin, and Calinski–Harabasz metrics."
        )
        warnings_out.append(msg)
        return InternalClusteringMetrics(
            valid=False,
            distance_metric="euclidean",
            evaluated_sample_count=n_eval,
            excluded_noise_count=excluded_noise,
            note=msg,
        ), warnings_out

    if n_eval <= n_clusters:
        msg = (
            f"Number of clusters ({n_clusters}) must be strictly less than evaluated "
            f"sample count ({n_eval}) to compute internal validity metrics."
        )
        warnings_out.append(msg)
        return InternalClusteringMetrics(
            valid=False,
            distance_metric="euclidean",
            evaluated_sample_count=n_eval,
            excluded_noise_count=excluded_noise,
            note=msg,
        ), warnings_out

    # Guard against zero-variance / identical feature vectors across evaluated points
    if float(np.ptp(X_eval, axis=0).max()) == 0.0:
        msg = (
            "Evaluated samples have identical feature values (zero spread); "
            "internal distance-based metrics are undefined."
        )
        warnings_out.append(msg)
        return InternalClusteringMetrics(
            valid=False,
            distance_metric="euclidean",
            evaluated_sample_count=n_eval,
            excluded_noise_count=excluded_noise,
            note=msg,
        ), warnings_out

    sil: float | None = None
    dbi: float | None = None
    ch:  float | None = None
    metric_notes: list[str] = []

    try:
        sil_val = float(silhouette_score(X_eval, y_eval, metric="euclidean"))
        if np.isfinite(sil_val):
            sil = sil_val
    except Exception as exc:
        metric_notes.append(f"Silhouette unavailable: {exc}")

    try:
        dbi_val = float(davies_bouldin_score(X_eval, y_eval))
        if np.isfinite(dbi_val):
            dbi = dbi_val
    except Exception as exc:
        metric_notes.append(f"Davies–Bouldin unavailable: {exc}")

    try:
        ch_val = float(calinski_harabasz_score(X_eval, y_eval))
        if np.isfinite(ch_val):
            ch = ch_val
    except Exception as exc:
        metric_notes.append(f"Calinski–Harabasz unavailable: {exc}")

    valid = any(v is not None for v in (sil, dbi, ch))
    if metric_notes:
        warnings_out.extend(metric_notes)

    note = "; ".join(metric_notes) if metric_notes else (
        f"Computed in {X_eval.shape[1]}-dimensional numerical sensor feature space "
        f"across {n_eval} sample(s) in {n_clusters} cluster(s)."
    )

    return InternalClusteringMetrics(
        valid=valid,
        distance_metric="euclidean",
        evaluated_sample_count=n_eval,
        excluded_noise_count=excluded_noise,
        silhouette_score=sil,
        davies_bouldin_index=dbi,
        calinski_harabasz_index=ch,
        note=note,
    ), warnings_out


# ─────────────────────────────────────────────────────────────────
# Label-assisted category evaluation & post-hoc contingency
# ─────────────────────────────────────────────────────────────────

def _compute_category_evaluation(
    X: np.ndarray,
    category_labels: list[str],
    category_column: str | None,
) -> tuple[CategorySeparationMetrics, list[str]]:
    """
    Compute category sample distribution and category-wise internal metrics in
    the numerical sensor feature space.  Clearly flagged as label-assisted.
    """
    warnings_out: list[str] = []

    if not category_labels or category_column is None:
        msg = (
            "Dataset has no category column assigned. Category-level separation "
            "evaluation and cluster-category comparison were skipped."
        )
        warnings_out.append(msg)
        return CategorySeparationMetrics(
            available=False,
            category_column=None,
            n_categories=0,
            category_counts={},
            valid=False,
            note=msg,
        ), warnings_out

    counts = dict(sorted(Counter(category_labels).items()))
    non_empty_mask = np.array([bool(lbl and lbl.strip()) for lbl in category_labels], dtype=bool)
    if not non_empty_mask.all():
        n_blank = int((~non_empty_mask).sum())
        warnings_out.append(
            f"{n_blank} sample(s) have empty category labels and were excluded "
            "from label-assisted category validity metrics."
        )

    X_cat = X[non_empty_mask]
    y_cat_raw = [lbl for lbl, keep in zip(category_labels, non_empty_mask) if keep]
    unique_cats = sorted(set(y_cat_raw))
    n_cats = len(unique_cats)

    if n_cats < 2:
        msg = (
            f"Only {n_cats} distinct category label present; at least 2 categories "
            "are required for category-level separation metrics."
        )
        warnings_out.append(msg)
        return CategorySeparationMetrics(
            available=True,
            category_column=category_column,
            n_categories=n_cats,
            category_counts=counts,
            valid=False,
            note=msg,
        ), warnings_out

    cat_to_idx = {cat: idx for idx, cat in enumerate(unique_cats)}
    y_cat = np.array([cat_to_idx[lbl] for lbl in y_cat_raw], dtype=int)
    cat_metrics, cat_warnings = _safe_internal_metrics(X_cat, y_cat, exclude_noise=False)
    warnings_out.extend(cat_warnings)

    note = (
        "Label-assisted evaluation only: computed in the numerical sensor feature space "
        "grouped by known botanical categories. Not a supervised classification metric."
    )
    if not cat_metrics.valid and cat_metrics.note:
        note = f"{note} ({cat_metrics.note})"

    return CategorySeparationMetrics(
        available=True,
        category_column=category_column,
        n_categories=n_cats,
        category_counts=counts,
        valid=cat_metrics.valid,
        silhouette_score=cat_metrics.silhouette_score,
        davies_bouldin_index=cat_metrics.davies_bouldin_index,
        calinski_harabasz_index=cat_metrics.calinski_harabasz_index,
        note=note,
    ), warnings_out


def _compute_contingency_analysis(
    cluster_labels: np.ndarray,
    category_labels: list[str],
) -> ContingencyAgreementResult:
    """
    Build post-hoc descriptive contingency table (clusters x categories) and
    compute ARI, NMI, homogeneity, completeness, and V-measure.
    """
    if not category_labels:
        return ContingencyAgreementResult(
            available=False,
            cluster_names=[],
            category_names=[],
            matrix=[],
            note="No category column available for post-hoc cluster-category comparison.",
        )

    cluster_ids_sorted = sorted(
        {int(c) for c in cluster_labels.tolist()},
        key=lambda c: (1, 0) if c == -1 else (0, c),
    )
    cluster_names = [
        "Noise (-1)" if cid == -1 else f"Cluster {cid}"
        for cid in cluster_ids_sorted
    ]
    category_names = sorted({lbl if lbl else "(missing)" for lbl in category_labels})

    cat_list = [lbl if lbl else "(missing)" for lbl in category_labels]
    c_idx = {cid: i for i, cid in enumerate(cluster_ids_sorted)}
    k_idx = {cat: j for j, cat in enumerate(category_names)}

    matrix = [[0 for _ in category_names] for _ in cluster_ids_sorted]
    for cl, cat in zip(cluster_labels.tolist(), cat_list):
        matrix[c_idx[int(cl)]][k_idx[cat]] += 1

    ari  = float(adjusted_rand_score(cat_list, cluster_labels))
    nmi  = float(normalized_mutual_info_score(cat_list, cluster_labels))
    hom  = float(homogeneity_score(cat_list, cluster_labels))
    comp = float(completeness_score(cat_list, cluster_labels))
    vm   = float(v_measure_score(cat_list, cluster_labels))

    return ContingencyAgreementResult(
        available=True,
        cluster_names=cluster_names,
        category_names=category_names,
        matrix=matrix,
        adjusted_rand_index=ari if np.isfinite(ari) else None,
        normalized_mutual_info=nmi if np.isfinite(nmi) else None,
        homogeneity=hom if np.isfinite(hom) else None,
        completeness=comp if np.isfinite(comp) else None,
        v_measure=vm if np.isfinite(vm) else None,
        note=(
            "Post-hoc descriptive alignment between unsupervised clusters and known "
            "botanical categories. Category labels did not enter clustering, and these "
            "indices are not classification accuracy or supervised predictions."
        ),
    )


# ─────────────────────────────────────────────────────────────────
# Compatible saved PCA / t-SNE embedding attachment
# ─────────────────────────────────────────────────────────────────

def _align_embedding_rows(
    bundle_sample_ids: list[str],
    exp_sample_ids: list[str],
    coords: list[list[float]],
) -> list[list[float]] | None:
    """
    Align 2D coordinates strictly by unique sample_id.
    Returns None if sets do not match 1-to-1 or contain duplicates.
    """
    if len(exp_sample_ids) != len(coords):
        return None
    if len(set(exp_sample_ids)) != len(exp_sample_ids):
        return None
    if len(set(bundle_sample_ids)) != len(bundle_sample_ids):
        return None
    if set(exp_sample_ids) != set(bundle_sample_ids):
        return None

    by_id = {sid: [float(row[0]), float(row[1])] for sid, row in zip(exp_sample_ids, coords)}
    return [by_id[sid] for sid in bundle_sample_ids]


async def _resolve_pca_attachment(
    req: EvaluationRunRequest,
    bundle: FeatureBundle,
    db: AsyncSession,
) -> PcaEmbeddingAttachment:
    if req.pca_experiment_id:
        res = await db.execute(
            select(PcaExperiment).where(PcaExperiment.id == req.pca_experiment_id)
        )
        exp = res.scalar_one_or_none()
        if exp is None:
            raise LookupError(f"PCA experiment '{req.pca_experiment_id}' not found.")
        if exp.input_type != req.input_type or exp.input_id != req.input_id:
            raise ValueError(
                f"PCA experiment '{exp.id}' does not match selected input "
                f"({req.input_type}:{req.input_id})."
            )
        if json.loads(exp.feature_columns) != bundle.feature_columns:
            raise ValueError(
                f"PCA experiment '{exp.id}' used different feature columns than the evaluation."
            )
        if exp.n_components < 2:
            raise ValueError(f"PCA experiment '{exp.id}' has fewer than 2 components.")
        exp_sids = json.loads(exp.sample_ids)
        aligned = _align_embedding_rows(bundle.sample_ids, exp_sids, json.loads(exp.scores))
        if aligned is None:
            raise ValueError(
                f"PCA experiment '{exp.id}' sample_ids do not align 1-to-1 with the dataset."
            )
        return PcaEmbeddingAttachment(
            available=True,
            experiment_id=exp.id,
            experiment_name=exp.experiment_name,
            n_components=exp.n_components,
            explained_variance_ratio=[float(v) for v in json.loads(exp.explained_variance_ratio)],
            sample_ids=list(bundle.sample_ids),
            coordinates_2d=aligned,
        )

    if not req.include_compatible_embeddings:
        return PcaEmbeddingAttachment(
            available=False,
            reason="Embedding attachment disabled by request.",
        )

    stmt = (
        select(PcaExperiment)
        .where(
            PcaExperiment.input_type == req.input_type,
            PcaExperiment.input_id == req.input_id,
        )
        .order_by(PcaExperiment.created_at.desc())
    )
    rows = (await db.execute(stmt)).scalars().all()
    for exp in rows:
        if exp.n_components < 2:
            continue
        if json.loads(exp.feature_columns) != bundle.feature_columns:
            continue
        exp_sids = json.loads(exp.sample_ids)
        aligned = _align_embedding_rows(bundle.sample_ids, exp_sids, json.loads(exp.scores))
        if aligned is not None:
            return PcaEmbeddingAttachment(
                available=True,
                experiment_id=exp.id,
                experiment_name=exp.experiment_name,
                n_components=exp.n_components,
                explained_variance_ratio=[float(v) for v in json.loads(exp.explained_variance_ratio)],
                sample_ids=list(bundle.sample_ids),
                coordinates_2d=aligned,
            )

    return PcaEmbeddingAttachment(
        available=False,
        reason=(
            "No compatible saved PCA experiment found for this dataset and feature set. "
            "Coordinates are not fabricated or automatically recomputed."
        ),
    )


async def _resolve_tsne_attachment(
    req: EvaluationRunRequest,
    bundle: FeatureBundle,
    db: AsyncSession,
) -> TsneEmbeddingAttachment:
    if req.tsne_experiment_id:
        res = await db.execute(
            select(TsneExperiment).where(TsneExperiment.id == req.tsne_experiment_id)
        )
        exp = res.scalar_one_or_none()
        if exp is None:
            raise LookupError(f"t-SNE experiment '{req.tsne_experiment_id}' not found.")
        if exp.input_type != req.input_type or exp.input_id != req.input_id:
            raise ValueError(
                f"t-SNE experiment '{exp.id}' does not match selected input "
                f"({req.input_type}:{req.input_id})."
            )
        if json.loads(exp.feature_columns) != bundle.feature_columns:
            raise ValueError(
                f"t-SNE experiment '{exp.id}' used different feature columns than the evaluation."
            )
        if exp.n_components != 2:
            raise ValueError(
                f"t-SNE experiment '{exp.id}' is {exp.n_components}D; 2D embedding required."
            )
        exp_sids = json.loads(exp.sample_ids)
        aligned = _align_embedding_rows(bundle.sample_ids, exp_sids, json.loads(exp.embedding))
        if aligned is None:
            raise ValueError(
                f"t-SNE experiment '{exp.id}' sample_ids do not align 1-to-1 with the dataset."
            )
        return TsneEmbeddingAttachment(
            available=True,
            experiment_id=exp.id,
            experiment_name=exp.experiment_name,
            perplexity=exp.perplexity,
            learning_rate=exp.learning_rate,
            max_iter=exp.max_iter,
            random_state=exp.random_state,
            sample_ids=list(bundle.sample_ids),
            coordinates_2d=aligned,
        )

    if not req.include_compatible_embeddings:
        return TsneEmbeddingAttachment(
            available=False,
            reason="Embedding attachment disabled by request.",
        )

    stmt = (
        select(TsneExperiment)
        .where(
            TsneExperiment.input_type == req.input_type,
            TsneExperiment.input_id == req.input_id,
        )
        .order_by(TsneExperiment.created_at.desc())
    )
    rows = (await db.execute(stmt)).scalars().all()
    for exp in rows:
        if exp.n_components != 2:
            continue
        if json.loads(exp.feature_columns) != bundle.feature_columns:
            continue
        exp_sids = json.loads(exp.sample_ids)
        aligned = _align_embedding_rows(bundle.sample_ids, exp_sids, json.loads(exp.embedding))
        if aligned is not None:
            return TsneEmbeddingAttachment(
                available=True,
                experiment_id=exp.id,
                experiment_name=exp.experiment_name,
                perplexity=exp.perplexity,
                learning_rate=exp.learning_rate,
                max_iter=exp.max_iter,
                random_state=exp.random_state,
                sample_ids=list(bundle.sample_ids),
                coordinates_2d=aligned,
            )

    return TsneEmbeddingAttachment(
        available=False,
        reason=(
            "No compatible saved 2D t-SNE experiment found for this dataset and feature set. "
            "Coordinates are not fabricated or automatically recomputed."
        ),
    )


# ─────────────────────────────────────────────────────────────────
# Shared loader & core runner
# ─────────────────────────────────────────────────────────────────

async def _load_bundle_and_provenance(
    req: EvaluationRunRequest,
    db: AsyncSession,
) -> tuple[FeatureBundle, str | None, dict[str, Any] | None]:
    if req.input_type == "raw_dataset":
        bundle = await load_raw_dataset(req.input_id, req.feature_columns, db)
        return bundle, req.input_id, None

    if req.input_type == "processed_dataset":
        bundle = await load_processed_dataset(req.input_id, req.feature_columns, db)
        res = await db.execute(
            select(ProcessedDataset).where(ProcessedDataset.id == req.input_id)
        )
        proc = res.scalar_one_or_none()
        source_id = proc.source_dataset_id if proc else None
        proc_cfg = None
        if proc and proc.pipeline_config:
            try:
                proc_cfg = json.loads(proc.pipeline_config)
            except (json.JSONDecodeError, TypeError):
                proc_cfg = None
        return bundle, source_id, proc_cfg

    raise ValueError(
        f"Unknown input_type '{req.input_type}'. Must be 'raw_dataset' or 'processed_dataset'."
    )


async def _compute_evaluation(
    req: EvaluationRunRequest,
    db: AsyncSession,
) -> EvaluationResult:
    bundle, source_dataset_id, proc_cfg = await _load_bundle_and_provenance(req, db)
    warnings_out = list(bundle.warnings)

    X = bundle.feature_matrix
    labels, algo_params, algo_warnings = _run_clustering(X, req)
    warnings_out.extend(algo_warnings)

    exclude_noise = req.algorithm == "dbscan"
    internal_metrics, metric_warnings = _safe_internal_metrics(
        X, labels, exclude_noise=exclude_noise
    )
    warnings_out.extend(metric_warnings)

    category_eval, cat_warnings = _compute_category_evaluation(
        X, bundle.category_labels, bundle.category_column
    )
    warnings_out.extend(cat_warnings)

    contingency = _compute_contingency_analysis(labels, bundle.category_labels)

    pca_att = await _resolve_pca_attachment(req, bundle, db)
    tsne_att = await _resolve_tsne_attachment(req, bundle, db)

    labels_list = [int(v) for v in labels.tolist()]
    n_noise = int(sum(1 for v in labels_list if v == -1))
    n_samples = int(X.shape[0])
    noise_pct = round(n_noise / n_samples * 100.0, 2) if n_samples > 0 else 0.0
    unique_non_noise = sorted({v for v in labels_list if v != -1})

    counts_counter = Counter(labels_list)
    cluster_counts: dict[str, int] = {
        ("Noise (-1)" if cid == -1 else f"Cluster {cid}"): counts_counter[cid]
        for cid in sorted(counts_counter.keys(), key=lambda c: (1, 0) if c == -1 else (0, c))
    }

    return EvaluationResult(
        experiment_id=None,
        experiment_name=req.experiment_name,
        input_type=req.input_type,
        input_id=req.input_id,
        source_dataset_id=source_dataset_id,
        source_filename=bundle.source_filename,
        preprocessing_summary=bundle.preprocessing_summary,
        preprocessing_config=proc_cfg,
        n_samples=n_samples,
        n_features=int(X.shape[1]),
        feature_columns=list(bundle.feature_columns),
        sample_ids=list(bundle.sample_ids),
        category_labels=list(bundle.category_labels),
        category_column=bundle.category_column,
        algorithm=req.algorithm,
        algorithm_params=algo_params,
        cluster_labels=labels_list,
        n_clusters_found=len(unique_non_noise),
        n_noise_samples=n_noise,
        noise_percentage=noise_pct,
        cluster_counts=cluster_counts,
        internal_metrics=internal_metrics,
        category_evaluation=category_eval,
        contingency_analysis=contingency,
        embeddings=EvaluationEmbeddings(pca=pca_att, tsne=tsne_att),
        warnings=warnings_out,
        sklearn_version=sklearn.__version__,
        created_at=None,
    )


# ─────────────────────────────────────────────────────────────────
# Public API: run / save / list / get / delete
# ─────────────────────────────────────────────────────────────────

async def run_evaluation(
    req: EvaluationRunRequest,
    db: AsyncSession,
) -> EvaluationResult:
    """Compute category separation and clustering transiently without saving."""
    return await _compute_evaluation(req, db)


async def save_evaluation(
    req: EvaluationRunRequest,
    db: AsyncSession,
) -> EvaluationResult:
    """Compute and persist an EvaluationExperiment record."""
    computed = await _compute_evaluation(req, db)

    record = EvaluationExperiment(
        experiment_name=computed.experiment_name,
        input_type=computed.input_type,
        input_id=computed.input_id,
        source_dataset_id=computed.source_dataset_id,
        source_filename=computed.source_filename,
        preprocessing_summary=computed.preprocessing_summary,
        preprocessing_config=(
            json.dumps(computed.preprocessing_config)
            if computed.preprocessing_config is not None
            else None
        ),
        n_samples=computed.n_samples,
        n_features=computed.n_features,
        feature_columns=json.dumps(computed.feature_columns),
        sample_ids=json.dumps(computed.sample_ids),
        category_labels=json.dumps(computed.category_labels),
        category_column=computed.category_column,
        algorithm=computed.algorithm,
        algorithm_params=json.dumps(computed.algorithm_params),
        cluster_labels=json.dumps(computed.cluster_labels),
        n_clusters_found=computed.n_clusters_found,
        n_noise_samples=computed.n_noise_samples,
        internal_metrics=computed.internal_metrics.model_dump_json(),
        category_evaluation=computed.category_evaluation.model_dump_json(),
        contingency_analysis=computed.contingency_analysis.model_dump_json(),
        pca_experiment_id=computed.embeddings.pca.experiment_id,
        tsne_experiment_id=computed.embeddings.tsne.experiment_id,
        embedding_data=computed.embeddings.model_dump_json(),
        warnings=json.dumps(computed.warnings),
        sklearn_version=computed.sklearn_version,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)

    return computed.model_copy(
        update={
            "experiment_id": record.id,
            "created_at":    record.created_at,
        }
    )


async def list_experiments(
    db: AsyncSession,
    source_id: str | None = None,
    input_type: str | None = None,
    algorithm: str | None = None,
) -> list[EvaluationExperimentSummary]:
    """List saved evaluation experiments ordered most recent first."""
    stmt = select(EvaluationExperiment).order_by(EvaluationExperiment.created_at.desc())
    if source_id is not None:
        stmt = stmt.where(EvaluationExperiment.input_id == source_id)
    if input_type is not None:
        stmt = stmt.where(EvaluationExperiment.input_type == input_type)
    if algorithm is not None:
        stmt = stmt.where(EvaluationExperiment.algorithm == algorithm)

    rows = (await db.execute(stmt)).scalars().all()
    return [EvaluationExperimentSummary.model_validate(r) for r in rows]


async def get_experiment(
    experiment_id: str,
    db: AsyncSession,
) -> EvaluationResult:
    """
    Retrieve a saved EvaluationExperiment directly from stored JSON results.
    Never reruns clustering or dimensionality reduction.
    """
    exp = await _get_or_404(experiment_id, db)

    cluster_labels = json.loads(exp.cluster_labels)
    n_samples = exp.n_samples
    n_noise = exp.n_noise_samples
    noise_pct = round(n_noise / n_samples * 100.0, 2) if n_samples > 0 else 0.0
    counts_counter = Counter(cluster_labels)
    cluster_counts = {
        ("Noise (-1)" if cid == -1 else f"Cluster {cid}"): counts_counter[cid]
        for cid in sorted(counts_counter.keys(), key=lambda c: (1, 0) if c == -1 else (0, c))
    }

    return EvaluationResult(
        experiment_id=exp.id,
        experiment_name=exp.experiment_name,
        input_type=exp.input_type,  # type: ignore[arg-type]
        input_id=exp.input_id,
        source_dataset_id=exp.source_dataset_id,
        source_filename=exp.source_filename,
        preprocessing_summary=exp.preprocessing_summary,
        preprocessing_config=(
            json.loads(exp.preprocessing_config)
            if exp.preprocessing_config
            else None
        ),
        n_samples=n_samples,
        n_features=exp.n_features,
        feature_columns=json.loads(exp.feature_columns),
        sample_ids=json.loads(exp.sample_ids),
        category_labels=json.loads(exp.category_labels),
        category_column=exp.category_column,
        algorithm=exp.algorithm,  # type: ignore[arg-type]
        algorithm_params=json.loads(exp.algorithm_params),
        cluster_labels=cluster_labels,
        n_clusters_found=exp.n_clusters_found,
        n_noise_samples=n_noise,
        noise_percentage=noise_pct,
        cluster_counts=cluster_counts,
        internal_metrics=InternalClusteringMetrics.model_validate_json(exp.internal_metrics),
        category_evaluation=CategorySeparationMetrics.model_validate_json(exp.category_evaluation),
        contingency_analysis=ContingencyAgreementResult.model_validate_json(exp.contingency_analysis),
        embeddings=EvaluationEmbeddings.model_validate_json(exp.embedding_data),
        warnings=json.loads(exp.warnings),
        sklearn_version=exp.sklearn_version,
        created_at=exp.created_at,
    )


async def delete_experiment(
    experiment_id: str,
    db: AsyncSession,
) -> str:
    """Delete only the EvaluationExperiment record."""
    await _get_or_404(experiment_id, db)
    await db.execute(
        delete(EvaluationExperiment).where(EvaluationExperiment.id == experiment_id)
    )
    await db.commit()
    return experiment_id


async def _get_or_404(
    experiment_id: str,
    db: AsyncSession,
) -> EvaluationExperiment:
    result = await db.execute(
        select(EvaluationExperiment).where(EvaluationExperiment.id == experiment_id)
    )
    exp = result.scalar_one_or_none()
    if exp is None:
        raise LookupError(f"Evaluation experiment '{experiment_id}' not found.")
    return exp
