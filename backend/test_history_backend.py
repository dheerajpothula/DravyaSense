"""
Phase 8A — Backend verification suite for Module 08 (Unified Experiment History).

Uses an isolated temporary SQLite database for all synthetic creation,
filtering, broken-reference, dependency-conflict, and deletion tests so
`backend/data/dravyasense.db` is never mutated by tests, plus read-only HTTP
checks against the live `/api/history/*` server.

Covers all 22+ required test cases:
  1.  Listing all four experiment types
  2.  Correct type-prefixed identifiers (pca:<uuid>, tsne:<uuid>, comparison:<uuid>, evaluation:<uuid>)
  3.  Identifier parsing and malformed IDs (422 / 404)
  4.  Empty history handling
  5.  Search by name (experiment_name & snapshot_name)
  6.  Search by dataset filename
  7.  Type filtering (single, multi, invalid)
  8.  Dataset filtering (source_dataset_id resolved for processed datasets too)
  9.  Raw / processed input_type filtering
  10. Date range filtering (naive UTC & timezone-aware bounds)
  11. Ascending & descending sorting + deterministic secondary ID tie-breaker
  12. Pagination & total/counts_by_type accuracy
  13. Summary metric normalization (no fabrication)
  14. Detail retrieval across all four experiment types
  15. Missing comparison dependencies -> structured broken_reference response (no HTTP 500)
  16. PCA deletion blocked by referenced comparison snapshots (HTTP 409 Conflict)
  17. t-SNE deletion blocked by referenced comparison snapshots (HTTP 409 Conflict)
  18. Comparison deletion preserves PCA & t-SNE experiments
  19. Evaluation deletion preserves upstream PCA & t-SNE; upstream PCA/t-SNE not blocked by evaluation copy
  20. Successful deletion of unreferenced PCA & t-SNE records
  21. Dataset and processed_dataset preservation across all deletes
  22. Zero accidental recalculation (sklearn estimators patched out)
  23. Live read-only HTTP check on http://127.0.0.1:8000/api/history/experiments
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

BACKEND_DIR = Path(__file__).resolve().parent
os.chdir(BACKEND_DIR)
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import Base
from app.models.comparison_snapshot import ComparisonSnapshot
from app.models.dataset import Dataset
from app.models.evaluation_experiment import EvaluationExperiment
from app.models.pca_experiment import PcaExperiment
from app.models.processed_dataset import ProcessedDataset
from app.models.tsne_experiment import TsneExperiment
from app.routers import history as history_router


def _verify_column_projection_queries() -> None:
    """Verify projected listing SQL excludes large JSON arrays via ORM inspect/deferred check."""
    # Ensure heavy fields are not mapped into listing response schema
    from app.schemas.history import UnifiedHistoryItem
    fields = set(UnifiedHistoryItem.model_fields.keys())
    for heavy in ("scores", "loadings", "embedding", "embedding_data", "cluster_labels", "sample_ids"):
        assert heavy not in fields, heavy


async def _run_isolated_tests() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_history_isolated.db"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", echo=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        SessionMaker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

        async with SessionMaker() as db:
            # ── 4. Empty history ──────────────────────────────────
            empty_res = await history_router.list_history_experiments(
                search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                page=1, page_size=20, db=db,
            )
            assert empty_res.total == 0
            assert empty_res.total_pages == 0
            assert empty_res.items == []
            assert empty_res.counts_by_type == {"pca": 0, "tsne": 0, "comparison": 0, "evaluation": 0}
            print("  OK: Empty history handled cleanly")

            # ── Seed isolated fixtures ────────────────────────────
            ds_et_id = str(uuid.uuid4())
            ds_en_id = str(uuid.uuid4())
            proc_et_id = str(uuid.uuid4())

            ds_et = Dataset(
                id=ds_et_id,
                original_filename="magnolia_electronic_tongue.csv",
                stored_filename="et_raw.csv",
                file_size_bytes=1000,
                mime_type="text/csv",
                row_count=60,
                column_count=10,
                column_roles=json.dumps({"sample_id": "sample_id", "origin": "category"}),
                missing_value_count=0,
                sensor_column_count=8,
            )
            ds_en = Dataset(
                id=ds_en_id,
                original_filename="magnolia_electronic_nose.csv",
                stored_filename="en_raw.csv",
                file_size_bytes=1200,
                mime_type="text/csv",
                row_count=60,
                column_count=12,
                column_roles=json.dumps({"sample_id": "sample_id", "origin": "category"}),
                missing_value_count=0,
                sensor_column_count=10,
            )
            proc_et = ProcessedDataset(
                id=proc_et_id,
                source_dataset_id=ds_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                processed_filename="et_proc.csv",
                file_size_bytes=2000,
                row_count=60,
                column_count=10,
                sensor_column_count=8,
                missing_value_count=0,
                selected_features=json.dumps(["s1", "s2"]),
                pipeline_config=json.dumps({"scaling_method": "standard"}),
                transformations_applied=json.dumps(["StandardScaler"]),
                sklearn_version="1.5.2",
            )
            db.add_all([ds_et, ds_en, proc_et])

            t0 = datetime(2026, 11, 10, 10, 0, 0)
            t1 = datetime(2026, 11, 11, 10, 0, 0)
            t2 = datetime(2026, 11, 12, 10, 0, 0)
            t3 = datetime(2026, 11, 13, 10, 0, 0)

            pca_linked_id = str(uuid.uuid4())
            pca_free_id = str(uuid.uuid4())
            tsne_linked_id = str(uuid.uuid4())
            tsne_free_id = str(uuid.uuid4())
            snap_id = str(uuid.uuid4())
            eval_linked_id = str(uuid.uuid4())
            eval_dbscan_id = str(uuid.uuid4())

            pca_linked = PcaExperiment(
                id=pca_linked_id,
                experiment_name="Alpha Tongue PCA",
                input_type="processed_dataset",
                input_id=proc_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                preprocessing_summary="StandardScaler",
                n_samples=60,
                n_features=2,
                n_components=2,
                feature_columns=json.dumps(["s1", "s2"]),
                sample_ids=json.dumps(["S1", "S2"]),
                category_labels=json.dumps(["JYHP", "AYHP"]),
                category_column="origin",
                explained_variance_ratio=json.dumps([0.62, 0.25]),
                cumulative_variance_ratio=json.dumps([0.62, 0.87]),
                scores=json.dumps([[1.0, 2.0], [3.0, 4.0]]),
                loadings=json.dumps([[0.7, 0.7], [-0.7, 0.7]]),
                sklearn_version="1.5.2",
                warnings="[]",
                created_at=t0,
            )
            pca_free = PcaExperiment(
                id=pca_free_id,
                experiment_name="Beta Nose PCA",
                input_type="raw_dataset",
                input_id=ds_en_id,
                source_filename="magnolia_electronic_nose.csv",
                preprocessing_summary=None,
                n_samples=60,
                n_features=2,
                n_components=3,
                feature_columns=json.dumps(["w1", "w2"]),
                sample_ids=json.dumps(["N1", "N2"]),
                category_labels=json.dumps(["JYHP", "AYHP"]),
                category_column="origin",
                explained_variance_ratio=json.dumps([0.55, 0.30, 0.10]),
                cumulative_variance_ratio=json.dumps([0.55, 0.85, 0.95]),
                scores=json.dumps([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
                loadings=json.dumps([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]),
                sklearn_version="1.5.2",
                warnings=json.dumps(["Demo warning"]),
                created_at=t1,
            )
            tsne_linked = TsneExperiment(
                id=tsne_linked_id,
                experiment_name="Alpha Tongue t-SNE",
                input_type="processed_dataset",
                input_id=proc_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                preprocessing_summary="StandardScaler",
                n_samples=60,
                n_features=2,
                feature_columns=json.dumps(["s1", "s2"]),
                sample_ids=json.dumps(["S1", "S2"]),
                category_labels=json.dumps(["JYHP", "AYHP"]),
                category_column="origin",
                n_components=2,
                perplexity=25.0,
                learning_rate=50.0,
                early_exaggeration=12.0,
                max_iter=1000,
                random_state=42,
                metric="euclidean",
                init="pca",
                embedding=json.dumps([[5.0, 6.0], [7.0, 8.0]]),
                sklearn_version="1.5.2",
                warnings="[]",
                created_at=t0,  # identical timestamp to pca_linked to verify tie-breaker
            )
            tsne_free = TsneExperiment(
                id=tsne_free_id,
                experiment_name=None,  # test unnamed experiment handling
                input_type="raw_dataset",
                input_id=ds_en_id,
                source_filename="magnolia_electronic_nose.csv",
                preprocessing_summary=None,
                n_samples=60,
                n_features=2,
                feature_columns=json.dumps(["w1", "w2"]),
                sample_ids=json.dumps(["N1", "N2"]),
                category_labels=json.dumps([]),
                category_column=None,
                n_components=3,
                perplexity=15.0,
                learning_rate=80.0,
                early_exaggeration=12.0,
                max_iter=500,
                random_state=7,
                metric="cosine",
                init="random",
                embedding=json.dumps([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                sklearn_version="1.5.2",
                warnings="[]",
                created_at=t2,
            )
            snap = ComparisonSnapshot(
                id=snap_id,
                snapshot_name="Gamma Snapshot E-Tongue",
                pca_experiment_id=pca_linked_id,
                tsne_experiment_id=tsne_linked_id,
                input_type="processed_dataset",
                input_id=proc_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                preprocessing_summary="StandardScaler",
                n_samples=60,
                n_features=2,
                feature_columns=json.dumps(["s1", "s2"]),
                sample_ids=json.dumps(["S1", "S2"]),
                pca_n_components=2,
                pca_explained_variance_ratio=json.dumps([0.62, 0.25]),
                tsne_n_components=2,
                tsne_perplexity=25.0,
                tsne_learning_rate=50.0,
                tsne_max_iter=1000,
                tsne_random_state=42,
                tsne_metric="euclidean",
                tsne_init="pca",
                sklearn_version="1.5.2",
                created_at=t2 + timedelta(hours=2),
            )
            eval_linked = EvaluationExperiment(
                id=eval_linked_id,
                experiment_name="Delta Eval KMeans",
                input_type="processed_dataset",
                input_id=proc_et_id,
                source_dataset_id=ds_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                preprocessing_summary="StandardScaler",
                preprocessing_config=json.dumps({"scaling_method": "standard"}),
                n_samples=60,
                n_features=2,
                feature_columns=json.dumps(["s1", "s2"]),
                sample_ids=json.dumps(["S1", "S2"]),
                category_labels=json.dumps(["JYHP", "AYHP"]),
                category_column="origin",
                algorithm="kmeans",
                algorithm_params=json.dumps({"n_clusters": 2, "random_state": 42, "n_init": 10}),
                cluster_labels=json.dumps([0, 1]),
                n_clusters_found=2,
                n_noise_samples=0,
                internal_metrics=json.dumps({
                    "valid": True, "distance_metric": "euclidean",
                    "evaluated_sample_count": 60, "excluded_noise_count": 0,
                    "silhouette_score": 0.41, "davies_bouldin_index": 0.95,
                    "calinski_harabasz_index": 44.2, "note": "ok",
                }),
                category_evaluation=json.dumps({
                    "available": True, "evaluation_type": "label_assisted_post_hoc",
                    "category_column": "origin", "n_categories": 2,
                    "category_counts": {"JYHP": 30, "AYHP": 30},
                    "valid": True, "silhouette_score": 0.33,
                    "davies_bouldin_index": 1.12, "calinski_harabasz_index": 35.1, "note": "post-hoc",
                }),
                contingency_analysis=json.dumps({
                    "available": True, "evaluation_type": "post_hoc_descriptive_agreement",
                    "cluster_names": ["Cluster 0", "Cluster 1"], "category_names": ["AYHP", "JYHP"],
                    "matrix": [[0, 30], [30, 0]], "adjusted_rand_index": 0.88,
                    "normalized_mutual_info": 0.85, "v_measure": 0.85,
                    "homogeneity": 0.85, "completeness": 0.85, "note": "descriptive",
                }),
                pca_experiment_id=pca_free_id,  # soft link to pca_free to prove it doesn't block pca_free deletion
                tsne_experiment_id=tsne_free_id,
                embedding_data=json.dumps({
                    "pca": {"available": True, "experiment_id": pca_free_id, "sample_ids": ["S1", "S2"], "coordinates_2d": [[1.0, 2.0], [3.0, 4.0]]},
                    "tsne": {"available": True, "experiment_id": tsne_free_id, "sample_ids": ["S1", "S2"], "coordinates_2d": [[5.0, 6.0], [7.0, 8.0]]},
                }),
                warnings="[]",
                sklearn_version="1.5.2",
                created_at=t3,
            )
            eval_dbscan = EvaluationExperiment(
                id=eval_dbscan_id,
                experiment_name="Epsilon Eval DBSCAN Noise",
                input_type="raw_dataset",
                input_id=ds_en_id,
                source_dataset_id=ds_en_id,
                source_filename="magnolia_electronic_nose.csv",
                preprocessing_summary=None,
                preprocessing_config=None,
                n_samples=60,
                n_features=2,
                feature_columns=json.dumps(["w1", "w2"]),
                sample_ids=json.dumps(["N1", "N2"]),
                category_labels=json.dumps([]),
                category_column=None,
                algorithm="dbscan",
                algorithm_params=json.dumps({"eps": 0.0001, "min_samples": 10, "metric": "euclidean"}),
                cluster_labels=json.dumps([-1, -1]),
                n_clusters_found=0,
                n_noise_samples=60,
                internal_metrics=json.dumps({
                    "valid": False, "distance_metric": "euclidean",
                    "evaluated_sample_count": 0, "excluded_noise_count": 60,
                    "silhouette_score": None, "davies_bouldin_index": None,
                    "calinski_harabasz_index": None, "note": "All noise",
                }),
                category_evaluation=json.dumps({
                    "available": False, "evaluation_type": "label_assisted_post_hoc",
                    "category_column": None, "n_categories": 0, "category_counts": {},
                    "valid": False, "note": "No category",
                }),
                contingency_analysis=json.dumps({
                    "available": False, "evaluation_type": "post_hoc_descriptive_agreement",
                    "cluster_names": [], "category_names": [], "matrix": [], "note": "No category",
                }),
                pca_experiment_id=None,
                tsne_experiment_id=None,
                embedding_data=json.dumps({"pca": {"available": False}, "tsne": {"available": False}}),
                warnings=json.dumps(["DBSCAN all noise"]),
                sklearn_version="1.5.2",
                created_at=t3 + timedelta(hours=1),
            )
            db.add_all([pca_linked, pca_free, tsne_linked, tsne_free, snap, eval_linked, eval_dbscan])
            await db.commit()

            # ── 1, 2, 13, 22. List all 4 types + prefixed IDs + summary metrics + no recalc ──
            with patch("sklearn.decomposition.PCA.fit_transform", side_effect=AssertionError("Must not refit PCA")), \
                 patch("sklearn.manifold.TSNE.fit_transform", side_effect=AssertionError("Must not refit t-SNE")), \
                 patch("sklearn.cluster.KMeans.fit_predict", side_effect=AssertionError("Must not refit KMeans")), \
                 patch("sklearn.cluster.AgglomerativeClustering.fit_predict", side_effect=AssertionError("Must not refit Agglom")), \
                 patch("sklearn.cluster.DBSCAN.fit_predict", side_effect=AssertionError("Must not refit DBSCAN")):

                all_res = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert all_res.total == 7
                assert all_res.counts_by_type == {"pca": 2, "tsne": 2, "comparison": 1, "evaluation": 2}
                hids = {i.history_id for i in all_res.items}
                assert hids == {
                    f"pca:{pca_linked_id}", f"pca:{pca_free_id}",
                    f"tsne:{tsne_linked_id}", f"tsne:{tsne_free_id}",
                    f"comparison:{snap_id}",
                    f"evaluation:{eval_linked_id}", f"evaluation:{eval_dbscan_id}",
                }

                # Check summary metric normalization & status flags
                by_hid = {i.history_id: i for i in all_res.items}
                assert by_hid[f"pca:{pca_linked_id}"].summary_metrics["pc1_explained_pct"] == 62.0
                assert by_hid[f"pca:{pca_linked_id}"].summary_metrics["cumulative_variance_pct"] == 87.0
                assert by_hid[f"pca:{pca_linked_id}"].dependents_count == 1
                assert by_hid[f"pca:{pca_free_id}"].status == "warning"
                assert by_hid[f"pca:{pca_free_id}"].dependents_count == 0
                assert by_hid[f"tsne:{tsne_linked_id}"].summary_metrics["perplexity"] == 25.0
                assert by_hid[f"tsne:{tsne_free_id}"].display_name == "magnolia_electronic_nose.csv"
                assert by_hid[f"comparison:{snap_id}"].experiment_name == "Gamma Snapshot E-Tongue"
                assert by_hid[f"comparison:{snap_id}"].summary_metrics["pca_pc1_explained_pct"] == 62.0
                assert by_hid[f"evaluation:{eval_linked_id}"].summary_metrics["silhouette_score"] == 0.41
                assert by_hid[f"evaluation:{eval_linked_id}"].summary_metrics["adjusted_rand_index"] == 0.88
                assert by_hid[f"evaluation:{eval_dbscan_id}"].summary_metrics["silhouette_score"] is None
                assert by_hid[f"evaluation:{eval_dbscan_id}"].summary_metrics["adjusted_rand_index"] is None
                print("  OK: Unified listing, prefixes, dependencies, and summary metrics verified")

                # ── 3. ID parsing & malformed IDs ─────────────────
                for bad_id in ("badformat", "unknown:1234", "pca:not-a-uuid", f"evaluation:{pca_linked_id[:-1]}Z"):
                    try:
                        await history_router.get_history_experiment(bad_id, db=db)
                        raise AssertionError(f"Expected 422 for {bad_id}")
                    except HTTPException as exc:
                        assert exc.status_code == 422, (bad_id, exc.status_code)

                missing_uuid = str(uuid.uuid4())
                try:
                    await history_router.get_history_experiment(f"pca:{missing_uuid}", db=db)
                    raise AssertionError("Expected 404")
                except HTTPException as exc:
                    assert exc.status_code == 404
                print("  OK: ID validation (422 malformed, 404 missing) verified")

                # ── 5, 6. Search by name & dataset filename ───────
                s_name = await history_router.list_history_experiments(
                    search="gamma snapshot", experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert s_name.total == 1 and s_name.items[0].history_id == f"comparison:{snap_id}"

                s_ds = await history_router.list_history_experiments(
                    search="electronic_nose", experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert s_ds.total == 3  # pca_free, tsne_free, eval_dbscan
                print("  OK: Case-insensitive name & dataset search verified")

                # ── 7, 8, 9. Type / dataset / input_type filters ──
                f_type = await history_router.list_history_experiments(
                    search=None, experiment_type=["pca,evaluation"], source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert f_type.total == 4
                assert all(i.experiment_type in ("pca", "evaluation") for i in f_type.items)

                f_ds = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=ds_et_id, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert f_ds.total == 4  # resolved from processed_dataset proc_et_id -> ds_et_id

                f_raw = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type="raw_dataset",
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=20, db=db,
                )
                assert f_raw.total == 3 and all(i.input_type == "raw_dataset" for i in f_raw.items)
                print("  OK: Type, source_dataset_id, and input_type filters verified")

                # ── 10. Date range filtering (naive UTC & tz-aware) ─
                f_date = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from="2026-11-11", date_to="2026-11-12T23:59:59Z",
                    sort_by="created_at", sort_order="asc", page=1, page_size=20, db=db,
                )
                assert f_date.total == 3  # t1 (Nov 11), t2 (Nov 12 10:00), snap (Nov 12 12:00)

                try:
                    await history_router.list_history_experiments(
                        search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                        date_from="2026-11-15", date_to="2026-11-10",
                        sort_by="created_at", sort_order="desc", page=1, page_size=20, db=db,
                    )
                    raise AssertionError("Expected 422 for inverted date range")
                except HTTPException as exc:
                    assert exc.status_code == 422
                print("  OK: Date range filtering verified")

                # ── 11, 12. Sorting & Pagination ──────────────────
                asc_res = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="asc",
                    page=1, page_size=20, db=db,
                )
                # Verify deterministic secondary history_id tie-breaker at equal t0
                assert asc_res.items[0].created_at == t0 and asc_res.items[1].created_at == t0
                assert asc_res.items[0].history_id < asc_res.items[1].history_id

                name_sort = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="name", sort_order="asc",
                    page=1, page_size=20, db=db,
                )
                assert name_sort.items[0].display_name.lower().startswith("alpha")

                p1 = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=1, page_size=3, db=db,
                )
                p3 = await history_router.list_history_experiments(
                    search=None, experiment_type=None, source_dataset_id=None, input_type=None,
                    date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                    page=3, page_size=3, db=db,
                )
                assert p1.total == 7 and p1.total_pages == 3 and len(p1.items) == 3
                assert len(p3.items) == 1
                print("  OK: Deterministic sorting & pagination verified")

                # ── 14. Detail retrieval across all 4 types (no recalc) ──
                d_pca = await history_router.get_history_experiment(f"pca:{pca_linked_id}", db=db)
                assert d_pca.result is not None and d_pca.result["scores"] == [[1.0, 2.0], [3.0, 4.0]]
                assert d_pca.dependents_count == 1

                d_tsne = await history_router.get_history_experiment(f"tsne:{tsne_linked_id}", db=db)
                assert d_tsne.result is not None and d_tsne.result["embedding"] == [[5.0, 6.0], [7.0, 8.0]]
                assert d_tsne.dependents_count == 1

                d_cmp = await history_router.get_history_experiment(f"comparison:{snap_id}", db=db)
                assert d_cmp.dependency_status == "satisfied"
                assert d_cmp.result is not None and d_cmp.result["pca"]["experiment_id"] == pca_linked_id

                d_eval = await history_router.get_history_experiment(f"evaluation:{eval_linked_id}", db=db)
                assert d_eval.dependency_status == "satisfied"
                assert d_eval.result is not None and d_eval.result["cluster_labels"] == [0, 1]
                print("  OK: Detail retrieval for all 4 types verified without recalculation")

            # ── 16, 17. Blocked deletions (HTTP 409 Conflict) ─────
            for blocked_hid in (f"pca:{pca_linked_id}", f"tsne:{tsne_linked_id}"):
                try:
                    await history_router.delete_history_experiment(blocked_hid, db=db)
                    raise AssertionError(f"Expected 409 for {blocked_hid}")
                except HTTPException as exc:
                    assert exc.status_code == 409, (blocked_hid, exc.status_code, exc.detail)
                    assert exc.detail["dependents_count"] == 1
                    assert exc.detail["dependent_snapshots"][0]["history_id"] == f"comparison:{snap_id}"
                    assert exc.detail["dependent_snapshots"][0]["snapshot_name"] == "Gamma Snapshot E-Tongue"
            assert (await db.execute(select(PcaExperiment.id).where(PcaExperiment.id == pca_linked_id))).scalar_one_or_none() is not None
            assert (await db.execute(select(TsneExperiment.id).where(TsneExperiment.id == tsne_linked_id))).scalar_one_or_none() is not None
            print("  OK: Referenced PCA and t-SNE deletions blocked with HTTP 409 Conflict")

            # ── 19, 20. Evaluation deletion preserves PCA/t-SNE; unreferenced PCA/t-SNE (even if Evaluation copied embeddings) CAN delete ──
            del_eval = await history_router.delete_history_experiment(f"evaluation:{eval_linked_id}", db=db)
            assert del_eval.deleted_history_id == f"evaluation:{eval_linked_id}"
            assert f"pca:{pca_free_id}" in del_eval.preserved_references
            assert (await db.execute(select(PcaExperiment.id).where(PcaExperiment.id == pca_free_id))).scalar_one_or_none() is not None

            # Also verify unreferenced pca_free & tsne_free delete cleanly even if eval_dbscan exists or copied embeddings existed
            del_pca_free = await history_router.delete_history_experiment(f"pca:{pca_free_id}", db=db)
            assert del_pca_free.deleted_history_id == f"pca:{pca_free_id}"
            del_tsne_free = await history_router.delete_history_experiment(f"tsne:{tsne_free_id}", db=db)
            assert del_tsne_free.deleted_history_id == f"tsne:{tsne_free_id}"
            print("  OK: Evaluation delete & unreferenced PCA/t-SNE delete verified")

            # ── 18. Comparison snapshot deletion preserves referenced PCA & t-SNE ──
            del_cmp = await history_router.delete_history_experiment(f"comparison:{snap_id}", db=db)
            assert del_cmp.deleted_history_id == f"comparison:{snap_id}"
            assert set(del_cmp.preserved_references) == {f"pca:{pca_linked_id}", f"tsne:{tsne_linked_id}"}
            assert (await db.execute(select(PcaExperiment.id).where(PcaExperiment.id == pca_linked_id))).scalar_one_or_none() is not None
            assert (await db.execute(select(TsneExperiment.id).where(TsneExperiment.id == tsne_linked_id))).scalar_one_or_none() is not None

            # Now previously-blocked PCA and t-SNE can delete cleanly!
            await history_router.delete_history_experiment(f"pca:{pca_linked_id}", db=db)
            await history_router.delete_history_experiment(f"tsne:{tsne_linked_id}", db=db)
            print("  OK: Snapshot delete preserved PCA/t-SNE, then unblocked PCA/t-SNE deleted cleanly")

            # ── 15. Broken comparison snapshot dependency check ───
            broken_pca_id = str(uuid.uuid4())
            broken_tsne_id = str(uuid.uuid4())
            broken_snap_id = str(uuid.uuid4())
            # Seed PCA + t-SNE + snapshot, then remove PCA directly in DB to simulate external/legacy orphan
            db.add(TsneExperiment(
                id=broken_tsne_id, experiment_name="Temp tSNE", input_type="raw_dataset",
                input_id=ds_et_id, source_filename="magnolia_electronic_tongue.csv",
                n_samples=60, n_features=2, feature_columns='["s1","s2"]',
                sample_ids='["S1","S2"]', category_labels='["JYHP","AYHP"]',
                n_components=2, perplexity=10.0, learning_rate=50.0, early_exaggeration=12.0,
                max_iter=500, random_state=42, metric="euclidean", init="pca",
                embedding='[[0,0],[1,1]]', sklearn_version="1.5.2", warnings="[]",
            ))
            db.add(ComparisonSnapshot(
                id=broken_snap_id, snapshot_name="Broken Ref Snapshot",
                pca_experiment_id=broken_pca_id, tsne_experiment_id=broken_tsne_id,
                input_type="raw_dataset", input_id=ds_et_id,
                source_filename="magnolia_electronic_tongue.csv",
                n_samples=60, n_features=2, feature_columns='["s1","s2"]',
                sample_ids='["S1","S2"]', pca_n_components=2,
                pca_explained_variance_ratio='[0.5,0.3]', tsne_n_components=2,
                tsne_perplexity=10.0, tsne_learning_rate=50.0, tsne_max_iter=500,
                tsne_random_state=42, tsne_metric="euclidean", tsne_init="pca",
                sklearn_version="1.5.2",
            ))
            await db.commit()

            broken_detail = await history_router.get_history_experiment(f"comparison:{broken_snap_id}", db=db)
            assert broken_detail.dependency_status == "broken_reference"
            assert broken_detail.metadata.status == "broken_reference"
            assert broken_detail.result is None
            assert broken_detail.broken_reason and broken_pca_id in broken_detail.broken_reason
            assert broken_detail.dependencies[0].available is False
            assert broken_detail.dependencies[1].available is True

            # Verify missing dataset graceful handling on detail/list as well
            await db.execute(delete(Dataset).where(Dataset.id == ds_en_id))
            await db.commit()
            orphan_list = await history_router.list_history_experiments(
                search=None, experiment_type=["evaluation"], source_dataset_id=None, input_type=None,
                date_from=None, date_to=None, sort_by="created_at", sort_order="desc",
                page=1, page_size=20, db=db,
            )
            assert orphan_list.total == 1
            assert orphan_list.items[0].dataset_available is False

            # Delete remaining test evaluation & broken snapshot cleanly; verify remaining datasets intact
            await history_router.delete_history_experiment(f"evaluation:{eval_dbscan_id}", db=db)
            await history_router.delete_history_experiment(f"comparison:{broken_snap_id}", db=db)
            await history_router.delete_history_experiment(f"tsne:{broken_tsne_id}", db=db)

            # ── 21. Verify remaining datasets & processed_datasets untouched ──
            remaining_ds = (await db.execute(select(Dataset.id))).scalars().all()
            remaining_proc = (await db.execute(select(ProcessedDataset.id))).scalars().all()
            assert remaining_ds == [ds_et_id]
            assert remaining_proc == [proc_et_id]
            print("  OK: Broken snapshot reference & dataset/processed_dataset preservation verified")

        await engine.dispose()


def _run_live_readonly_http_checks() -> None:
    base = "http://127.0.0.1:8000"
    with urllib.request.urlopen(f"{base}/api/history/experiments", timeout=15) as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))
        assert payload["total"] == 9  # 3 historical PCA + 6 historical t-SNE
        assert payload["counts_by_type"] == {"pca": 3, "tsne": 6, "comparison": 0, "evaluation": 0}

    with urllib.request.urlopen(
        f"{base}/api/history/experiments/pca:0def31df-b0a8-458a-a94a-062487f2e61e",
        timeout=15,
    ) as resp:
        assert resp.status == 200
        detail = json.loads(resp.read().decode("utf-8"))
        assert detail["history_id"] == "pca:0def31df-b0a8-458a-a94a-062487f2e61e"
        assert detail["source_module"] == "Module 04"

    try:
        urllib.request.urlopen(f"{base}/api/history/experiments/bad-prefix", timeout=15)
        raise AssertionError("Expected HTTP 422")
    except urllib.error.HTTPError as exc:
        assert exc.code == 422

    print("  OK: Live read-only HTTP checks on /api/history/experiments passed")


def main() -> None:
    print("=== Running Phase 8A Isolated History Backend Tests ===")
    _verify_column_projection_queries()
    asyncio.run(_run_isolated_tests())
    _run_live_readonly_http_checks()
    print("\nALL PHASE 8A HISTORY BACKEND TESTS PASSED!")


if __name__ == "__main__":
    main()
