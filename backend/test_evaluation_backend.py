"""
Phase 7A — Backend verification suite for Module 07 (Category Separation Analysis).

Covers:
  1.  K-Means on Magnolia E-Tongue (raw 60)
  2.  K-Means on Magnolia E-Tongue (processed 60)
  3.  K-Means on Magnolia E-Nose (raw 60, compatible PCA attachment, no t-SNE)
  4.  K-Means on Magnolia Chemical Analysis (raw 60 vs processed 52 row divergence)
  5.  K-Means on Benchmark E-Tongue (198 samples, no category column)
  6.  Strict category-label isolation (mutating category labels leaves clustering & internal metrics identical)
  7.  Agglomerative Clustering (ward+euclidean, complete+manhattan, average+cosine)
  8.  Agglomerative validation: ward + non-euclidean -> HTTP 422
  9.  Invalid cluster counts (n_clusters < 2, n_clusters >= n_samples) -> HTTP 422
  10. DBSCAN all-noise edge case -> HTTP 200, null metrics, warning
  11. DBSCAN single-cluster edge case -> HTTP 200, null metrics, warning
  12. DBSCAN multi-cluster + noise case -> noise excluded from internal metrics
  13. Internal metrics verified in original sensor feature space (not t-SNE coordinates)
  14. Degenerate identical-feature matrix handling -> graceful null/warning, no crash
  15. Compatible saved embedding alignment by sample_id + missing/mismatched unavailability
  16. Clustering runs never invoke PCA or t-SNE recomputation
  17. Save / List (with filters) / Get (no recomputation) / Delete isolation lifecycle
  18. Historical DB table counts preserved untouched
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)

BACKEND_DIR = Path(__file__).resolve().parent
os.chdir(BACKEND_DIR)
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import AsyncSessionLocal
from app.schemas.evaluation import EvaluationRunRequest
from app.services import evaluation_service
from app.services.feature_loader import FeatureBundle, load_processed_dataset, load_raw_dataset

BASE = "http://127.0.0.1:8000"
DB_PATH = BACKEND_DIR / "data" / "dravyasense.db"

# Existing verified IDs in backend/data/dravyasense.db
RAW_BENCHMARK_ID = "4f2e8d97-2472-4fea-a506-825e43ebca01"
RAW_ETONGUE_ID = "9dbbb61d-5166-486c-ae56-9e21b5595ab2"
RAW_ENOSE_ID = "7fc5bc6b-1a87-4504-a96e-b42ba5a9c7cf"
RAW_CHEM_ID = "13b9d4de-12b3-4ee7-b60a-7d6c10b04694"

PROC_ETONGUE_ID = "b9b57b58-08d7-4256-a5eb-8e93d6262825"
PROC_CHEM_52_ID = "02448111-8857-48cf-9e39-b1a2654e19e7"

PCA_ENOSE_ID = "0def31df-b0a8-458a-a94a-062487f2e61e"
TSNE_ETONGUE_RAW_ID = "b81d5a6f-e3b1-4bfe-a43b-ed217fb0abcc"
TSNE_ETONGUE_PROC_ID = "f65b1633-16da-4ab4-bdc0-318f22e7cc35"


def http_json(method: str, path: str, body: dict | None = None) -> tuple[int, dict | list]:
    url = f"{BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"detail": raw}
        return exc.code, parsed


def snapshot_db_counts() -> dict[str, int]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    tables = [
        "datasets",
        "processed_datasets",
        "pca_experiments",
        "tsne_experiments",
        "comparison_snapshots",
        "evaluation_experiments",
    ]
    counts = {t: cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    conn.close()
    return counts


async def _find_dbscan_multicluster_with_noise(bundle: FeatureBundle) -> tuple[float, int] | None:
    """Find (eps, min_samples) on a real bundle yielding >=2 clusters AND >=1 noise point."""
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors

    X = bundle.feature_matrix
    nn = NearestNeighbors(n_neighbors=4).fit(X)
    dists, _ = nn.kneighbors(X)
    kth = np.sort(dists[:, -1])
    for q in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7):
        eps = float(np.quantile(kth, q))
        if eps <= 0:
            continue
        for ms in (3, 4, 5):
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            clusters = {int(l) for l in labels if l != -1}
            n_noise = int(np.sum(labels == -1))
            if len(clusters) >= 2 and n_noise > 0:
                return eps, ms
    return None


def main() -> None:
    baseline_counts = snapshot_db_counts()
    created_eval_ids: list[str] = []

    try:
        print("=== Test 1: K-Means on Magnolia E-Tongue (raw 60) ===")
        st, res = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_ETONGUE_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
            "random_state": 42,
        })
        assert st == 200, (st, res)
        assert res["experiment_id"] is None
        assert res["n_samples"] == 60
        assert res["n_features"] == 8
        assert res["n_clusters_found"] == 2
        assert res["n_noise_samples"] == 0
        assert res["noise_percentage"] == 0.0
        assert res["internal_metrics"]["valid"] is True
        assert res["internal_metrics"]["evaluated_sample_count"] == 60
        assert res["category_evaluation"]["available"] is True
        assert res["category_evaluation"]["category_counts"] == {"JYHP": 30, "AYHP": 30} or (
            set(res["category_evaluation"]["category_counts"].keys()) == {"JYHP", "AYHP"}
            and sum(res["category_evaluation"]["category_counts"].values()) == 60
        )
        assert res["contingency_analysis"]["available"] is True
        assert sum(sum(row) for row in res["contingency_analysis"]["matrix"]) == 60
        assert res["embeddings"]["tsne"]["available"] is True
        assert res["embeddings"]["tsne"]["sample_ids"] == res["sample_ids"]
        assert res["embeddings"]["pca"]["available"] is False
        print("  OK: E-Tongue raw K-Means passed")

        print("=== Test 2: K-Means on Magnolia E-Tongue (processed 60) ===")
        st, res_proc = http_json("POST", "/api/evaluation/run", {
            "input_type": "processed_dataset",
            "input_id": PROC_ETONGUE_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
            "random_state": 42,
        })
        assert st == 200, (st, res_proc)
        assert res_proc["n_samples"] == 60
        assert res_proc["preprocessing_config"] is not None
        assert res_proc["internal_metrics"]["valid"] is True
        assert res_proc["embeddings"]["tsne"]["available"] is True
        assert res_proc["embeddings"]["tsne"]["sample_ids"] == res_proc["sample_ids"]
        print("  OK: E-Tongue processed K-Means passed")

        print("=== Test 3: K-Means on Magnolia E-Nose (raw 60, compatible PCA) ===")
        st, res_enose = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_ENOSE_ID,
            "algorithm": "kmeans",
            "n_clusters": 3,
            "random_state": 42,
        })
        assert st == 200, (st, res_enose)
        assert res_enose["n_samples"] == 60
        assert res_enose["n_features"] == 10
        assert res_enose["n_clusters_found"] == 3
        assert res_enose["embeddings"]["pca"]["available"] is True
        assert res_enose["embeddings"]["pca"]["experiment_id"] == PCA_ENOSE_ID
        assert res_enose["embeddings"]["pca"]["sample_ids"] == res_enose["sample_ids"]
        assert len(res_enose["embeddings"]["pca"]["coordinates_2d"]) == 60
        assert res_enose["embeddings"]["tsne"]["available"] is False
        print("  OK: E-Nose raw K-Means + PCA attachment passed")

        print("=== Test 4: K-Means on Magnolia Chemical Analysis (raw 60 vs processed 52) ===")
        st_r, chem_raw = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_CHEM_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
        })
        st_p, chem_proc = http_json("POST", "/api/evaluation/run", {
            "input_type": "processed_dataset",
            "input_id": PROC_CHEM_52_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
        })
        assert st_r == 200 and st_p == 200, ((st_r, chem_raw), (st_p, chem_proc))
        assert chem_raw["n_samples"] == 60
        assert chem_proc["n_samples"] == 52
        assert chem_raw["category_evaluation"]["category_counts"] == {"JYHP": 30, "AYHP": 30}
        assert sum(chem_proc["category_evaluation"]["category_counts"].values()) == 52
        assert chem_proc["embeddings"]["pca"]["available"] is False  # row mismatch with raw 60 PCA
        print("  OK: Chemical raw (60) vs processed (52) passed")

        print("=== Test 5: Benchmark E-Tongue (198 samples, no category column) ===")
        st, bench = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_BENCHMARK_ID,
            "algorithm": "kmeans",
            "n_clusters": 3,
        })
        assert st == 200, (st, bench)
        assert bench["n_samples"] == 198
        assert bench["internal_metrics"]["valid"] is True
        assert bench["category_evaluation"]["available"] is False
        assert bench["category_evaluation"]["n_categories"] == 0
        assert bench["contingency_analysis"]["available"] is False
        assert any("category" in w.lower() for w in bench["warnings"])
        assert bench["embeddings"]["pca"]["available"] is True
        assert len(bench["embeddings"]["pca"]["coordinates_2d"]) == 198
        print("  OK: Benchmark 198 without categories handled gracefully")

        print("=== Test 6: Category-label isolation (zero label leakage) ===")
        async def test_label_isolation() -> None:
            async with AsyncSessionLocal() as db:
                bundle_orig = await load_raw_dataset(RAW_ETONGUE_ID, None, db)
                bundle_mut = FeatureBundle(
                    feature_matrix=bundle_orig.feature_matrix.copy(),
                    feature_columns=list(bundle_orig.feature_columns),
                    sample_ids=list(bundle_orig.sample_ids),
                    category_labels=["FAKE_A" if i % 2 == 0 else "FAKE_B" for i in range(len(bundle_orig.sample_ids))],
                    category_column="origin",
                    source_filename=bundle_orig.source_filename,
                    preprocessing_summary=bundle_orig.preprocessing_summary,
                    dropped_features=list(bundle_orig.dropped_features),
                    warnings=list(bundle_orig.warnings),
                )
                req = EvaluationRunRequest(
                    input_type="raw_dataset",
                    input_id=RAW_ETONGUE_ID,
                    algorithm="kmeans",
                    n_clusters=2,
                    random_state=42,
                    include_compatible_embeddings=False,
                )
                with patch.object(evaluation_service, "load_raw_dataset", return_value=bundle_orig):
                    r1 = await evaluation_service.run_evaluation(req, db)
                with patch.object(evaluation_service, "load_raw_dataset", return_value=bundle_mut):
                    r2 = await evaluation_service.run_evaluation(req, db)
                assert r1.cluster_labels == r2.cluster_labels
                assert r1.internal_metrics == r2.internal_metrics
                assert r1.category_evaluation.category_counts != r2.category_evaluation.category_counts
                assert r1.contingency_analysis.category_names != r2.contingency_analysis.category_names

        asyncio.run(test_label_isolation())
        print("  OK: Mutating category labels does not alter clusters or internal metrics")

        print("=== Test 7: Agglomerative Clustering variants ===")
        for linkage, metric in [("ward", "euclidean"), ("complete", "manhattan"), ("average", "cosine")]:
            st, agg = http_json("POST", "/api/evaluation/run", {
                "input_type": "raw_dataset",
                "input_id": RAW_ETONGUE_ID,
                "algorithm": "agglomerative",
                "n_clusters": 2,
                "linkage": linkage,
                "metric": metric,
            })
            assert st == 200, (linkage, metric, st, agg)
            assert agg["n_clusters_found"] == 2
            assert agg["internal_metrics"]["valid"] is True
        print("  OK: Agglomerative ward/complete/average variants passed")

        print("=== Test 8: Agglomerative ward + non-euclidean rejected (422) ===")
        for bad_metric in ("manhattan", "cosine"):
            st, err = http_json("POST", "/api/evaluation/run", {
                "input_type": "raw_dataset",
                "input_id": RAW_ETONGUE_ID,
                "algorithm": "agglomerative",
                "n_clusters": 2,
                "linkage": "ward",
                "metric": bad_metric,
            })
            assert st == 422, (bad_metric, st, err)
        print("  OK: Ward + non-euclidean rejected with 422")

        print("=== Test 9: Invalid n_clusters validation (422) ===")
        for bad_k in (1, 60, 120):
            st, err = http_json("POST", "/api/evaluation/run", {
                "input_type": "raw_dataset",
                "input_id": RAW_ETONGUE_ID,
                "algorithm": "kmeans",
                "n_clusters": bad_k,
            })
            assert st == 422, (bad_k, st, err)
        print("  OK: Invalid n_clusters rejected with 422")

        print("=== Test 10: DBSCAN all-noise edge case ===")
        st, db_noise = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_ETONGUE_ID,
            "algorithm": "dbscan",
            "eps": 0.0001,
            "min_samples": 10,
            "metric": "euclidean",
        })
        assert st == 200, (st, db_noise)
        assert db_noise["n_clusters_found"] == 0
        assert db_noise["n_noise_samples"] == 60
        assert db_noise["noise_percentage"] == 100.0
        assert db_noise["internal_metrics"]["valid"] is False
        assert db_noise["internal_metrics"]["silhouette_score"] is None
        assert db_noise["internal_metrics"]["davies_bouldin_index"] is None
        assert db_noise["internal_metrics"]["calinski_harabasz_index"] is None
        assert db_noise["contingency_analysis"]["available"] is True
        assert db_noise["contingency_analysis"]["cluster_names"] == ["Noise (-1)"]
        assert sum(sum(r) for r in db_noise["contingency_analysis"]["matrix"]) == 60
        assert db_noise["contingency_analysis"]["adjusted_rand_index"] == 0.0
        assert len(db_noise["warnings"]) >= 1
        print("  OK: DBSCAN all-noise edge case handled cleanly")

        print("=== Test 11: DBSCAN single-cluster edge case ===")
        st, db_one = http_json("POST", "/api/evaluation/run", {
            "input_type": "processed_dataset",
            "input_id": PROC_ETONGUE_ID,
            "algorithm": "dbscan",
            "eps": 1000.0,
            "min_samples": 2,
            "metric": "euclidean",
        })
        assert st == 200, (st, db_one)
        assert db_one["n_clusters_found"] == 1
        assert db_one["internal_metrics"]["valid"] is False
        assert db_one["internal_metrics"]["silhouette_score"] is None
        assert db_one["internal_metrics"]["davies_bouldin_index"] is None
        assert db_one["internal_metrics"]["calinski_harabasz_index"] is None
        assert len(db_one["warnings"]) >= 1
        print("  OK: DBSCAN single-cluster edge case handled cleanly")

        print("=== Test 12: DBSCAN multi-cluster + noise excludes noise from internal metrics ===")
        async def get_dbscan_bundle() -> tuple[str, str, FeatureBundle, tuple[float, int]]:
            async with AsyncSessionLocal() as db:
                b = await load_processed_dataset(PROC_ETONGUE_ID, None, db)
                params = await _find_dbscan_multicluster_with_noise(b)
                if params is None:
                    b_raw = await load_raw_dataset(RAW_ETONGUE_ID, None, db)
                    params = await _find_dbscan_multicluster_with_noise(b_raw)
                    return "raw_dataset", RAW_ETONGUE_ID, b_raw, params  # type: ignore[return-value]
                return "processed_dataset", PROC_ETONGUE_ID, b, params

        dbscan_itype, dbscan_iid, bundle_dbscan, found_params = asyncio.run(get_dbscan_bundle())
        assert found_params is not None, "Expected to find DBSCAN params yielding >=2 clusters + noise"
        eps_val, ms_val = found_params
        st, db_multi = http_json("POST", "/api/evaluation/run", {
            "input_type": dbscan_itype,
            "input_id": dbscan_iid,
            "algorithm": "dbscan",
            "eps": eps_val,
            "min_samples": ms_val,
            "metric": "euclidean",
        })
        assert st == 200, (st, db_multi)
        assert db_multi["n_clusters_found"] >= 2
        assert db_multi["n_noise_samples"] > 0
        assert db_multi["internal_metrics"]["valid"] is True
        assert (
            db_multi["internal_metrics"]["evaluated_sample_count"]
            + db_multi["internal_metrics"]["excluded_noise_count"]
            == db_multi["n_samples"]
        )
        labels_arr = np.asarray(db_multi["cluster_labels"])
        mask = labels_arr != -1
        expected_sil = float(silhouette_score(bundle_dbscan.feature_matrix[mask], labels_arr[mask], metric="euclidean"))
        assert math.isclose(db_multi["internal_metrics"]["silhouette_score"], expected_sil, rel_tol=1e-6)
        assert db_multi["contingency_analysis"]["available"] is True
        assert any("Noise (-1)" in name for name in db_multi["contingency_analysis"]["cluster_names"])
        print(f"  OK: DBSCAN multi-cluster+noise (eps={eps_val:.4f}, ms={ms_val}, clusters={db_multi['n_clusters_found']}, noise={db_multi['n_noise_samples']}) passed")

        print("=== Test 13: Internal metrics match original sensor space (not t-SNE coordinates) ===")
        async def check_sensor_space_metrics() -> None:
            async with AsyncSessionLocal() as db:
                bundle = await load_processed_dataset(PROC_ETONGUE_ID, None, db)
                req = EvaluationRunRequest(
                    input_type="processed_dataset",
                    input_id=PROC_ETONGUE_ID,
                    algorithm="kmeans",
                    n_clusters=2,
                    random_state=42,
                    tsne_experiment_id=TSNE_ETONGUE_PROC_ID,
                )
                ev = await evaluation_service.run_evaluation(req, db)
                X_sensor = bundle.feature_matrix
                X_tsne = np.asarray(ev.embeddings.tsne.coordinates_2d, dtype=float)
                y = np.asarray(ev.cluster_labels)
                sil_sensor = float(silhouette_score(X_sensor, y, metric="euclidean"))
                dbi_sensor = float(davies_bouldin_score(X_sensor, y))
                ch_sensor = float(calinski_harabasz_score(X_sensor, y))
                sil_tsne = float(silhouette_score(X_tsne, y, metric="euclidean"))

                assert math.isclose(ev.internal_metrics.silhouette_score, sil_sensor, rel_tol=1e-6)  # type: ignore[arg-type]
                assert math.isclose(ev.internal_metrics.davies_bouldin_index, dbi_sensor, rel_tol=1e-6)  # type: ignore[arg-type]
                assert math.isclose(ev.internal_metrics.calinski_harabasz_index, ch_sensor, rel_tol=1e-6)  # type: ignore[arg-type]
                assert not math.isclose(ev.internal_metrics.silhouette_score, sil_tsne, rel_tol=1e-3)  # type: ignore[arg-type]

                # Also verify contingency indices match sklearn post-hoc values
                cats = np.asarray(ev.category_labels)
                assert math.isclose(ev.contingency_analysis.adjusted_rand_index, float(adjusted_rand_score(cats, y)), rel_tol=1e-6)  # type: ignore[arg-type]
                assert math.isclose(ev.contingency_analysis.normalized_mutual_info, float(normalized_mutual_info_score(cats, y)), rel_tol=1e-6)  # type: ignore[arg-type]
                assert math.isclose(ev.contingency_analysis.v_measure, float(v_measure_score(cats, y)), rel_tol=1e-6)  # type: ignore[arg-type]

        asyncio.run(check_sensor_space_metrics())
        print("  OK: Internal metrics verified in sensor space & contingency indices verified")

        print("=== Test 14: Degenerate identical-feature matrix handling ===")
        async def check_degenerate_identical_matrix() -> None:
            async with AsyncSessionLocal() as db:
                deg_bundle = FeatureBundle(
                    feature_matrix=np.ones((10, 2), dtype=float),
                    feature_columns=["f1", "f2"],
                    sample_ids=[f"S{i}" for i in range(10)],
                    category_labels=["C1"] * 10,
                    category_column="origin",
                    source_filename="degenerate_synthetic.csv",
                    preprocessing_summary=None,
                    dropped_features=[],
                    warnings=[],
                )
                req = EvaluationRunRequest(
                    input_type="raw_dataset",
                    input_id="synthetic-deg",
                    algorithm="kmeans",
                    n_clusters=2,
                    include_compatible_embeddings=False,
                )
                with patch.object(evaluation_service, "load_raw_dataset", return_value=deg_bundle):
                    r = await evaluation_service.run_evaluation(req, db)
                assert r.n_clusters_found == 1  # KMeans collapses identical rows into 1 unique label
                assert r.internal_metrics.valid is False
                assert r.internal_metrics.silhouette_score is None
                assert r.category_evaluation.valid is False
                assert len(r.warnings) >= 1

        asyncio.run(check_degenerate_identical_matrix())
        print("  OK: Degenerate identical-feature matrix handled safely")

        print("=== Test 15: Mismatched embedding experiment ID fails compatibility cleanly ===")
        st_pca_bad, err_pca_bad = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_ETONGUE_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
            "pca_experiment_id": PCA_ENOSE_ID,  # belongs to E-Nose, not E-Tongue
        })
        assert st_pca_bad == 422, (st_pca_bad, err_pca_bad)
        assert "does not match" in str(err_pca_bad.get("detail", "")).lower()

        st_tsne_bad, err_tsne_bad = http_json("POST", "/api/evaluation/run", {
            "input_type": "raw_dataset",
            "input_id": RAW_ETONGUE_ID,
            "algorithm": "kmeans",
            "n_clusters": 2,
            "tsne_experiment_id": TSNE_ETONGUE_PROC_ID,  # belongs to processed E-Tongue, not raw
        })
        assert st_tsne_bad == 422, (st_tsne_bad, err_tsne_bad)
        assert "does not match" in str(err_tsne_bad.get("detail", "")).lower()
        assert chem_proc["embeddings"]["pca"]["available"] is False
        assert chem_proc["embeddings"]["pca"]["reason"]
        assert res_enose["embeddings"]["tsne"]["available"] is False
        assert res_enose["embeddings"]["tsne"]["reason"]
        print("  OK: Incompatible embeddings rejected without fabrication")

        print("=== Test 16: Clustering does not recompute PCA or t-SNE ===")
        async def check_no_dr_recompute() -> None:
            async with AsyncSessionLocal() as db:
                with patch("sklearn.decomposition.PCA.fit_transform", side_effect=AssertionError("PCA must not run!")), \
                     patch("sklearn.manifold.TSNE.fit_transform", side_effect=AssertionError("t-SNE must not run!")):
                    r_km = await evaluation_service.run_evaluation(
                        EvaluationRunRequest(input_type="raw_dataset", input_id=RAW_ENOSE_ID, algorithm="kmeans", n_clusters=2),
                        db,
                    )
                    r_agg = await evaluation_service.run_evaluation(
                        EvaluationRunRequest(input_type="raw_dataset", input_id=RAW_ENOSE_ID, algorithm="agglomerative", n_clusters=3),
                        db,
                    )
                    assert r_km.embeddings.pca.coordinates_2d == r_agg.embeddings.pca.coordinates_2d

        asyncio.run(check_no_dr_recompute())
        print("  OK: PCA/t-SNE never recomputed during clustering parameter changes")

        print("=== Test 17: Save / List / Get (no recompute) / Delete lifecycle ===")
        st, saved = http_json("POST", "/api/evaluation/save", {
            "input_type": "raw_dataset",
            "input_id": RAW_ETONGUE_ID,
            "experiment_name": "Phase7A E-Tongue KMeans Test",
            "algorithm": "kmeans",
            "n_clusters": 2,
            "random_state": 42,
            "tsne_experiment_id": TSNE_ETONGUE_RAW_ID,
        })
        assert st == 201, (st, saved)
        eval_id = saved["experiment_id"]
        assert eval_id is not None and saved["created_at"] is not None
        created_eval_ids.append(eval_id)

        st, listed = http_json("GET", f"/api/evaluation/experiments?source_id={RAW_ETONGUE_ID}&algorithm=kmeans")
        assert st == 200 and isinstance(listed, list)
        assert any(item["id"] == eval_id for item in listed)

        # Verify GET reads DB JSON without invoking sklearn fit/fit_predict
        async def check_get_no_recompute() -> None:
            async with AsyncSessionLocal() as db:
                with patch("sklearn.cluster.KMeans.fit_predict", side_effect=AssertionError("Must not refit on GET!")), \
                     patch("sklearn.cluster.AgglomerativeClustering.fit_predict", side_effect=AssertionError("Must not refit!")), \
                     patch("sklearn.cluster.DBSCAN.fit_predict", side_effect=AssertionError("Must not refit!")):
                    fetched = await evaluation_service.get_experiment(eval_id, db)
                    assert fetched.experiment_id == eval_id
                    assert fetched.cluster_labels == saved["cluster_labels"]
                    assert fetched.internal_metrics.silhouette_score == saved["internal_metrics"]["silhouette_score"]
                    assert fetched.embeddings.tsne.coordinates_2d == saved["embeddings"]["tsne"]["coordinates_2d"]

        asyncio.run(check_get_no_recompute())

        st, fetched_http = http_json("GET", f"/api/evaluation/experiments/{eval_id}")
        assert st == 200
        assert fetched_http["experiment_id"] == eval_id
        assert fetched_http["experiment_name"] == "Phase7A E-Tongue KMeans Test"

        st, deleted = http_json("DELETE", f"/api/evaluation/experiments/{eval_id}")
        assert st == 200 and deleted["deleted_id"] == eval_id
        created_eval_ids.remove(eval_id)

        st_after, _ = http_json("GET", f"/api/evaluation/experiments/{eval_id}")
        assert st_after == 404
        st_missing, _ = http_json("DELETE", "/api/evaluation/experiments/does-not-exist-000")
        assert st_missing == 404
        print("  OK: Save / List / Get (no recompute) / Delete lifecycle passed")

    finally:
        for leftover_id in list(created_eval_ids):
            http_json("DELETE", f"/api/evaluation/experiments/{leftover_id}")

    final_counts = snapshot_db_counts()
    print("=== Test 18: DB count preservation ===")
    print("  Baseline:", baseline_counts)
    print("  Final:   ", final_counts)
    assert final_counts == baseline_counts, f"DB counts changed! {baseline_counts} -> {final_counts}"
    print("\nALL 18 PHASE 7A EVALUATION BACKEND TESTS PASSED!")


if __name__ == "__main__":
    main()
