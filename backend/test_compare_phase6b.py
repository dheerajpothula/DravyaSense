# -*- coding: utf-8 -*-
"""
Phase 6B Backend Integration & Integrity Test Suite.

Tests:
  1. Alignment validation guards (valid, duplicate sample_id, mismatched
     sample_id, origin/category conflict).
  2. Save comparison snapshots via POST /api/compare/snapshots on genuine
     Magnolia datasets (E-Tongue 60, E-Nose 60, Chemical Analysis 52).
  3. List snapshots via GET /api/compare/snapshots.
  4. Reopen snapshot via HTTP GET /api/compare/snapshots/{id} and via
     compare_service.get_snapshot() with sklearn PCA/TSNE monkeypatched to
     fail if invoked — proves reopening NEVER reruns algorithms.
  5. Delete a snapshot via DELETE /api/compare/snapshots/{id} and verify
     referenced PCA and t-SNE experiments remain intact.
  6. Delete a temporary test t-SNE experiment and verify reopening reports
     the missing experiment clearly (HTTP 404).
  7. Clean up only temporary test records so original datasets and historical
     experiments remain completely intact.

Uses only Python stdlib (urllib) + app internals — no httpx required.
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
import urllib.error
import urllib.request
from unittest.mock import patch

from sqlalchemy import text

sys.path.insert(0, ".")

from app.database import AsyncSessionLocal
from app.schemas.pca import PcaResult
from app.schemas.tsne import TsneResult
from app.services import compare_service

BASE = "http://127.0.0.1:8000"
GREEN = "\033[92m"
RED   = "\033[91m"
RESET = "\033[0m"

passed = 0
failed = 0
failures: list[str] = []


def ok(msg: str) -> None:
    global passed
    passed += 1
    print(f"{GREEN} PASS{RESET}  {msg}")


def fail(msg: str) -> None:
    global failed
    failed += 1
    failures.append(msg)
    print(f"{RED} FAIL{RESET}  {msg}")


def http_get(path: str) -> tuple[int, dict | list]:
    req = urllib.request.Request(f"{BASE}{path}", method="GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def http_post(path: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"{BASE}{path}", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def http_delete(path: str) -> tuple[int, dict]:
    req = urllib.request.Request(f"{BASE}{path}", method="DELETE")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


async def get_baseline_counts() -> dict[str, int]:
    async with AsyncSessionLocal() as db:
        counts = {}
        for t in ["datasets", "processed_datasets", "pca_experiments", "tsne_experiments", "comparison_snapshots"]:
            counts[t] = (await db.execute(text(f"SELECT COUNT(*) FROM {t}"))).scalar()
        return counts


async def get_magnolia_processed_ids() -> dict[str, tuple[str, int]]:
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(text(
            "SELECT id, source_filename, row_count "
            "FROM processed_datasets ORDER BY created_at DESC"
        ))).fetchall()
        out: dict[str, tuple[str, int]] = {}
        for pid, fname, rcount in rows:
            if fname not in out:
                out[fname] = (pid, rcount)
        return out


async def verify_no_recompute_in_service(snapshot_id: str, expected_scores: list, expected_emb: list) -> None:
    def forbid_compute(*args, **kwargs):
        raise AssertionError("PCA/TSNE must NOT be recomputed when reopening a snapshot!")

    with patch("sklearn.decomposition.PCA", side_effect=forbid_compute), \
         patch("sklearn.manifold.TSNE", side_effect=forbid_compute):
        async with AsyncSessionLocal() as db:
            reopened = await compare_service.get_snapshot(snapshot_id, db)
            if reopened.pca.scores == expected_scores and reopened.tsne.embedding == expected_emb:
                ok(f"Service get_snapshot({snapshot_id[:8]}...) restored exact coordinates with sklearn patched out")
            else:
                fail(f"Service get_snapshot({snapshot_id[:8]}...) returned altered coordinates")


def test_alignment_unit_guards() -> None:
    print("\n-- 1. Sample Alignment Validation Guards --")
    base_pca = PcaResult(
        experiment_id="pca-1",
        input_type="processed_dataset",
        input_id="proc-1",
        source_filename="test.csv",
        preprocessing_summary="Scaling: standard",
        experiment_name="p",
        n_samples=3,
        n_features=2,
        n_components=2,
        feature_columns=["f1", "f2"],
        sample_ids=["S1", "S2", "S3"],
        category_labels=["JYHP", "AYHP", "JYHP"],
        category_column="origin",
        explained_variance_ratio=[0.7, 0.3],
        cumulative_variance_ratio=[0.7, 1.0],
        scores=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        loadings=[[0.7, 0.7], [-0.7, 0.7]],
        sklearn_version="1.5.2",
        warnings=[],
        created_at=None,
    )
    base_tsne = TsneResult(
        experiment_id="tsne-1",
        input_type="processed_dataset",
        input_id="proc-1",
        source_filename="test.csv",
        preprocessing_summary="Scaling: standard",
        experiment_name="t",
        n_samples=3,
        n_features=2,
        n_components=2,
        feature_columns=["f1", "f2"],
        sample_ids=["S1", "S2", "S3"],
        category_labels=["JYHP", "AYHP", "JYHP"],
        category_column="origin",
        perplexity=2.0,
        learning_rate=50.0,
        early_exaggeration=12.0,
        max_iter=250,
        random_state=42,
        metric="euclidean",
        init="pca",
        embedding=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        sklearn_version="1.5.2",
        warnings=[],
        created_at=None,
    )

    compare_service.validate_experiment_alignment(base_pca, base_tsne)
    ok("Valid aligned PCA + t-SNE passes validation")

    dup_pca = copy.deepcopy(base_pca)
    dup_pca.sample_ids = ["S1", "S1", "S3"]
    try:
        compare_service.validate_experiment_alignment(dup_pca, base_tsne)
        fail("Duplicate sample_id was not rejected")
    except ValueError as exc:
        if "Duplicate" in str(exc):
            ok(f"Duplicate sample_id rejected: {exc}")
        else:
            fail(f"Unexpected error for duplicate sample_id: {exc}")

    mis_tsne = copy.deepcopy(base_tsne)
    mis_tsne.sample_ids = ["S1", "S2", "S99"]
    try:
        compare_service.validate_experiment_alignment(base_pca, mis_tsne)
        fail("Mismatched sample_id was not rejected")
    except ValueError as exc:
        if "do not match" in str(exc):
            ok(f"Mismatched sample_id rejected: {exc}")
        else:
            fail(f"Unexpected error for mismatched sample_id: {exc}")

    cat_tsne = copy.deepcopy(base_tsne)
    cat_tsne.category_labels = ["JYHP", "JYHP", "JYHP"]
    try:
        compare_service.validate_experiment_alignment(base_pca, cat_tsne)
        fail("Category mismatch was not rejected")
    except ValueError as exc:
        if "Category/origin mismatch" in str(exc):
            ok(f"Category mismatch rejected: {exc}")
        else:
            fail(f"Unexpected error for category mismatch: {exc}")


def main() -> int:
    print("===============================================================")
    print("  DravyaSense Phase 6B Backend Integration Tests")
    print("===============================================================")

    baseline = asyncio.run(get_baseline_counts())
    print("Baseline DB counts:", baseline)

    test_alignment_unit_guards()

    created_snapshots: list[str] = []
    created_pca_exps:  list[str] = []
    created_tsne_exps: list[str] = []

    proc_map = asyncio.run(get_magnolia_processed_ids())
    targets = [
        ("magnolia_electronic_tongue.csv", 30.0),
        ("magnolia_electronic_nose.csv",   30.0),
        ("magnolia_chemical_analysis.csv", 25.0),
    ]

    try:
        print("\n-- 2. Save & Reopen Snapshots on Genuine Magnolia Datasets --")
        first_pid, _ = proc_map["magnolia_electronic_tongue.csv"]
        status_code, _ = http_post("/api/compare/snapshots", {
            "snapshot_name": "   ",
            "input_type": "processed_dataset",
            "input_id": first_pid,
            "pca_n_components": 2,
            "tsne_n_components": 2,
            "tsne_perplexity": 30.0,
            "tsne_learning_rate": "auto",
            "tsne_early_exaggeration": 12.0,
            "tsne_max_iter": 250,
            "tsne_random_state": 42,
            "tsne_metric": "euclidean",
            "tsne_init": "pca",
        })
        if status_code == 422:
            ok("Blank snapshot_name rejected with HTTP 422")
        else:
            fail(f"Expected 422 for blank snapshot_name, got {status_code}")

        saved_details = []
        for fname, perp in targets:
            pid, expected_rows = proc_map[fname]
            status_code, body = http_post("/api/compare/snapshots", {
                "snapshot_name": f"Test 6B {fname}",
                "input_type": "processed_dataset",
                "input_id": pid,
                "pca_n_components": 2,
                "tsne_n_components": 2,
                "tsne_perplexity": perp,
                "tsne_learning_rate": "auto",
                "tsne_early_exaggeration": 12.0,
                "tsne_max_iter": 250,
                "tsne_random_state": 42,
                "tsne_metric": "euclidean",
                "tsne_init": "pca",
            })
            if status_code != 201:
                fail(f"Save snapshot failed for {fname}: {status_code} {body}")
                continue
            created_snapshots.append(body["id"])
            created_pca_exps.append(body["pca_experiment_id"])
            created_tsne_exps.append(body["tsne_experiment_id"])
            saved_details.append(body)

            if body["n_samples"] == expected_rows and len(body["sample_ids"]) == expected_rows:
                ok(f"Saved snapshot for {fname}: {expected_rows} aligned samples")
            else:
                fail(f"Sample count mismatch for {fname}: expected {expected_rows}, got {body['n_samples']}")

        list_status, list_body = http_get("/api/compare/snapshots")
        if list_status == 200 and isinstance(list_body, list) and len(list_body) >= len(created_snapshots):
            ok(f"GET /api/compare/snapshots returned {len(list_body)} snapshots")
        else:
            fail(f"GET /api/compare/snapshots failed: {list_status}")

        print("\n-- 3. Reopen Snapshot Without Recomputation --")
        for saved in saved_details:
            r_status, rbody = http_get(f"/api/compare/snapshots/{saved['id']}")
            if r_status != 200:
                fail(f"HTTP reopen failed for {saved['id']}: {r_status} {rbody}")
                continue
            if (
                rbody["pca"]["scores"] == saved["pca"]["scores"]
                and rbody["tsne"]["embedding"] == saved["tsne"]["embedding"]
                and rbody["pca_experiment_id"] == saved["pca_experiment_id"]
                and rbody["tsne_experiment_id"] == saved["tsne_experiment_id"]
            ):
                ok(f"HTTP reopened {saved['source_filename']} with exact stored coordinates")
            else:
                fail(f"HTTP reopened coordinates differed for {saved['id']}")
            asyncio.run(verify_no_recompute_in_service(
                saved["id"], saved["pca"]["scores"], saved["tsne"]["embedding"]
            ))

        print("\n-- 4. Snapshot Deletion Preserves Experiments --")
        snap0 = saved_details[0]
        del_status, _ = http_delete(f"/api/compare/snapshots/{snap0['id']}")
        if del_status == 200:
            created_snapshots.remove(snap0["id"])
            p_st, _ = http_get(f"/api/pca/experiments/{snap0['pca_experiment_id']}")
            t_st, _ = http_get(f"/api/tsne/experiments/{snap0['tsne_experiment_id']}")
            if p_st == 200 and t_st == 200:
                ok("Deleting snapshot preserved both referenced PCA and t-SNE experiments")
            else:
                fail("Deleting snapshot affected referenced experiments")
        else:
            fail(f"Snapshot delete failed: {del_status}")

        print("\n-- 5. Missing Experiment Reference Detection --")
        snap1 = saved_details[1]
        del_exp_st, _ = http_delete(f"/api/tsne/experiments/{snap1['tsne_experiment_id']}")
        if del_exp_st == 200:
            created_tsne_exps.remove(snap1["tsne_experiment_id"])
            miss_st, miss_body = http_get(f"/api/compare/snapshots/{snap1['id']}")
            if miss_st == 404 and "missing" in miss_body.get("detail", "").lower():
                ok(f"Missing referenced t-SNE experiment reported clearly: {miss_body['detail']}")
            else:
                fail(f"Expected 404 missing experiment message, got {miss_st} {miss_body}")
        else:
            fail(f"Could not delete temp test t-SNE experiment: {del_exp_st}")

    finally:
        print("\n-- 6. Cleanup Temporary Test Records --")
        for sid in list(created_snapshots):
            http_delete(f"/api/compare/snapshots/{sid}")
        for pid in list(created_pca_exps):
            http_delete(f"/api/pca/experiments/{pid}")
        for tid in list(created_tsne_exps):
            http_delete(f"/api/tsne/experiments/{tid}")

    after = asyncio.run(get_baseline_counts())
    print("Post-test DB counts:", after)
    if after == baseline:
        ok("Database counts match exact pre-test baseline (historical data preserved)")
    else:
        fail(f"DB count mismatch: baseline={baseline}, after={after}")

    print("\n===============================================================")
    print(f"  Results: {passed} passed, {failed} failed")
    print("===============================================================")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
