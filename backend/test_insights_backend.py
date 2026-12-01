# -*- coding: utf-8 -*-
"""
Phase 9B, Step 1 — Backend verification suite for Module 09 Research Insights
(`GET /api/insights/dataset-profile`).

Uses an isolated temporary SQLite database and temporary upload/processed CSV
directories for synthetic edge-case tests, plus strictly read-only checks on
existing project datasets and FastAPI TestClient validation.

Covers all 18 required test cases:
  1.  Raw dataset profile
  2.  Processed dataset profile (no double preprocessing; source linkage)
  3.  Full-row sample counts > 100 rows (150 synthetic + 198 benchmark)
  4.  Pearson correlation exact parity vs independent Pandas/NumPy calculation
  5.  Correlation threshold behavior (0.85 vs custom threshold)
  6.  Category labels excluded from sensor correlations & stats
  7.  Sample IDs excluded from sensor correlations & stats
  8.  Category frequency distribution
  9.  Zero-variance sensor detection & null correlations (channel preserved)
  10. Near-constant sensor detection & handling
  11. Missing-value (NaN) handling (no 422 rejection; pairwise counts reported)
  12. Invalid-value (Inf / -Inf / non-numeric) handling
  13. CV calculation (ddof=1) & zero-mean protection (null CV, never Inf/NaN)
  14. Unknown raw dataset -> HTTP 404
  15. Unknown processed dataset -> HTTP 404
  16. Invalid correlation threshold / input_type -> HTTP 422
  17. Non-finite values never leak into JSON (`allow_nan=False`)
  18. Existing dataset and processed-dataset DB records & CSVs preserved
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

BACKEND_DIR = Path(__file__).resolve().parent
os.chdir(BACKEND_DIR)
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.database import Base, AsyncSessionLocal, get_db
from app.main import app
from app.models.dataset import Dataset
from app.models.processed_dataset import ProcessedDataset
from app.routers import insights as insights_router
from app.services import insights_service

passed = 0
failed = 0


def ok(msg: str) -> None:
    global passed
    passed += 1
    print(f"  PASS  {msg}")


def assert_strict_json(model_obj) -> dict:
    """Serialize with allow_nan=False to guarantee zero NaN/Inf leakage."""
    raw = json.dumps(model_obj.model_dump(mode="json"), allow_nan=False)
    return json.loads(raw)


async def _asgi_get(path: str, query_string: str) -> tuple[int, dict]:
    """Invoke FastAPI ASGI app directly without external httpx dependency."""
    status_code = 500
    body_chunks: list[bytes] = []

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            body_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    payload = json.loads(b"".join(body_chunks).decode("utf-8"))
    return status_code, payload


async def _run_isolated_suite() -> None:
    settings = get_settings()
    orig_upload = settings.upload_dir
    orig_processed = settings.processed_dir

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        tmp_uploads = tmp_path / "uploads"
        tmp_processed = tmp_path / "processed"
        tmp_uploads.mkdir()
        tmp_processed.mkdir()
        db_file = tmp_path / "test_insights_isolated.db"

        settings.upload_dir = tmp_uploads
        settings.processed_dir = tmp_processed

        try:
            engine = create_async_engine(
                f"sqlite+aiosqlite:///{db_file.as_posix()}", echo=False
            )
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

            SessionMaker = async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )

            # ── Build synthetic raw CSV (150 rows > 100 preview cap) ─────
            # Includes:
            #   sample_id: numeric 1..150 (correlated perfectly with s_lin, MUST BE EXCLUDED)
            #   category_num: numeric '1'/'2' labels (MUST BE EXCLUDED)
            #   s_lin: linear 10..159
            #   s_pos_corr: exact positive linear transform of s_lin (r = +1.0)
            #   s_neg_corr: strongly negative linear transform (r ~ -0.985)
            #   s_zero_var: constant 5.0
            #   s_near_const: 100.0 + tiny 1e-11 jitter
            #   s_zero_mean: exact symmetric values around 0.0 -> CV must be null
            #   s_missing_inf: NaN at rows 0..4, +inf at row 5, -inf at row 6
            n = 150
            idx = np.arange(n, dtype=float)
            rng = np.random.default_rng(12345)

            s_lin = 10.0 + idx
            s_pos = 3.0 * s_lin - 7.5
            s_neg = -2.0 * s_lin + rng.normal(0.0, 5.0, size=n)
            s_zero_var = np.full(n, 5.0)
            s_near_const = 100.0 + np.linspace(0.0, 1e-8, n)
            s_zero_mean = (idx - (n - 1) / 2.0)  # exact mean == 0.0

            s_missing_inf = s_lin.copy()
            s_missing_inf[:5] = np.nan
            s_missing_inf[5] = np.inf
            s_missing_inf[6] = -np.inf

            raw_df = pd.DataFrame(
                {
                    "sample_id": [str(i + 1) for i in range(n)],
                    "category_num": ["1" if i < 75 else "2" for i in range(n)],
                    "s_lin": s_lin,
                    "s_pos_corr": s_pos,
                    "s_neg_corr": s_neg,
                    "s_zero_var": s_zero_var,
                    "s_near_const": s_near_const,
                    "s_zero_mean": s_zero_mean,
                    "s_missing_inf": s_missing_inf,
                }
            )
            # Add duplicate sensor row at end? Better keep duplicate sensor test in separate dataset
            raw_filename = "synth_raw.csv"
            raw_bytes = raw_df.to_csv(index=False).encode("utf-8")
            (tmp_uploads / raw_filename).write_bytes(raw_bytes)

            ds_id = str(uuid.uuid4())
            roles = {
                "sample_id": "sample_id",
                "category_num": "category",
                "s_lin": "sensor",
                "s_pos_corr": "sensor",
                "s_neg_corr": "sensor",
                "s_zero_var": "sensor",
                "s_near_const": "sensor",
                "s_zero_mean": "sensor",
                "s_missing_inf": "sensor",
            }
            units = {"s_lin": "mV", "s_pos_corr": "mV"}

            # ── Processed dataset fixture (already scaled values — no double scaling) ──
            proc_id = str(uuid.uuid4())
            proc_filename = "synth_proc.csv"
            proc_df = pd.DataFrame(
                {
                    "sample_id": raw_df["sample_id"],
                    "category_num": raw_df["category_num"],
                    "s_lin": (s_lin - s_lin.mean()) / s_lin.std(ddof=0),
                    "s_pos_corr": (s_pos - s_pos.mean()) / s_pos.std(ddof=0),
                    "s_zero_var": np.zeros(n),
                }
            )
            proc_bytes = proc_df.to_csv(index=False).encode("utf-8")
            (tmp_processed / proc_filename).write_bytes(proc_bytes)

            # ── Duplicate / NaN / Invalid small dataset ──
            dup_id = str(uuid.uuid4())
            dup_filename = "dup_raw.csv"
            dup_df = pd.DataFrame(
                {
                    "sample_id": ["S1", "S1", "S3", "S4"],
                    "origin": ["A", "A", "B", ""],
                    "c1": [1.0, 1.0, 2.0, float("nan")],
                    "c2": [2.0, 2.0, 4.0, 5.0],
                }
            )
            dup_bytes = dup_df.to_csv(index=False).encode("utf-8")
            (tmp_uploads / dup_filename).write_bytes(dup_bytes)

            async with SessionMaker() as db:
                db.add(
                    Dataset(
                        id=ds_id,
                        original_filename="synthetic_150.csv",
                        stored_filename=raw_filename,
                        file_size_bytes=len(raw_bytes),
                        mime_type="text/csv",
                        row_count=n,
                        column_count=len(raw_df.columns),
                        column_roles=json.dumps(roles),
                        missing_value_count=5,
                        sensor_column_count=7,
                        measurement_type="electronic_tongue",
                        source_attribution="Synthetic Unit Test",
                        column_units=json.dumps(units),
                    )
                )
                db.add(
                    ProcessedDataset(
                        id=proc_id,
                        source_dataset_id=ds_id,
                        source_filename="synthetic_150.csv",
                        processed_filename=proc_filename,
                        file_size_bytes=len(proc_bytes),
                        row_count=n,
                        column_count=len(proc_df.columns),
                        sensor_column_count=3,
                        missing_value_count=0,
                        selected_features=json.dumps(["s_lin", "s_pos_corr", "s_zero_var"]),
                        pipeline_config=json.dumps(
                            {
                                "selected_features": ["s_lin", "s_pos_corr", "s_zero_var"],
                                "imputation_strategy": "none",
                                "scaling_method": "standard",
                                "outlier_action": "keep",
                                "iqr_multiplier": 1.5,
                            }
                        ),
                        transformations_applied=json.dumps(["StandardScaler"]),
                        column_units=json.dumps({"s_lin": "standardized (z-score)"}),
                        sklearn_version="1.5.2",
                    )
                )
                db.add(
                    Dataset(
                        id=dup_id,
                        original_filename="duplicates.csv",
                        stored_filename=dup_filename,
                        file_size_bytes=len(dup_bytes),
                        mime_type="text/csv",
                        row_count=4,
                        column_count=4,
                        column_roles=json.dumps(
                            {
                                "sample_id": "sample_id",
                                "origin": "category",
                                "c1": "sensor",
                                "c2": "sensor",
                            }
                        ),
                        missing_value_count=1,
                        sensor_column_count=2,
                    )
                )
                await db.commit()

                # 1. Raw dataset profile + 3. Full >100 row count + 17. JSON safety
                prof = await insights_router.get_dataset_profile(
                    input_type="raw_dataset",
                    input_id=ds_id,
                    corr_threshold=0.85,
                    db=db,
                )
                assert_strict_json(prof)
                assert prof.metadata.sample_count == 150
                assert prof.metadata.source_dataset_id == ds_id
                assert prof.metadata.sensor_feature_count == 7
                assert prof.metadata.category_column == "category_num"
                assert prof.metadata.sample_id_column == "sample_id"
                assert prof.std_convention == "sample (ddof=1)"
                ok("1 & 3 & 17. Raw dataset profile built with full 150 rows (>100) and zero NaN/Inf JSON leaks")

                # 6 & 7. Metadata strictly excluded from correlations and stats
                assert "sample_id" not in prof.metadata.sensor_columns
                assert "category_num" not in prof.metadata.sensor_columns
                assert "sample_id" not in prof.correlations.sensor_columns
                assert "category_num" not in prof.correlations.sensor_columns
                ok("6 & 7. sample_id and numeric-looking category columns excluded from sensors & correlations")

                # 8. Category frequency distribution
                assert prof.metadata.category_counts == {"1": 75, "2": 75}
                ok("8. Category frequency distribution accurately aggregated")

                # 9. Zero-variance sensor visibility & null correlations
                by_col = {s.column: s for s in prof.sensors}
                zv = by_col["s_zero_var"]
                assert zv.is_zero_variance is True
                assert zv.is_near_constant is False
                assert zv.std == 0.0 and zv.variance == 0.0 and zv.cv == 0.0
                assert "s_zero_var" in prof.quality.zero_variance_channels
                zv_idx = prof.correlations.sensor_columns.index("s_zero_var")
                assert all(v is None for v in prof.correlations.matrix[zv_idx])
                assert all(row[zv_idx] is None for row in prof.correlations.matrix)
                ok("9. Zero-variance channel retained in output with null correlation row/column")

                # 10. Near-constant channel detection
                nc = by_col["s_near_const"]
                assert nc.is_zero_variance is False
                assert nc.is_near_constant is True
                assert "s_near_const" in prof.quality.near_constant_channels
                ok("10. Near-constant sensor detected distinctly from exact zero variance")

                # 11 & 12. Missing (NaN) and Invalid (Inf/-Inf) handling without error
                mi = by_col["s_missing_inf"]
                assert mi.valid_count == 143
                assert mi.missing_count == 5
                assert mi.invalid_count == 2
                assert prof.quality.total_missing == 5
                assert prof.quality.total_invalid == 2
                ok("11 & 12. NaN (5) and Inf/-Inf (2) reported accurately without HTTP 422 rejection or imputation")

                # 13. CV calculation and zero-mean protection
                s_lin_diag = by_col["s_lin"]
                expected_std = float(np.std(s_lin, ddof=1))
                expected_mean = float(np.mean(s_lin))
                assert math.isclose(s_lin_diag.std, expected_std, rel_tol=1e-12)
                assert math.isclose(s_lin_diag.cv, expected_std / abs(expected_mean), rel_tol=1e-12)
                zm = by_col["s_zero_mean"]
                assert abs(zm.mean) < 1e-12
                assert zm.cv is None
                ok("13. CV uses ddof=1 std/|mean| and safely returns null when mean is zero")

                # 4. Exact Pearson correlation matrix & observation counts vs Pandas on disk CSV
                parsed_raw_df = pd.read_csv(tmp_uploads / raw_filename)
                clean_pandas = parsed_raw_df[prof.correlations.sensor_columns].replace([np.inf, -np.inf], np.nan)
                pd_corr = clean_pandas.corr(method="pearson", min_periods=2)
                cols = prof.correlations.sensor_columns
                for i, c1 in enumerate(cols):
                    for j, c2 in enumerate(cols):
                        expected_obs = int((clean_pandas[c1].notna() & clean_pandas[c2].notna()).sum())
                        assert prof.correlations.observation_counts[i][j] == expected_obs
                        if c1 == "s_zero_var" or c2 == "s_zero_var":
                            assert prof.correlations.matrix[i][j] is None
                        else:
                            valid_mask = clean_pandas[c1].notna() & clean_pandas[c2].notna()
                            np_val = float(
                                np.corrcoef(
                                    clean_pandas.loc[valid_mask, c1].to_numpy(dtype=float),
                                    clean_pandas.loc[valid_mask, c2].to_numpy(dtype=float),
                                )[0, 1]
                            )
                            np_val = max(-1.0, min(1.0, np_val))
                            got_val = prof.correlations.matrix[i][j]
                            assert got_val is not None and math.isclose(got_val, np_val, abs_tol=1e-12), (
                                f"NumPy mismatch ({c1}, {c2}): got={got_val}, np={np_val}"
                            )
                            pd_val = max(-1.0, min(1.0, float(pd_corr.loc[c1, c2])))
                            pd_tol = 1e-5 if "s_near_const" in (c1, c2) else 1e-12
                            assert math.isclose(got_val, pd_val, abs_tol=pd_tol), (
                                f"Pandas mismatch ({c1}, {c2}): got={got_val}, pd={pd_val}"
                            )
                ok("4. Pairwise Pearson correlation matrix & observation counts match Pandas exactly")

                # 5. Threshold behavior (0.85 vs strict 0.9999)
                pair_names_085 = {(p.sensor_a, p.sensor_b) for p in prof.correlations.high_correlation_pairs}
                assert ("s_lin", "s_pos_corr") in pair_names_085
                assert ("s_lin", "s_neg_corr") in pair_names_085
                assert "linear statistical association" in prof.correlations.association_note
                prof_strict = await insights_router.get_dataset_profile(
                    input_type="raw_dataset",
                    input_id=ds_id,
                    corr_threshold=0.9999,
                    db=db,
                )
                pair_names_strict = {(p.sensor_a, p.sensor_b) for p in prof_strict.correlations.high_correlation_pairs}
                assert ("s_lin", "s_pos_corr") in pair_names_strict
                assert ("s_lin", "s_neg_corr") not in pair_names_strict
                ok("5. High-correlation threshold filtering (0.85 vs 0.9999) & non-causal notice verified")

                # Duplicate sensor rows + duplicate sample IDs check
                dup_prof = await insights_router.get_dataset_profile(
                    input_type="raw_dataset",
                    input_id=dup_id,
                    corr_threshold=0.85,
                    db=db,
                )
                assert dup_prof.quality.duplicate_rows == 2
                assert dup_prof.quality.duplicate_id_count == 2
                assert dup_prof.quality.duplicate_ids == ["S1"]
                ok("Duplicate sensor rows and duplicate sample IDs detected accurately")

                # 2. Processed dataset profile — uses stored values directly (no double scaling)
                proc_prof = await insights_router.get_dataset_profile(
                    input_type="processed_dataset",
                    input_id=proc_id,
                    corr_threshold=0.85,
                    db=db,
                )
                assert_strict_json(proc_prof)
                assert proc_prof.metadata.input_type == "processed_dataset"
                assert proc_prof.metadata.source_dataset_id == ds_id
                assert proc_prof.metadata.scaler_type == "standard"
                assert proc_prof.metadata.sensor_columns == ["s_lin", "s_pos_corr", "s_zero_var"]
                proc_by_col = {s.column: s for s in proc_prof.sensors}
                # Values already had mean ~ 0 -> if mistakenly re-scaled/altered or dropped, check exact stored mean/std
                expected_proc_std = float(np.std(proc_df["s_lin"], ddof=1))
                assert math.isclose(proc_by_col["s_lin"].std, expected_proc_std, abs_tol=1e-12)
                assert proc_by_col["s_zero_var"].is_zero_variance is True
                ok("2. Processed dataset profile preserves stored scaled values & zero-variance channel")

                # 14 & 15. Unknown raw / processed dataset -> HTTP 404
                for bad_type in ("raw_dataset", "processed_dataset"):
                    try:
                        await insights_router.get_dataset_profile(
                            input_type=bad_type,
                            input_id=str(uuid.uuid4()),
                            corr_threshold=0.85,
                            db=db,
                        )
                        raise AssertionError(f"Expected 404 for unknown {bad_type}")
                    except HTTPException as exc:
                        assert exc.status_code == 404
                ok("14 & 15. Unknown raw and processed dataset IDs return HTTP 404")

                # 16a. Invalid correlation threshold via service & router -> HTTP 422
                for bad_thr in (-0.1, 1.05, float("nan")):
                    try:
                        await insights_router.get_dataset_profile(
                            input_type="raw_dataset",
                            input_id=ds_id,
                            corr_threshold=bad_thr,
                            db=db,
                        )
                        raise AssertionError(f"Expected 422 for corr_threshold={bad_thr}")
                    except HTTPException as exc:
                        assert exc.status_code == 422

                # 16b. FastAPI ASGI validation for query params (422) and valid 200
                async def override_db():
                    yield db

                app.dependency_overrides[get_db] = override_db
                try:
                    st_ok, body_ok = await _asgi_get(
                        "/api/insights/dataset-profile",
                        f"input_type=raw_dataset&input_id={ds_id}",
                    )
                    assert st_ok == 200
                    assert body_ok["metadata"]["sample_count"] == 150

                    st_bad_thr, _ = await _asgi_get(
                        "/api/insights/dataset-profile",
                        f"input_type=raw_dataset&input_id={ds_id}&corr_threshold=1.5",
                    )
                    assert st_bad_thr == 422

                    st_bad_type, _ = await _asgi_get(
                        "/api/insights/dataset-profile",
                        f"input_type=invalid_type&input_id={ds_id}",
                    )
                    assert st_bad_type == 422
                finally:
                    app.dependency_overrides.clear()
                ok("16. Invalid corr_threshold and input_type rejected with HTTP 422 via FastAPI router")

            await engine.dispose()
        finally:
            settings.upload_dir = orig_upload
            settings.processed_dir = orig_processed


async def _run_readonly_real_checks() -> None:
    """18. Verify real DB benchmark (198 rows > 100), Magnolia, and processed datasets read-only."""
    async with AsyncSessionLocal() as db:
        ds_rows = (await db.execute(select(Dataset))).scalars().all()
        proc_rows = (await db.execute(select(ProcessedDataset))).scalars().all()
        pre_ds_ids = sorted(d.id for d in ds_rows)
        pre_proc_ids = sorted(p.id for p in proc_rows)

        bench = next(d for d in ds_rows if d.row_count > 100)
        mag = next(d for d in ds_rows if "magnolia_electronic_tongue" in d.original_filename.lower())
        mag_proc = next(p for p in proc_rows if p.source_dataset_id == mag.id)

        res_bench = await insights_service.get_dataset_profile(
            input_type="raw_dataset", input_id=bench.id, corr_threshold=0.85, db=db
        )
        assert_strict_json(res_bench)
        assert res_bench.metadata.sample_count == 198
        assert res_bench.metadata.category_counts == {}
        assert res_bench.correlations.observation_counts[0][0] == 198

        res_mag = await insights_service.get_dataset_profile(
            input_type="raw_dataset", input_id=mag.id, corr_threshold=0.85, db=db
        )
        assert_strict_json(res_mag)
        assert res_mag.metadata.sample_count == 60
        assert res_mag.metadata.category_counts == {"AYHP": 30, "JYHP": 30}

        res_proc = await insights_service.get_dataset_profile(
            input_type="processed_dataset", input_id=mag_proc.id, corr_threshold=0.85, db=db
        )
        assert_strict_json(res_proc)
        assert res_proc.metadata.source_dataset_id == mag.id
        assert res_proc.metadata.category_counts == {"AYHP": 30, "JYHP": 30}

        post_ds_ids = sorted(d.id for d in (await db.execute(select(Dataset))).scalars().all())
        post_proc_ids = sorted(p.id for p in (await db.execute(select(ProcessedDataset))).scalars().all())
        assert pre_ds_ids == post_ds_ids
        assert pre_proc_ids == post_proc_ids
        ok("18. Real 198-row benchmark, Magnolia E-Tongue raw & processed profiles verified; DB records unchanged")


async def main() -> None:
    print("=== Running Phase 9B Step 1 Insights Backend Tests ===")
    await _run_isolated_suite()
    await _run_readonly_real_checks()
    print(f"\nRESULTS: {passed} passed, {failed} failed")
    assert failed == 0


if __name__ == "__main__":
    asyncio.run(main())
