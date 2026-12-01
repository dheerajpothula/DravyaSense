"""
Read-only Dataset Profile engine for Module 09 — Research Insights.

Design guarantees:
- Strictly read-only: never modifies CSVs, database records, or schemas.
- Reuses existing DB lookup (`dataset_service._get_or_404`, `_parse_file`,
  `preprocessing_service._get_processed_or_404`), role parsing, and quality /
  outlier helpers without reimplementing existing endpoints.
- Preserves visibility of ALL assigned sensor columns, including zero-variance,
  near-constant, and NaN/Inf channels (unlike `feature_loader._build_bundle()`,
  which drops zero-variance columns and rejects datasets containing NaN/Inf).
- Never passes `sample_id` or `category` metadata into sensor statistics or
  correlation matrices.
- Never applies double preprocessing to `processed_dataset` inputs.
- Never emits `NaN` or `Infinity` floats in serialized output.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.schemas.insights import (
    ColumnQualityDiagnostic,
    CorrelationDiagnostics,
    DatasetProfileMetadata,
    DatasetProfileResponse,
    DatasetQualityDiagnostics,
    HighCorrelationPair,
    InputType,
    SensorChannelDiagnostics,
)
from app.services import preprocessing_service
from app.services.dataset_service import _get_or_404, _parse_file
from app.services.feature_loader import _summarise_pipeline
from app.services.preprocessing_service import _get_processed_or_404, _get_sample_id

settings = get_settings()

# Thresholds grounded in IEEE-754 float64 precision for scale-invariant guards
_ZERO_MEAN_CV_EPS = 1e-12
_NEAR_CONST_REL_TOL = 1e-8


def _finite_or_none(value: float | int | np.floating | np.integer | None) -> float | None:
    """Return a finite Python float, or None when NaN/Inf/unavailable."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_json_dict(raw_json: str | None) -> dict[str, Any]:
    """Safely decode a JSON object string into a dict."""
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _parse_units(raw_units: str | None, allowed_cols: list[str]) -> dict[str, str]:
    """Parse stored column units dict filtered cleanly to known string values."""
    parsed = _parse_json_dict(raw_units)
    allowed_set = set(allowed_cols)
    return {
        str(k): str(v)
        for k, v in parsed.items()
        if isinstance(v, str) and (not allowed_set or str(k) in allowed_set)
    }


def _extract_numeric_parts(
    series: pd.Series,
) -> tuple[np.ndarray, int, int, int, pd.Series]:
    """
    Separate finite observations, missing values (NaN), and invalid values
    (Inf / -Inf / non-numeric strings) without mutating or fabricating data.

    Returns:
        finite_vals, missing_count, invalid_count, unique_count, clean_float_series
        where `clean_float_series` has finite floats and NaN elsewhere (for
        pairwise-complete correlation only).
    """
    n_missing = int(series.isna().sum())
    n_unique = int(series.nunique(dropna=True))

    if pd.api.types.is_numeric_dtype(series):
        float_series = series.astype(float)
        n_invalid = int(np.isinf(float_series).sum())
        clean_series = float_series.mask(np.isinf(float_series), np.nan)
    else:
        non_null_mask = series.notna()
        coerced = pd.to_numeric(series, errors="coerce").astype(float)
        # Non-null entries that coerced to NaN OR numeric Inf/-Inf count as invalid
        coerced_failed = int((non_null_mask & coerced.isna()).sum())
        inf_mask = np.isinf(coerced.fillna(0.0))
        n_invalid = coerced_failed + int(inf_mask.sum())
        clean_series = coerced.mask(np.isinf(coerced), np.nan)

    finite_vals = clean_series.dropna().to_numpy(dtype=float)
    return finite_vals, n_missing, n_invalid, n_unique, clean_series


def _compute_channel_diagnostics(
    col: str,
    series: pd.Series,
    unit: str | None,
) -> tuple[SensorChannelDiagnostics, pd.Series, list[str]]:
    """Compute descriptive stats, CV, and zero-variance / near-constant flags."""
    warnings_out: list[str] = []
    finite_vals, n_missing, n_invalid, n_unique, clean_series = _extract_numeric_parts(
        series
    )
    n_valid = int(len(finite_vals))

    if n_valid == 0:
        if len(series) > 0:
            warnings_out.append(
                f"Channel '{col}' has 0 valid finite measurements "
                f"(missing={n_missing}, invalid={n_invalid}); descriptive statistics are unavailable."
            )
        return (
            SensorChannelDiagnostics(
                column=col,
                unit=unit,
                valid_count=0,
                missing_count=n_missing,
                invalid_count=n_invalid,
                unique_count=n_unique,
            ),
            clean_series,
            warnings_out,
        )

    mean_val = _finite_or_none(np.mean(finite_vals))
    min_val = _finite_or_none(np.min(finite_vals))
    max_val = _finite_or_none(np.max(finite_vals))
    q1_val = _finite_or_none(np.quantile(finite_vals, 0.25))
    median_val = _finite_or_none(np.median(finite_vals))
    q3_val = _finite_or_none(np.quantile(finite_vals, 0.75))
    iqr_val = (
        _finite_or_none(q3_val - q1_val)
        if q1_val is not None and q3_val is not None
        else None
    )
    range_val = (
        _finite_or_none(max_val - min_val)
        if min_val is not None and max_val is not None
        else None
    )

    std_val: float | None = None
    var_val: float | None = None
    is_zero_var = False
    is_near_const = False
    cv_val: float | None = None
    skew_val: float | None = None
    kurt_val: float | None = None

    if n_valid >= 2:
        var_raw = float(np.var(finite_vals, ddof=1))
        std_raw = float(np.std(finite_vals, ddof=1))
        var_val = _finite_or_none(var_raw)
        std_val = _finite_or_none(std_raw)

        # Constant across all valid samples
        if range_val == 0.0 or var_val == 0.0:
            is_zero_var = True
            std_val = 0.0
            var_val = 0.0
        elif (
            std_val is not None
            and mean_val is not None
            and std_val <= _NEAR_CONST_REL_TOL * max(1.0, abs(mean_val))
        ):
            is_near_const = True

        # CV = std / |mean|, suppressed when mean is zero or numerically negligible
        if (
            std_val is not None
            and mean_val is not None
            and abs(mean_val) > _ZERO_MEAN_CV_EPS
        ):
            cv_val = _finite_or_none(std_val / abs(mean_val))
        elif std_val is not None and mean_val is not None:
            warnings_out.append(
                f"Coefficient of variation for '{col}' is unavailable because "
                f"the sample mean ({mean_val:.3g}) is zero or near zero."
            )

    if not is_zero_var and n_valid >= 3:
        skew_val = _finite_or_none(scipy_stats.skew(finite_vals))
    if not is_zero_var and n_valid >= 4:
        kurt_val = _finite_or_none(scipy_stats.kurtosis(finite_vals))

    return (
        SensorChannelDiagnostics(
            column=col,
            unit=unit,
            valid_count=n_valid,
            missing_count=n_missing,
            invalid_count=n_invalid,
            unique_count=n_unique,
            mean=mean_val,
            std=std_val,
            variance=var_val,
            min=min_val,
            q1=q1_val,
            median=median_val,
            q3=q3_val,
            max=max_val,
            iqr=iqr_val,
            range=range_val,
            skewness=skew_val,
            kurtosis=kurt_val,
            cv=cv_val,
            is_zero_variance=is_zero_var,
            is_near_constant=is_near_const,
        ),
        clean_series,
        warnings_out,
    )


def _compute_correlations(
    sensor_cols: list[str],
    clean_cols: dict[str, pd.Series],
    zero_var_set: set[str],
    corr_threshold: float,
) -> CorrelationDiagnostics:
    """
    Compute full-dataset pairwise Pearson correlations using valid finite
    paired observations only. Zero-variance or <2-pair cells yield null.
    """
    p = len(sensor_cols)
    matrix: list[list[float | None]] = [[None for _ in range(p)] for _ in range(p)]
    obs_counts: list[list[int]] = [[0 for _ in range(p)] for _ in range(p)]
    high_pairs: list[HighCorrelationPair] = []

    if p == 0:
        return CorrelationDiagnostics(
            sensor_columns=[],
            threshold=corr_threshold,
            matrix=[],
            observation_counts=[],
            high_correlation_pairs=[],
        )

    arrays = {c: clean_cols[c].to_numpy(dtype=float) for c in sensor_cols}
    finite_masks = {c: np.isfinite(arrays[c]) for c in sensor_cols}

    for i, col_i in enumerate(sensor_cols):
        xi = arrays[col_i]
        mi = finite_masks[col_i]
        for j in range(i, p):
            col_j = sensor_cols[j]
            if i == j:
                count = int(mi.sum())
                obs_counts[i][j] = count
                if col_i not in zero_var_set and count >= 2:
                    # Guard against subtle constant slice if n_valid >= 2
                    vals = xi[mi]
                    if np.ptp(vals) > 0.0:
                        matrix[i][j] = 1.0
                continue

            mj = finite_masks[col_j]
            both = mi & mj
            count = int(both.sum())
            obs_counts[i][j] = count
            obs_counts[j][i] = count

            if (
                col_i in zero_var_set
                or col_j in zero_var_set
                or count < 2
            ):
                continue

            vi = xi[both]
            vj = arrays[col_j][both]
            # Constant within pairwise valid subset => Pearson r is undefined
            if np.ptp(vi) == 0.0 or np.ptp(vj) == 0.0:
                continue

            vi_c = vi - np.mean(vi)
            vj_c = vj - np.mean(vj)
            denom = float(math.sqrt(float(np.sum(vi_c * vi_c) * np.sum(vj_c * vj_c))))
            if denom <= 0.0 or not math.isfinite(denom):
                continue

            r_raw = float(np.sum(vi_c * vj_c)) / denom
            if not math.isfinite(r_raw):
                continue
            r_clamped = max(-1.0, min(1.0, r_raw))

            matrix[i][j] = r_clamped
            matrix[j][i] = r_clamped

            abs_r = abs(r_clamped)
            if abs_r >= corr_threshold:
                high_pairs.append(
                    HighCorrelationPair(
                        sensor_a=col_i,
                        sensor_b=col_j,
                        correlation=r_clamped,
                        abs_correlation=abs_r,
                        observation_count=count,
                    )
                )

    high_pairs.sort(key=lambda pair: (-pair.abs_correlation, pair.sensor_a, pair.sensor_b))

    return CorrelationDiagnostics(
        sensor_columns=sensor_cols,
        threshold=corr_threshold,
        matrix=matrix,
        observation_counts=obs_counts,
        high_correlation_pairs=high_pairs,
    )


def _compute_outlier_counts_for_df(
    df: pd.DataFrame,
    sensor_cols: list[str],
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> dict[str, tuple[int, int]]:
    """
    Compute per-channel (iqr_count, zscore_count) matching preprocessing_service
    thresholds cleanly while staying resilient to non-numeric columns.
    """
    counts: dict[str, tuple[int, int]] = {}
    for col in sensor_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            coerced = pd.to_numeric(series, errors="coerce")
            non_null = coerced.dropna()
        else:
            non_null = series.dropna()

        finite = non_null[np.isfinite(non_null)] if len(non_null) > 0 else non_null
        if len(finite) == 0:
            counts[col] = (0, 0)
            continue

        q1 = float(finite.quantile(0.25))
        q3 = float(finite.quantile(0.75))
        iqr_val = q3 - q1
        lower = q1 - iqr_multiplier * iqr_val
        upper = q3 + iqr_multiplier * iqr_val
        iqr_cnt = int(((non_null < lower) | (non_null > upper)).sum())

        mean = float(finite.mean())
        std = float(finite.std()) if len(finite) > 1 else 0.0
        if std == 0.0 or not math.isfinite(std):
            z_cnt = 0
        else:
            z_scores = (non_null - mean) / std
            z_cnt = int((z_scores.abs() > zscore_threshold).sum())

        counts[col] = (iqr_cnt, z_cnt)
    return counts


def _extract_category_counts(
    df: pd.DataFrame,
    category_col: str | None,
) -> dict[str, int]:
    """Count non-empty category labels separately from sensor features."""
    if not category_col or category_col not in df.columns:
        return {}
    labels = [
        str(v).strip()
        for v in df[category_col]
        if pd.notna(v) and str(v).strip() != ""
    ]
    return dict(sorted(Counter(labels).items()))


def _find_duplicate_ids(
    df: pd.DataFrame,
    sample_id_col: str | None,
) -> tuple[int, list[str]]:
    """Identify duplicate non-null identifiers in the sample_id column."""
    if not sample_id_col or sample_id_col not in df.columns or len(df) == 0:
        return 0, []
    series = df[sample_id_col].dropna().astype(str)
    dup_mask = series.duplicated(keep=False)
    if not dup_mask.any():
        return 0, []
    dup_vals = series[dup_mask].tolist()
    # Preserve unique duplicate IDs in deterministic order + count of offending rows
    seen: list[str] = []
    seen_set: set[str] = set()
    for val in dup_vals:
        if val not in seen_set:
            seen_set.add(val)
            seen.append(val)
    return len(dup_vals), seen


async def get_dataset_profile(
    *,
    input_type: InputType,
    input_id: str,
    corr_threshold: float,
    db: AsyncSession,
) -> DatasetProfileResponse:
    """
    Build a read-only full-dataset profile for a raw or processed dataset.

    Raises:
        LookupError / FileNotFoundError: when input record or file is missing (HTTP 404).
        ValueError: when parameters are invalid or no sensor columns are assigned (HTTP 422).
    """
    if not math.isfinite(corr_threshold) or corr_threshold < 0.0 or corr_threshold > 1.0:
        raise ValueError("corr_threshold must be a finite number between 0.0 and 1.0.")

    warnings_out: list[str] = []

    if input_type == "raw_dataset":
        dataset = await _get_or_404(input_id, db)
        file_path = settings.upload_dir_abs / dataset.stored_filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Raw file for dataset '{input_id}' not found on disk."
            )

        suffix = Path(dataset.stored_filename).suffix.lower()
        df = _parse_file(file_path.read_bytes(), suffix)

        roles = _parse_json_dict(dataset.column_roles)
        sensor_cols = [c for c, r in roles.items() if r == "sensor" and c in df.columns]
        sample_id_col = next(
            (c for c, r in roles.items() if r == "sample_id" and c in df.columns),
            None,
        )
        category_col = next(
            (c for c, r in roles.items() if r == "category" and c in df.columns),
            None,
        )

        if not sensor_cols:
            raise ValueError(
                f"Dataset '{input_id}' has no columns assigned the 'sensor' role."
            )

        source_dataset_id = dataset.id
        dataset_name = dataset.original_filename
        measurement_type = dataset.measurement_type
        source_attribution = dataset.source_attribution
        preprocessing_summary = None
        scaler_type = None
        column_units = _parse_units(dataset.column_units, sensor_cols)

        # Reuse preprocessing_service quality & outlier checks directly for raw datasets
        quality_report = await preprocessing_service.analyze_quality(input_id, db)
        outlier_report = await preprocessing_service.detect_outliers(input_id, db)
        outlier_map = {
            o.column: (o.iqr.outlier_count, o.zscore.outlier_count)
            for o in outlier_report.outliers
        }
        dup_rows = quality_report.duplicate_rows
        dup_row_sids = list(quality_report.duplicate_sample_ids)

    else:
        record = await _get_processed_or_404(input_id, db)
        file_path = settings.processed_dir_abs / record.processed_filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Processed file for '{input_id}' not found on disk."
            )

        df = pd.read_csv(file_path, encoding="utf-8")
        source_dataset = await _get_or_404(record.source_dataset_id, db)
        source_roles = _parse_json_dict(source_dataset.column_roles)

        selected_features_raw = json.loads(record.selected_features or "[]")
        sample_id_col = next(
            (c for c, r in source_roles.items() if r == "sample_id" and c in df.columns),
            None,
        )
        category_cols = [
            c for c, r in source_roles.items() if r == "category" and c in df.columns
        ]
        category_col = category_cols[0] if category_cols else None
        excluded_meta = set(filter(None, [sample_id_col] + category_cols))

        sensor_cols = [
            c
            for c in selected_features_raw
            if c in df.columns and c not in excluded_meta
        ]
        if not sensor_cols:
            raise ValueError(
                f"Processed dataset '{input_id}' has no valid sensor feature columns."
            )

        cfg = _parse_json_dict(record.pipeline_config)
        scaler_type = (
            str(cfg.get("scaling_method"))
            if cfg.get("scaling_method") is not None
            else None
        )
        source_dataset_id = record.source_dataset_id
        dataset_name = record.source_filename
        measurement_type = source_dataset.measurement_type
        source_attribution = source_dataset.source_attribution
        preprocessing_summary = _summarise_pipeline(record.pipeline_config)
        column_units = _parse_units(record.column_units, sensor_cols)

        outlier_map = _compute_outlier_counts_for_df(df, sensor_cols)
        if sensor_cols and len(df) > 0:
            dup_mask = df[sensor_cols].duplicated(keep=False)
            dup_rows = int(dup_mask.sum())
            dup_row_sids = [
                _get_sample_id(df, idx, sample_id_col)
                for idx in df.index[dup_mask].tolist()
            ]
        else:
            dup_rows = 0
            dup_row_sids = []

    n_rows = int(len(df))
    category_counts = _extract_category_counts(df, category_col)
    dup_id_count, dup_ids = _find_duplicate_ids(df, sample_id_col)

    sensors: list[SensorChannelDiagnostics] = []
    clean_cols: dict[str, pd.Series] = {}
    zero_var_channels: list[str] = []
    near_const_channels: list[str] = []
    col_quality_list: list[ColumnQualityDiagnostic] = []
    total_missing = 0
    total_invalid = 0

    for col in sensor_cols:
        diag, clean_series, col_warnings = _compute_channel_diagnostics(
            col=col,
            series=df[col],
            unit=column_units.get(col),
        )
        sensors.append(diag)
        clean_cols[col] = clean_series
        warnings_out.extend(col_warnings)

        if diag.is_zero_variance:
            zero_var_channels.append(col)
        if diag.is_near_constant:
            near_const_channels.append(col)

        total_missing += diag.missing_count
        total_invalid += diag.invalid_count
        iqr_cnt, z_cnt = outlier_map.get(col, (0, 0))

        col_quality_list.append(
            ColumnQualityDiagnostic(
                column=col,
                missing_count=diag.missing_count,
                missing_pct=round(diag.missing_count / n_rows * 100.0, 2) if n_rows else 0.0,
                invalid_count=diag.invalid_count,
                invalid_pct=round(diag.invalid_count / n_rows * 100.0, 2) if n_rows else 0.0,
                unique_count=diag.unique_count,
                is_zero_variance=diag.is_zero_variance,
                is_near_constant=diag.is_near_constant,
                iqr_outlier_count=iqr_cnt,
                zscore_outlier_count=z_cnt,
            )
        )

    if zero_var_channels:
        warnings_out.append(
            f"Zero-variance sensor channel(s) detected: {', '.join(zero_var_channels)}. "
            "All correlations involving constant channels are reported as unavailable (null)."
        )
    if near_const_channels:
        warnings_out.append(
            f"Near-constant sensor channel(s) detected: {', '.join(near_const_channels)}."
        )
    if total_missing > 0 or total_invalid > 0:
        warnings_out.append(
            f"Dataset contains {total_missing} missing (NaN) and {total_invalid} invalid "
            "(Inf/non-numeric) sensor reading(s). Descriptive stats use finite readings only "
            "and correlations use pairwise-complete finite observations without imputation."
        )
    if dup_rows > 0:
        warnings_out.append(
            f"{dup_rows} sample row(s) share identical readings across all sensor channels."
        )
    if dup_id_count > 0:
        warnings_out.append(
            f"{dup_id_count} sample row(s) carry duplicate sample identifiers: "
            f"{', '.join(dup_ids[:10])}"
        )

    correlations = _compute_correlations(
        sensor_cols=sensor_cols,
        clean_cols=clean_cols,
        zero_var_set=set(zero_var_channels),
        corr_threshold=corr_threshold,
    )

    metadata = DatasetProfileMetadata(
        input_type=input_type,
        input_id=input_id,
        source_dataset_id=source_dataset_id,
        dataset_name=dataset_name,
        measurement_type=measurement_type,
        source_attribution=source_attribution,
        preprocessing_summary=preprocessing_summary,
        scaler_type=scaler_type,
        sample_count=n_rows,
        sensor_feature_count=len(sensor_cols),
        sensor_columns=sensor_cols,
        category_column=category_col,
        sample_id_column=sample_id_col,
        category_counts=category_counts,
        column_units=column_units,
    )

    quality = DatasetQualityDiagnostics(
        total_missing=total_missing,
        total_invalid=total_invalid,
        duplicate_rows=dup_rows,
        duplicate_row_sample_ids=dup_row_sids,
        duplicate_id_count=dup_id_count,
        duplicate_ids=dup_ids,
        zero_variance_channels=zero_var_channels,
        near_constant_channels=near_const_channels,
        columns=col_quality_list,
    )

    return DatasetProfileResponse(
        metadata=metadata,
        sensors=sensors,
        correlations=correlations,
        quality=quality,
        warnings=warnings_out,
    )
