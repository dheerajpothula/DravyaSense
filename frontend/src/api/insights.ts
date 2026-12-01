/**
 * Research Insights API client (Module 09).
 *
 * Consumes GET /api/insights/dataset-profile and reuses existing Dataset,
 * Preprocessing, PCA, t-SNE, Evaluation, Comparison, and History API clients
 * without duplicating computation or existing endpoint logic.
 */

import {
  ApiError,
  type DatasetDetail,
  type DatasetSummary,
  type StatisticsResponse,
  getDataset,
  getStatistics,
  handleResponse,
  listDatasets,
} from './datasets'
import {
  type ProcessedDatasetDetail,
  type ProcessedDatasetSummary,
  getProcessedDetail,
  listProcessedDatasets,
} from './preprocessing'
import {
  type PcaExperimentSummary,
  type PcaResult,
  getPcaExperiment,
  listPcaExperiments,
} from './pca'
import {
  type TsneExperimentSummary,
  type TsneResult,
  getTsneExperiment,
  listTsneExperiments,
} from './tsne'
import {
  type EvaluationExperimentSummary,
  type EvaluationResult,
  getEvaluationExperiment,
  listEvaluationExperiments,
} from './evaluation'
import {
  type CompareSnapshotDetail,
  type CompareSnapshotSummary,
  getComparisonSnapshot,
  listComparisonSnapshots,
} from './compare'
import {
  type HistoryListParams,
  type UnifiedHistoryDetail,
  type UnifiedHistoryListResponse,
  getHistoryDetail,
  listHistoryExperiments,
} from './history'

export {
  ApiError,
  getComparisonSnapshot,
  getDataset,
  getEvaluationExperiment,
  getHistoryDetail,
  getPcaExperiment,
  getProcessedDetail,
  getStatistics,
  getTsneExperiment,
  listComparisonSnapshots,
  listDatasets,
  listEvaluationExperiments,
  listHistoryExperiments,
  listPcaExperiments,
  listProcessedDatasets,
  listTsneExperiments,
}

export type {
  CompareSnapshotDetail,
  CompareSnapshotSummary,
  DatasetDetail,
  DatasetSummary,
  EvaluationExperimentSummary,
  EvaluationResult,
  HistoryListParams,
  PcaExperimentSummary,
  PcaResult,
  ProcessedDatasetDetail,
  ProcessedDatasetSummary,
  StatisticsResponse,
  TsneExperimentSummary,
  TsneResult,
  UnifiedHistoryDetail,
  UnifiedHistoryListResponse,
}

export type InputType = 'raw_dataset' | 'processed_dataset'

// ── Dataset Quality Schema (matches backend/app/schemas/preprocessing.py) ──

export interface ColumnQuality {
  column:        string
  missing_count: number
  missing_pct:   number
  invalid_count: number
  invalid_pct:   number
  unique_count:  number
}

export interface QualityReport {
  dataset_id:           string
  dataset_name:         string
  row_count:            number
  sensor_columns:       string[]
  total_missing:        number
  total_invalid:        number
  duplicate_rows:       number
  duplicate_sample_ids: string[]
  columns:              ColumnQuality[]
}

// ── Insights Profile Contracts (matches backend/app/schemas/insights.py) ──

export interface DatasetProfileMetadata {
  input_type:            InputType
  input_id:              string
  source_dataset_id:     string
  dataset_name:          string
  measurement_type:      string | null
  source_attribution:    string | null
  preprocessing_summary: string | null
  scaler_type:           string | null
  sample_count:          number
  sensor_feature_count:  number
  sensor_columns:        string[]
  category_column:       string | null
  sample_id_column:      string | null
  category_counts:       Record<string, number>
  column_units:          Record<string, string>
}

export interface SensorChannelDiagnostics {
  column:           string
  unit:             string | null
  valid_count:      number
  missing_count:    number
  invalid_count:    number
  unique_count:     number
  mean:             number | null
  std:              number | null
  variance:         number | null
  min:              number | null
  q1:               number | null
  median:           number | null
  q3:               number | null
  max:              number | null
  iqr:              number | null
  range:            number | null
  skewness:         number | null
  kurtosis:         number | null
  cv:               number | null
  is_zero_variance: boolean
  is_near_constant: boolean
}

export interface HighCorrelationPair {
  sensor_a:          string
  sensor_b:          string
  correlation:       number
  abs_correlation:   number
  observation_count: number
}

export interface CorrelationDiagnostics {
  sensor_columns:         string[]
  threshold:              number
  method:                 'pearson'
  association_note:       string
  matrix:                 (number | null)[][]
  observation_counts:     number[][]
  high_correlation_pairs: HighCorrelationPair[]
}

export interface ColumnQualityDiagnostic {
  column:               string
  missing_count:        number
  missing_pct:          number
  invalid_count:        number
  invalid_pct:          number
  unique_count:         number
  is_zero_variance:     boolean
  is_near_constant:     boolean
  iqr_outlier_count:    number
  zscore_outlier_count: number
}

export interface DatasetQualityDiagnostics {
  total_missing:            number
  total_invalid:            number
  duplicate_rows:           number
  duplicate_row_sample_ids: string[]
  duplicate_id_count:       number
  duplicate_ids:            string[]
  zero_variance_channels:   string[]
  near_constant_channels:   string[]
  columns:                  ColumnQualityDiagnostic[]
}

export interface DatasetProfileResponse {
  std_convention: string
  metadata:       DatasetProfileMetadata
  sensors:        SensorChannelDiagnostics[]
  correlations:   CorrelationDiagnostics
  quality:        DatasetQualityDiagnostics
  warnings:       string[]
}

// ── Profile & Quality Endpoints ──────────────────────────────────

export interface DatasetProfileParams {
  inputType:      InputType
  inputId:        string
  corrThreshold?: number
  signal?:        AbortSignal
}

export async function getDatasetProfile(
  params: DatasetProfileParams,
): Promise<DatasetProfileResponse> {
  const threshold = params.corrThreshold ?? 0.85
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error('corrThreshold must be a finite number between 0 and 1.')
  }

  const qs = new URLSearchParams({
    input_type:     params.inputType,
    input_id:       params.inputId,
    corr_threshold: String(threshold),
  })

  const res = await fetch(`/api/insights/dataset-profile?${qs.toString()}`, {
    signal: params.signal,
  })
  return handleResponse<DatasetProfileResponse>(res)
}

export async function getRawDatasetProfile(
  datasetId: string,
  corrThreshold = 0.85,
  signal?: AbortSignal,
): Promise<DatasetProfileResponse> {
  return getDatasetProfile({
    inputType: 'raw_dataset',
    inputId:   datasetId,
    corrThreshold,
    signal,
  })
}

export async function getProcessedDatasetProfile(
  processedId: string,
  corrThreshold = 0.85,
  signal?: AbortSignal,
): Promise<DatasetProfileResponse> {
  return getDatasetProfile({
    inputType: 'processed_dataset',
    inputId:   processedId,
    corrThreshold,
    signal,
  })
}

export async function getDatasetQuality(
  datasetId: string,
  signal?: AbortSignal,
): Promise<QualityReport> {
  const res = await fetch(`/api/datasets/${encodeURIComponent(datasetId)}/quality`, {
    signal,
  })
  return handleResponse<QualityReport>(res)
}

export interface InsightsDatasetBundle {
  datasetDetail:     DatasetDetail
  qualityReport:     QualityReport
  rawProfile:        DatasetProfileResponse
  processedVersions: ProcessedDatasetSummary[]
  processedDetail:   ProcessedDatasetDetail | null
  processedProfile:  DatasetProfileResponse | null
  history:           UnifiedHistoryListResponse
}

/**
 * Fetch the read-only context bundle for a source dataset (plus optional
 * processed version and matching unified experiment history).
 */
export async function loadInsightsDatasetContext(params: {
  datasetId:      string
  processedId?:   string | null
  corrThreshold?: number
  signal?:        AbortSignal
}): Promise<InsightsDatasetBundle> {
  const { datasetId, processedId = null, corrThreshold = 0.85, signal } = params

  const [
    datasetDetail,
    qualityReport,
    rawProfile,
    processedVersions,
    history,
    processedDetail,
    processedProfile,
  ] = await Promise.all([
    getDataset(datasetId),
    getDatasetQuality(datasetId, signal),
    getRawDatasetProfile(datasetId, corrThreshold, signal),
    listProcessedDatasets(datasetId),
    listHistoryExperiments({
      source_dataset_id: datasetId,
      page:              1,
      page_size:         100,
      signal,
    }),
    processedId ? getProcessedDetail(processedId) : Promise.resolve(null),
    processedId
      ? getProcessedDatasetProfile(processedId, corrThreshold, signal)
      : Promise.resolve(null),
  ])

  return {
    datasetDetail,
    qualityReport,
    rawProfile,
    processedVersions,
    processedDetail,
    processedProfile,
    history,
  }
}
