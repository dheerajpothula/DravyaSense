/**
 * Unified Experiment History API client (Module 08).
 * All requests go to /api/history, proxied to FastAPI by Vite.
 */

import { ApiError, handleResponse } from './datasets'

export { ApiError }

export type ExperimentType = 'pca' | 'tsne' | 'comparison' | 'evaluation'
export type HistorySortBy  = 'created_at' | 'name' | 'dataset' | 'experiment_type'
export type SortOrder      = 'asc' | 'desc'
export type HistoryStatus  = 'complete' | 'warning' | 'broken_reference'
export type InputType      = 'raw_dataset' | 'processed_dataset'

export interface DependencyRef {
  history_id:      string
  experiment_type: ExperimentType
  raw_id:          string
  name:            string | null
  available:       boolean
}

export interface UnifiedHistoryItem {
  history_id:                string
  raw_id:                    string
  experiment_type:           ExperimentType
  experiment_name:           string | null
  display_name:              string
  dataset_id:                string | null
  input_type:                InputType
  input_id:                  string
  dataset_name:              string
  dataset_available:         boolean
  preprocessing_summary:     string | null
  n_samples:                 number
  n_features:                number
  algorithm_or_method:       string
  status:                    HistoryStatus
  summary_metrics:           Record<string, unknown>
  source_module:             string
  origin_route:              string
  referenced_experiment_ids: string[]
  dependents_count:          number
  dependencies_available:    boolean
  sklearn_version:           string
  created_at:                string
}

export interface UnifiedHistoryListResponse {
  items:          UnifiedHistoryItem[]
  total:          number
  page:           number
  page_size:      number
  total_pages:    number
  counts_by_type: Record<ExperimentType, number>
  timezone_note:  string
}

export interface UnifiedHistoryDetail {
  history_id:                string
  raw_id:                    string
  experiment_type:           ExperimentType
  source_module:             string
  origin_route:              string
  metadata:                  UnifiedHistoryItem
  parameters:                Record<string, unknown>
  metrics:                   Record<string, unknown>
  warnings:                  string[]
  dataset_provenance:        Record<string, unknown>
  referenced_experiment_ids: string[]
  dependencies:              DependencyRef[]
  dependents_count:          number
  dependent_snapshots:       DependencyRef[]
  dependency_status:         'satisfied' | 'broken_reference' | 'not_applicable'
  broken_reason:             string | null
  result:                    Record<string, unknown> | null
}

export interface DeleteHistoryResponse {
  deleted_history_id:   string
  experiment_type:      ExperimentType
  raw_id:               string
  message:              string
  preserved_references: string[]
}

export interface DependentSnapshotConflictItem {
  history_id:    string
  id:            string
  snapshot_name: string | null
}

export class HistoryConflictError extends Error {
  constructor(
    message: string,
    public readonly historyId: string,
    public readonly dependentsCount: number,
    public readonly dependentSnapshots: DependentSnapshotConflictItem[],
  ) {
    super(message)
    this.name = 'HistoryConflictError'
  }
}

export interface HistoryListParams {
  search?:            string
  experiment_type?:   ExperimentType[]
  source_dataset_id?: string
  input_type?:        InputType | ''
  date_from?:         string
  date_to?:           string
  sort_by?:           HistorySortBy
  sort_order?:        SortOrder
  page?:              number
  page_size?:         number
  signal?:            AbortSignal
}

export async function listHistoryExperiments(
  params: HistoryListParams = {},
): Promise<UnifiedHistoryListResponse> {
  const qs = new URLSearchParams()
  if (params.search?.trim()) qs.set('search', params.search.trim())
  if (params.experiment_type && params.experiment_type.length > 0 && params.experiment_type.length < 4) {
    for (const t of params.experiment_type) {
      qs.append('experiment_type', t)
    }
  }
  if (params.source_dataset_id) qs.set('source_dataset_id', params.source_dataset_id)
  if (params.input_type)        qs.set('input_type', params.input_type)
  if (params.date_from)         qs.set('date_from', params.date_from)
  if (params.date_to)           qs.set('date_to', params.date_to)
  if (params.sort_by)           qs.set('sort_by', params.sort_by)
  if (params.sort_order)        qs.set('sort_order', params.sort_order)
  if (params.page)              qs.set('page', String(params.page))
  if (params.page_size)         qs.set('page_size', String(params.page_size))

  const q = qs.toString()
  const res = await fetch(`/api/history/experiments${q ? `?${q}` : ''}`, {
    signal: params.signal,
  })
  return handleResponse<UnifiedHistoryListResponse>(res)
}

export async function getHistoryDetail(
  historyId: string,
  signal?: AbortSignal,
): Promise<UnifiedHistoryDetail> {
  const res = await fetch(`/api/history/experiments/${encodeURIComponent(historyId)}`, {
    signal,
  })
  return handleResponse<UnifiedHistoryDetail>(res)
}

export async function deleteHistoryExperiment(
  historyId: string,
): Promise<DeleteHistoryResponse> {
  const res = await fetch(`/api/history/experiments/${encodeURIComponent(historyId)}`, {
    method: 'DELETE',
  })

  if (res.status === 409) {
    let msg = 'Cannot delete experiment while comparison snapshots depend on it.'
    let dependentsCount = 0
    let dependentSnapshots: DependentSnapshotConflictItem[] = []
    try {
      const body = await res.json()
      const d = body?.detail
      if (d && typeof d === 'object') {
        if (typeof d.message === 'string') msg = d.message
        if (typeof d.dependents_count === 'number') dependentsCount = d.dependents_count
        if (Array.isArray(d.dependent_snapshots)) dependentSnapshots = d.dependent_snapshots
      } else if (typeof d === 'string') {
        msg = d
      }
    } catch { /* ignore JSON parse errors */ }
    throw new HistoryConflictError(msg, historyId, dependentsCount, dependentSnapshots)
  }

  return handleResponse<DeleteHistoryResponse>(res)
}
