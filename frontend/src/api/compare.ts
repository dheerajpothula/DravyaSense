/**
 * Comparison workspace API helpers
 *
 * Transient runs call /api/pca/run and /api/tsne/run in parallel using
 * identical input parameters.  Snapshot persistence uses /api/compare/snapshots.
 */

import { handleResponse, ApiError } from './datasets'
import { type PcaRunRequest, type PcaResult, runPca } from './pca'
import { type TsneRunRequest, type TsneResult, runTsne } from './tsne'
export { ApiError }

export type { PcaResult, TsneResult }
export type { PcaRunRequest, TsneRunRequest }

// ── Shared request shape ──────────────────────────────────────────

export interface CompareRunRequest {
  /** Identical to both PCA and t-SNE input fields. */
  input_type:      'raw_dataset' | 'processed_dataset'
  input_id:        string
  feature_columns: string[] | null

  // PCA-specific
  pca_n_components: number

  // t-SNE-specific
  tsne_perplexity:         number
  tsne_learning_rate:      number | 'auto'
  tsne_max_iter:           number
  tsne_random_state:       number
  tsne_metric:             string
  tsne_init:               'pca' | 'random'
  tsne_early_exaggeration: number
}

export interface CompareResult {
  pca:  PcaResult
  tsne: TsneResult
}

// ── Parallel execution (transient — no DB write) ──────────────────

export async function runComparison(req: CompareRunRequest): Promise<CompareResult> {
  const pcaReq: PcaRunRequest = {
    input_type:      req.input_type,
    input_id:        req.input_id,
    n_components:    req.pca_n_components,
    feature_columns: req.feature_columns,
  }

  const tsneReq: TsneRunRequest = {
    input_type:         req.input_type,
    input_id:           req.input_id,
    n_components:       2,
    perplexity:         req.tsne_perplexity,
    learning_rate:      req.tsne_learning_rate,
    early_exaggeration: req.tsne_early_exaggeration,
    max_iter:           req.tsne_max_iter,
    random_state:       req.tsne_random_state,
    metric:             req.tsne_metric,
    init:               req.tsne_init,
    feature_columns:    req.feature_columns,
  }

  const [pca, tsne] = await Promise.all([runPca(pcaReq), runTsne(tsneReq)])
  return { pca, tsne }
}

// ── Snapshot persistence types & endpoints ────────────────────────

export interface CompareSnapshotCreateRequest {
  snapshot_name:           string
  input_type:              'raw_dataset' | 'processed_dataset'
  input_id:                string
  feature_columns:         string[] | null
  pca_experiment_id?:      string | null
  tsne_experiment_id?:     string | null
  pca_n_components:        number
  tsne_n_components:       number
  tsne_perplexity:         number
  tsne_learning_rate:      number | 'auto'
  tsne_early_exaggeration: number
  tsne_max_iter:           number
  tsne_random_state:       number
  tsne_metric:             string
  tsne_init:               'pca' | 'random'
}

export interface CompareSnapshotSummary {
  id:                    string
  snapshot_name:         string | null
  pca_experiment_id:     string
  tsne_experiment_id:    string
  input_type:            string
  input_id:              string
  source_filename:       string
  preprocessing_summary: string | null
  n_samples:             number
  n_features:            number
  pca_n_components:      number
  tsne_n_components:     number
  tsne_perplexity:       number
  tsne_learning_rate:    number
  tsne_max_iter:         number
  tsne_random_state:     number
  sklearn_version:       string
  created_at:            string
}

export interface CompareSnapshotDetail {
  id:                    string
  snapshot_name:         string | null
  pca_experiment_id:     string
  tsne_experiment_id:    string
  input_type:            'raw_dataset' | 'processed_dataset'
  input_id:              string
  source_dataset_id:     string | null
  source_filename:       string
  preprocessing_summary: string | null
  preprocessing_config:  Record<string, unknown> | null
  n_samples:             number
  n_features:            number
  feature_columns:       string[]
  sample_ids:            string[]
  sklearn_version:       string
  created_at:            string
  pca:                   PcaResult
  tsne:                  TsneResult
}

export interface DeleteSnapshotResponse {
  deleted_id: string
  message:    string
}

export async function saveComparisonSnapshot(
  req: CompareSnapshotCreateRequest,
): Promise<CompareSnapshotDetail> {
  const res = await fetch('/api/compare/snapshots', {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(req),
  })
  return handleResponse<CompareSnapshotDetail>(res)
}

export async function listComparisonSnapshots(): Promise<CompareSnapshotSummary[]> {
  const res = await fetch('/api/compare/snapshots')
  return handleResponse<CompareSnapshotSummary[]>(res)
}

export async function getComparisonSnapshot(id: string): Promise<CompareSnapshotDetail> {
  const res = await fetch(`/api/compare/snapshots/${id}`)
  return handleResponse<CompareSnapshotDetail>(res)
}

export async function deleteComparisonSnapshot(id: string): Promise<DeleteSnapshotResponse> {
  const res = await fetch(`/api/compare/snapshots/${id}`, { method: 'DELETE' })
  return handleResponse<DeleteSnapshotResponse>(res)
}

export async function fetchAppVersion(): Promise<string | null> {
  try {
    const res = await fetch('/api/health')
    if (!res.ok) return null
    const data = (await res.json()) as { version?: string }
    return typeof data.version === 'string' ? data.version : null
  } catch {
    return null
  }
}
