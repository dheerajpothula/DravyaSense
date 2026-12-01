/**
 * Category Separation & Unsupervised Clustering API client (Module 07).
 * All requests go to /api/evaluation, proxied to FastAPI by Vite.
 */

import { ApiError, handleResponse } from './datasets'

export { ApiError }

// ── Parameter & Union Types ──────────────────────────────────────

export type InputType            = 'raw_dataset' | 'processed_dataset'
export type ClusteringAlgorithm  = 'kmeans' | 'agglomerative' | 'dbscan'
export type AgglomerativeLinkage = 'ward' | 'complete' | 'average' | 'single'
export type DistanceMetric       = 'euclidean' | 'manhattan' | 'cosine'

export interface EvaluationRunRequest {
  input_type:                     InputType
  input_id:                       string
  feature_columns?:               string[] | null
  experiment_name?:               string | null
  algorithm:                      ClusteringAlgorithm
  n_clusters?:                    number
  random_state?:                  number
  n_init?:                        number
  linkage?:                       AgglomerativeLinkage
  metric?:                        DistanceMetric
  eps?:                           number
  min_samples?:                   number
  pca_experiment_id?:             string | null
  tsne_experiment_id?:            string | null
  include_compatible_embeddings?: boolean
}

// ── Response Contracts (exact match with backend schemas/evaluation.py) ──

export interface InternalClusteringMetrics {
  valid:                   boolean
  distance_metric:         string
  evaluated_sample_count:  number
  excluded_noise_count:    number
  silhouette_score:        number | null
  davies_bouldin_index:    number | null
  calinski_harabasz_index: number | null
  note:                    string | null
}

export interface CategorySeparationMetrics {
  available:               boolean
  evaluation_type:         'label_assisted_post_hoc'
  category_column:         string | null
  n_categories:            number
  category_counts:         Record<string, number>
  valid:                   boolean
  silhouette_score:        number | null
  davies_bouldin_index:    number | null
  calinski_harabasz_index: number | null
  note:                    string | null
}

export interface ContingencyAgreementResult {
  available:              boolean
  evaluation_type:        'post_hoc_descriptive_agreement'
  cluster_names:          string[]
  category_names:         string[]
  matrix:                 number[][]
  adjusted_rand_index:    number | null
  normalized_mutual_info: number | null
  v_measure:              number | null
  homogeneity:            number | null
  completeness:           number | null
  note:                   string | null
}

export interface PcaEmbeddingAttachment {
  available:                boolean
  experiment_id:            string | null
  experiment_name:          string | null
  n_components:             number | null
  explained_variance_ratio: number[]
  sample_ids:               string[]
  coordinates_2d:           number[][]
  reason:                   string | null
}

export interface TsneEmbeddingAttachment {
  available:       boolean
  experiment_id:   string | null
  experiment_name: string | null
  perplexity:      number | null
  learning_rate:   number | null
  max_iter:        number | null
  random_state:    number | null
  sample_ids:      string[]
  coordinates_2d:  number[][]
  reason:          string | null
}

export interface EvaluationEmbeddings {
  pca:  PcaEmbeddingAttachment
  tsne: TsneEmbeddingAttachment
}

export interface EvaluationResult {
  experiment_id:         string | null
  experiment_name:       string | null
  input_type:            InputType
  input_id:              string
  source_dataset_id:     string | null
  source_filename:       string
  preprocessing_summary: string | null
  preprocessing_config:  Record<string, unknown> | null
  n_samples:             number
  n_features:            number
  feature_columns:       string[]
  sample_ids:            string[]
  category_labels:       string[]
  category_column:       string | null
  algorithm:             ClusteringAlgorithm
  algorithm_params:      Record<string, unknown>
  cluster_labels:        number[]
  n_clusters_found:      number
  n_noise_samples:       number
  noise_percentage:      number
  cluster_counts:        Record<string, number>
  internal_metrics:      InternalClusteringMetrics
  category_evaluation:   CategorySeparationMetrics
  contingency_analysis:  ContingencyAgreementResult
  embeddings:            EvaluationEmbeddings
  warnings:              string[]
  sklearn_version:       string
  created_at:            string | null
}

export interface EvaluationExperimentSummary {
  id:               string
  experiment_name:  string | null
  input_type:       string
  input_id:         string
  source_filename:  string
  n_samples:        number
  n_features:       number
  algorithm:        string
  n_clusters_found: number
  n_noise_samples:  number
  sklearn_version:  string
  created_at:       string
}

export interface DeleteEvaluationResponse {
  deleted_id: string
  message:    string
}

// ── Endpoints ────────────────────────────────────────────────────

export async function runEvaluation(req: EvaluationRunRequest): Promise<EvaluationResult> {
  const res = await fetch('/api/evaluation/run', {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(req),
  })
  return handleResponse<EvaluationResult>(res)
}

export async function saveEvaluation(req: EvaluationRunRequest): Promise<EvaluationResult> {
  const res = await fetch('/api/evaluation/save', {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(req),
  })
  return handleResponse<EvaluationResult>(res)
}

export async function listEvaluationExperiments(
  sourceId?: string,
  inputType?: string,
  algorithm?: string,
): Promise<EvaluationExperimentSummary[]> {
  const params = new URLSearchParams()
  if (sourceId)  params.set('source_id', sourceId)
  if (inputType) params.set('input_type', inputType)
  if (algorithm) params.set('algorithm', algorithm)
  const qs = params.toString()
  const res = await fetch(`/api/evaluation/experiments${qs ? `?${qs}` : ''}`)
  return handleResponse<EvaluationExperimentSummary[]>(res)
}

export async function getEvaluationExperiment(id: string): Promise<EvaluationResult> {
  const res = await fetch(`/api/evaluation/experiments/${id}`)
  return handleResponse<EvaluationResult>(res)
}

export async function deleteEvaluationExperiment(id: string): Promise<DeleteEvaluationResponse> {
  const res = await fetch(`/api/evaluation/experiments/${id}`, { method: 'DELETE' })
  return handleResponse<DeleteEvaluationResponse>(res)
}
