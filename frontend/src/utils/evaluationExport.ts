/**
 * Alignment & research-grade CSV / JSON export helpers for Module 07
 * (Category Separation Analysis).
 *
 * Guarantees:
 * - Coordinates from attached PCA / t-SNE embeddings are matched strictly by
 *   unique `sample_id` (never blind array indexing).
 * - Missing embeddings or missing category labels are never fabricated; they
 *   are represented as empty strings / nulls cleanly.
 */

import type { EvaluationResult } from '../api/evaluation'

export interface EvaluationSampleRow {
  sampleId:     string
  category:     string | null
  clusterId:    number
  clusterLabel: string
  pc1:          number | null
  pc2:          number | null
  tsne1:        number | null
  tsne2:        number | null
}

function buildCoordLookup(
  sampleIds: string[],
  coords: number[][],
): Map<string, [number, number]> | null {
  if (sampleIds.length === 0 || sampleIds.length !== coords.length) return null
  const map = new Map<string, [number, number]>()
  for (let i = 0; i < sampleIds.length; i++) {
    const sid = sampleIds[i]
    const row = coords[i]
    if (!sid || !row || row.length < 2 || map.has(sid)) return null
    map.set(sid, [Number(row[0]), Number(row[1])])
  }
  return map
}

export function alignEvaluationSamples(result: EvaluationResult): {
  rows:          EvaluationSampleRow[]
  byId:          Map<string, EvaluationSampleRow>
  pcaAligned:    boolean
  tsneAligned:   boolean
  alignmentNote: string | null
} {
  const pcaMap = result.embeddings.pca.available
    ? buildCoordLookup(result.embeddings.pca.sample_ids, result.embeddings.pca.coordinates_2d)
    : null
  const tsneMap = result.embeddings.tsne.available
    ? buildCoordLookup(result.embeddings.tsne.sample_ids, result.embeddings.tsne.coordinates_2d)
    : null

  const pcaAligned =
    !result.embeddings.pca.available ||
    (pcaMap !== null && result.sample_ids.every((sid) => pcaMap.has(sid)))
  const tsneAligned =
    !result.embeddings.tsne.available ||
    (tsneMap !== null && result.sample_ids.every((sid) => tsneMap.has(sid)))

  const notes: string[] = []
  if (result.embeddings.pca.available && !pcaAligned) {
    notes.push('Attached PCA embedding sample IDs did not align 1:1 with evaluation samples.')
  }
  if (result.embeddings.tsne.available && !tsneAligned) {
    notes.push('Attached t-SNE embedding sample IDs did not align 1:1 with evaluation samples.')
  }

  const rows: EvaluationSampleRow[] = []
  const byId = new Map<string, EvaluationSampleRow>()

  for (let i = 0; i < result.sample_ids.length; i++) {
    const sid = result.sample_ids[i]
    const cid = result.cluster_labels[i]
    const cat = result.category_labels.length > i ? result.category_labels[i] : null
    const pcaPair = pcaAligned && pcaMap ? pcaMap.get(sid) ?? null : null
    const tsnePair = tsneAligned && tsneMap ? tsneMap.get(sid) ?? null : null

    const row: EvaluationSampleRow = {
      sampleId:     sid,
      category:     cat && cat.trim() ? cat : null,
      clusterId:    cid,
      clusterLabel: cid === -1 ? 'Noise (-1)' : `Cluster ${cid}`,
      pc1:          pcaPair ? pcaPair[0] : null,
      pc2:          pcaPair ? pcaPair[1] : null,
      tsne1:        tsnePair ? tsnePair[0] : null,
      tsne2:        tsnePair ? tsnePair[1] : null,
    }
    rows.push(row)
    byId.set(sid, row)
  }

  return {
    rows,
    byId,
    pcaAligned:    result.embeddings.pca.available && pcaAligned,
    tsneAligned:   result.embeddings.tsne.available && tsneAligned,
    alignmentNote: notes.length > 0 ? notes.join(' ') : null,
  }
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return ''
  const str = String(value)
  if (str.includes(',') || str.includes('"') || str.includes('\n')) {
    return `"${str.replace(/"/g, '""')}"`
  }
  return str
}

export function buildEvaluationCsv(result: EvaluationResult): string {
  const { rows, pcaAligned, tsneAligned } = alignEvaluationSamples(result)
  const hasCategory = result.category_column !== null && result.category_labels.length > 0

  const headers: string[] = ['sample_id']
  if (hasCategory) headers.push(result.category_column as string)
  headers.push('cluster_id', 'cluster_label')
  if (pcaAligned)  headers.push('PC1', 'PC2')
  if (tsneAligned) headers.push('tSNE_1', 'tSNE_2')

  const lines: string[] = [headers.map(escapeCsvCell).join(',')]
  for (const r of rows) {
    const cells: (string | number | null)[] = [r.sampleId]
    if (hasCategory) cells.push(r.category ?? '')
    cells.push(r.clusterId, r.clusterLabel)
    if (pcaAligned)  cells.push(r.pc1 ?? '', r.pc2 ?? '')
    if (tsneAligned) cells.push(r.tsne1 ?? '', r.tsne2 ?? '')
    lines.push(cells.map(escapeCsvCell).join(','))
  }
  return lines.join('\n')
}

export function buildEvaluationJson(result: EvaluationResult): string {
  const { rows, pcaAligned, tsneAligned } = alignEvaluationSamples(result)
  const payload = {
    module:       'Module 07 — Category Separation Analysis',
    exported_at:  new Date().toISOString(),
    experiment: {
      experiment_id:   result.experiment_id,
      experiment_name: result.experiment_name,
      created_at:      result.created_at,
      sklearn_version: result.sklearn_version,
    },
    dataset_provenance: {
      input_type:            result.input_type,
      input_id:              result.input_id,
      source_dataset_id:     result.source_dataset_id,
      source_filename:       result.source_filename,
      preprocessing_summary: result.preprocessing_summary,
      preprocessing_config:  result.preprocessing_config,
      n_samples:             result.n_samples,
      n_features:            result.n_features,
      feature_columns:       result.feature_columns,
      category_column:       result.category_column,
    },
    clustering: {
      algorithm:        result.algorithm,
      algorithm_params: result.algorithm_params,
      n_clusters_found: result.n_clusters_found,
      n_noise_samples:  result.n_noise_samples,
      noise_percentage: result.noise_percentage,
      cluster_counts:   result.cluster_counts,
    },
    internal_metrics:     result.internal_metrics,
    category_evaluation:  result.category_evaluation,
    contingency_analysis: result.contingency_analysis,
    embeddings_provenance: {
      pca: {
        available:                pcaAligned,
        experiment_id:            result.embeddings.pca.experiment_id,
        experiment_name:          result.embeddings.pca.experiment_name,
        n_components:             result.embeddings.pca.n_components,
        explained_variance_ratio: result.embeddings.pca.explained_variance_ratio,
        reason:                   result.embeddings.pca.reason,
      },
      tsne: {
        available:     tsneAligned,
        experiment_id: result.embeddings.tsne.experiment_id,
        experiment_name: result.embeddings.tsne.experiment_name,
        perplexity:    result.embeddings.tsne.perplexity,
        learning_rate: result.embeddings.tsne.learning_rate,
        max_iter:      result.embeddings.tsne.max_iter,
        random_state:  result.embeddings.tsne.random_state,
        reason:        result.embeddings.tsne.reason,
      },
    },
    warnings: result.warnings,
    samples:  rows,
  }
  return JSON.stringify(payload, null, 2)
}
