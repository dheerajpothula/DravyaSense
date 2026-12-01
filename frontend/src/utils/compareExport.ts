import type { PcaResult, TsneResult } from '../api/compare'

export interface AlignedSampleRecord {
  sampleId:   string
  origin:     string
  pc1:        number
  pc2:        number
  pcaScores:  number[]
  tsne1:      number
  tsne2:      number
  tsneCoords: number[]
}

export type AlignmentValidationResult =
  | {
      ok:      true
      records: AlignedSampleRecord[]
      byId:    Map<string, AlignedSampleRecord>
    }
  | {
      ok:    false
      error: string
    }

/**
 * Validate sample-level integrity and join PCA + t-SNE results strictly by
 * unique `sample_id` (never by array index or Plotly point order).
 */
export function validateAndAlignSamples(
  pca: PcaResult,
  tsne: TsneResult,
): AlignmentValidationResult {
  if (pca.sample_ids.length === 0 || tsne.sample_ids.length === 0) {
    return { ok: false, error: 'Comparison results contain zero samples.' }
  }

  if (pca.sample_ids.length !== pca.scores.length) {
    return {
      ok: false,
      error: `PCA sample_ids count (${pca.sample_ids.length}) does not match scores count (${pca.scores.length}).`,
    }
  }
  if (tsne.sample_ids.length !== tsne.embedding.length) {
    return {
      ok: false,
      error: `t-SNE sample_ids count (${tsne.sample_ids.length}) does not match embedding count (${tsne.embedding.length}).`,
    }
  }
  if (pca.category_labels.length > 0 && pca.category_labels.length !== pca.sample_ids.length) {
    return {
      ok: false,
      error: 'PCA category_labels length does not match sample_ids length.',
    }
  }
  if (tsne.category_labels.length > 0 && tsne.category_labels.length !== tsne.sample_ids.length) {
    return {
      ok: false,
      error: 't-SNE category_labels length does not match sample_ids length.',
    }
  }

  const pcaMap = new Map<string, { origin: string; scores: number[] }>()
  for (let i = 0; i < pca.sample_ids.length; i++) {
    const sid = pca.sample_ids[i]
    if (typeof sid !== 'string' || sid.trim() === '') {
      return { ok: false, error: `Missing or empty sample_id in PCA results at position ${i}.` }
    }
    if (pcaMap.has(sid)) {
      return { ok: false, error: `Duplicate sample_id '${sid}' detected in PCA results.` }
    }
    pcaMap.set(sid, {
      origin: pca.category_labels[i] ?? '',
      scores: pca.scores[i],
    })
  }

  const tsneMap = new Map<string, { origin: string; coords: number[] }>()
  for (let i = 0; i < tsne.sample_ids.length; i++) {
    const sid = tsne.sample_ids[i]
    if (typeof sid !== 'string' || sid.trim() === '') {
      return { ok: false, error: `Missing or empty sample_id in t-SNE results at position ${i}.` }
    }
    if (tsneMap.has(sid)) {
      return { ok: false, error: `Duplicate sample_id '${sid}' detected in t-SNE results.` }
    }
    tsneMap.set(sid, {
      origin: tsne.category_labels[i] ?? '',
      coords: tsne.embedding[i],
    })
  }

  const onlyInPca: string[] = []
  for (const sid of pcaMap.keys()) {
    if (!tsneMap.has(sid)) onlyInPca.push(sid)
  }
  const onlyInTsne: string[] = []
  for (const sid of tsneMap.keys()) {
    if (!pcaMap.has(sid)) onlyInTsne.push(sid)
  }
  if (onlyInPca.length > 0 || onlyInTsne.length > 0) {
    const parts: string[] = []
    if (onlyInPca.length > 0) parts.push(`only in PCA: ${onlyInPca.slice(0, 5).join(', ')}`)
    if (onlyInTsne.length > 0) parts.push(`only in t-SNE: ${onlyInTsne.slice(0, 5).join(', ')}`)
    return {
      ok: false,
      error: `Sample ID mismatch between PCA and t-SNE (${parts.join('; ')}).`,
    }
  }

  const records: AlignedSampleRecord[] = []
  const byId = new Map<string, AlignedSampleRecord>()

  for (const sid of pcaMap.keys()) {
    const p = pcaMap.get(sid)!
    const t = tsneMap.get(sid)!
    if (p.origin !== t.origin) {
      return {
        ok: false,
        error: `Origin/category mismatch for sample '${sid}': PCA='${p.origin}' vs t-SNE='${t.origin}'.`,
      }
    }
    if (p.scores.length < 2 || !Number.isFinite(p.scores[0]) || !Number.isFinite(p.scores[1])) {
      return {
        ok: false,
        error: `PCA coordinates missing or non-finite for sample '${sid}'.`,
      }
    }
    if (t.coords.length < 2 || !Number.isFinite(t.coords[0]) || !Number.isFinite(t.coords[1])) {
      return {
        ok: false,
        error: `t-SNE coordinates missing or non-finite for sample '${sid}'.`,
      }
    }

    const rec: AlignedSampleRecord = {
      sampleId:   sid,
      origin:     p.origin,
      pc1:        p.scores[0],
      pc2:        p.scores[1],
      pcaScores:  p.scores,
      tsne1:      t.coords[0],
      tsne2:      t.coords[1],
      tsneCoords: t.coords,
    }
    records.push(rec)
    byId.set(sid, rec)
  }

  return { ok: true, records, byId }
}

function escapeCsvCell(value: string): string {
  if (/[",\r\n]/.test(value)) {
    return `"${value.replace(/"/g, '""')}"`
  }
  return value
}

/**
 * Build the combined 2D CSV (`sample_id,origin,PC1,PC2,tSNE1,tSNE2`) joined
 * strictly by `sample_id` with full numerical precision.
 */
export function buildCombinedCsv(pca: PcaResult, tsne: TsneResult): string {
  if (pca.n_components < 2) {
    throw new Error('Combined CSV export requires at least 2 PCA components (PC1, PC2).')
  }
  if (tsne.n_components !== 2) {
    throw new Error(
      `Combined CSV export supports 2D t-SNE embeddings only (tSNE1, tSNE2); received ${tsne.n_components}D.`
    )
  }

  const aligned = validateAndAlignSamples(pca, tsne)
  if (!aligned.ok) {
    throw new Error(aligned.error)
  }

  const header = 'sample_id,origin,PC1,PC2,tSNE1,tSNE2'
  const lines = aligned.records.map((rec) => {
    if (rec.tsneCoords.length !== 2) {
      throw new Error(`Sample '${rec.sampleId}' has ${rec.tsneCoords.length} t-SNE coordinates; expected 2.`)
    }
    return [
      escapeCsvCell(rec.sampleId),
      escapeCsvCell(rec.origin),
      String(rec.pc1),
      String(rec.pc2),
      String(rec.tsne1),
      String(rec.tsne2),
    ].join(',')
  })

  return [header, ...lines].join('\n')
}

export interface ComparisonMetadataExport {
  snapshot_id:         string | null
  comparison_name:     string | null
  dataset_id:          string | null
  dataset_name:        string
  input_type:          'raw_dataset' | 'processed_dataset'
  input_id:            string
  pca_experiment_id:   string | null
  tsne_experiment_id:  string | null
  selected_features:   string[]
  preprocessing: {
    summary:       string | null
    configuration: Record<string, unknown> | null
  }
  pca_configuration: {
    n_components:              number
    explained_variance_ratio:  number[]
    cumulative_variance_ratio: number[]
  }
  tsne_configuration: {
    n_components:       number
    perplexity:         number
    learning_rate:      number
    max_iter:           number
    random_state:       number
    metric:             string
    init:               string
    early_exaggeration: number
  }
  aligned_samples:  number
  export_timestamp: string
  software: {
    application_version: string | null
    sklearn_version:     string
  }
}

export function buildComparisonMetadataJson(params: {
  pca:                 PcaResult
  tsne:                TsneResult
  alignedSampleCount:  number
  datasetId:           string | null
  preprocessingConfig: Record<string, unknown> | null
  snapshotId:          string | null
  comparisonName:      string | null
  appVersion:          string | null
}): ComparisonMetadataExport {
  const {
    pca, tsne, alignedSampleCount, datasetId,
    preprocessingConfig, snapshotId, comparisonName, appVersion,
  } = params

  return {
    snapshot_id:        snapshotId,
    comparison_name:    comparisonName,
    dataset_id:         datasetId,
    dataset_name:       pca.source_filename,
    input_type:         pca.input_type,
    input_id:           pca.input_id,
    pca_experiment_id:  pca.experiment_id,
    tsne_experiment_id: tsne.experiment_id,
    selected_features:  [...pca.feature_columns],
    preprocessing: {
      summary:       pca.preprocessing_summary,
      configuration: preprocessingConfig,
    },
    pca_configuration: {
      n_components:              pca.n_components,
      explained_variance_ratio:  [...pca.explained_variance_ratio],
      cumulative_variance_ratio: [...pca.cumulative_variance_ratio],
    },
    tsne_configuration: {
      n_components:       tsne.n_components,
      perplexity:         tsne.perplexity,
      learning_rate:      tsne.learning_rate,
      max_iter:           tsne.max_iter,
      random_state:       tsne.random_state,
      metric:             tsne.metric,
      init:               tsne.init,
      early_exaggeration: tsne.early_exaggeration,
    },
    aligned_samples:  alignedSampleCount,
    export_timestamp: new Date().toISOString(),
    software: {
      application_version: appVersion,
      sklearn_version:     pca.sklearn_version,
    },
  }
}
