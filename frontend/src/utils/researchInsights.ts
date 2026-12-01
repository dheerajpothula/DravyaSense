/**
 * Pure deterministic research-synthesis, compatibility, alignment, and export
 * utilities for Module 09 — Research Insights.
 *
 * Scientific & design guarantees:
 * - Zero API requests, DOM mutations, or algorithm recomputation (PCA/t-SNE/clustering).
 * - Never includes sample_id or category labels as sensor features.
 * - Strictly separates unsupervised sensor-space validity from label-assisted
 *   post-hoc agreement metrics (never termed classification accuracy).
 * - Explicitly distinguishes linear correlation from causation and restricts t-SNE
 *   interpretation to local neighborhood structure (never global distances).
 * - Missing, null, undefined, NaN, and Infinity values remain unavailable/null
 *   and are NEVER converted into zero.
 */

import type {
  CorrelationDiagnostics,
  DatasetDetail,
  DatasetProfileResponse,
  HighCorrelationPair,
  InputType,
  ProcessedDatasetDetail,
  SensorChannelDiagnostics,
} from '../api/insights'
import type { PcaResult } from '../api/pca'
import type { TsneResult } from '../api/tsne'
import type { EvaluationResult } from '../api/evaluation'

export const UNAVAILABLE_LABEL = 'Unavailable'

export const TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER =
  't-SNE is a nonlinear exploratory visualization optimized to preserve local ' +
  'neighborhood structure. Point cluster sizes and global inter-cluster distances ' +
  'in t-SNE coordinates depend on perplexity and optimization settings and MUST ' +
  'NOT be interpreted quantitatively.'

export const CORRELATION_NON_CAUSAL_NOTE =
  'Pairwise Pearson correlation reflects linear statistical co-variation between ' +
  'numeric sensor channels only; correlation does not establish causal, chemical, ' +
  'or biological mechanisms.'

export const EVALUATION_NON_SUPERVISED_NOTE =
  'Internal validity metrics assess unsupervised cluster compactness/separation ' +
  'in the original sensor feature space. Label-assisted category indices and ' +
  'contingency agreement (ARI, NMI, Homogeneity, Completeness, V-measure) are ' +
  'post-hoc descriptive summaries only — not supervised classification accuracy.'

/* ─────────────────────────────────────────────────────────────────
   Formatting & CSV Helpers (null/non-finite safe)
───────────────────────────────────────────────────────────────── */

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

export function formatMetric(
  value: unknown,
  decimals = 4,
  fallback = UNAVAILABLE_LABEL,
): string {
  if (!isFiniteNumber(value)) return fallback
  return value.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

export function formatPercent(
  value: unknown,
  decimals = 2,
  isFraction = true,
  fallback = UNAVAILABLE_LABEL,
): string {
  if (!isFiniteNumber(value)) return fallback
  const pct = isFraction ? value * 100 : value
  return `${pct.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}%`
}

export function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return ''
  const str = String(value)
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`
  }
  return str
}

function formatCsvMetric(value: unknown, decimals = 6): string {
  if (!isFiniteNumber(value)) return UNAVAILABLE_LABEL
  return Number(value.toFixed(decimals)).toString()
}

/* ─────────────────────────────────────────────────────────────────
   A. Dataset Profile & Sensor Variability Interpretation
───────────────────────────────────────────────────────────────── */

export interface RankedSensorVariability {
  rank:             number
  column:           string
  unit:             string | null
  validCount:       number
  missingCount:     number
  invalidCount:     number
  mean:             number | null
  std:              number | null
  iqr:              number | null
  range:            number | null
  cv:               number | null
  skewness:         number | null
  kurtosis:         number | null
  isZeroVariance:   boolean
  isNearConstant:   boolean
  variabilityBasis: 'cv' | 'std' | 'constant' | 'unavailable'
  summaryText:      string
}

export interface FormattedCorrelationPair {
  sensorA:          string
  sensorB:          string
  correlation:      number
  absCorrelation:   number
  observationCount: number
  direction:        'positive' | 'negative'
  strengthLabel:    string
  summaryText:      string
}

export interface PreprocessingComparisonSummary {
  applied:               boolean
  scalerType:            string | null
  preprocessingSummary:  string | null
  selectedFeatureCount:  number
  transformations:       string[]
  rawSampleCount:        number | null
  processedSampleCount:  number | null
  sampleRetentionPct:    number | null
  rawFeatureCount:       number | null
  processedFeatureCount: number | null
}

export interface DatasetProfileInsights {
  datasetName:            string
  inputType:              InputType
  inputId:                string
  sourceDatasetId:        string
  sampleCount:            number
  sensorFeatureCount:     number
  categoryColumn:         string | null
  sampleIdColumn:         string | null
  categoryCounts:         Record<string, number>
  metadataExcludedNote:   string
  rankedVariability:      RankedSensorVariability[]
  highCorrelationPairs:   FormattedCorrelationPair[]
  correlationNote:        string
  zeroVarianceChannels:   string[]
  nearConstantChannels:   string[]
  totalMissing:           number
  totalInvalid:           number
  duplicateRows:          number
  duplicateIdCount:       number
  preprocessing:          PreprocessingComparisonSummary | null
  warnings:               string[]
}

export function rankChannelsByVariability(
  sensors: SensorChannelDiagnostics[],
): RankedSensorVariability[] {
  const scored = sensors.map((s) => {
    const cvOk = isFiniteNumber(s.cv)
    const stdOk = isFiniteNumber(s.std)
    let basis: RankedSensorVariability['variabilityBasis'] = 'unavailable'
    let sortScore = -1

    if (s.valid_count === 0) {
      basis = 'unavailable'
      sortScore = -2
    } else if (s.is_zero_variance) {
      basis = 'constant'
      sortScore = -1
    } else if (cvOk) {
      basis = 'cv'
      sortScore = s.cv as number
    } else if (stdOk) {
      basis = 'std'
      sortScore = s.std as number
    }

    return { sensor: s, basis, sortScore }
  })

  scored.sort((a, b) => {
    const tierOrder = { cv: 3, std: 2, constant: 1, unavailable: 0 }
    if (tierOrder[b.basis] !== tierOrder[a.basis]) {
      return tierOrder[b.basis] - tierOrder[a.basis]
    }
    if (b.sortScore !== a.sortScore) return b.sortScore - a.sortScore
    return a.sensor.column.localeCompare(b.sensor.column)
  })

  return scored.map(({ sensor: s, basis }, idx) => {
    const unitSuffix = s.unit ? ` ${s.unit}` : ''
    let summaryText: string
    if (basis === 'unavailable') {
      summaryText = `${s.column}: no valid finite measurements (${s.missing_count} missing, ${s.invalid_count} invalid).`
    } else if (basis === 'constant') {
      summaryText = `${s.column}: zero variance (constant at ${formatMetric(s.mean, 4)}${unitSuffix}).`
    } else if (basis === 'cv') {
      summaryText =
        `${s.column}: CV=${formatMetric(s.cv, 4)} ` +
        `(mean=${formatMetric(s.mean, 4)}${unitSuffix}, SD=${formatMetric(s.std, 4)}${unitSuffix}, IQR=${formatMetric(s.iqr, 4)})` +
        `${s.is_near_constant ? ' [near-constant]' : ''}.`
    } else {
      summaryText =
        `${s.column}: SD=${formatMetric(s.std, 4)}${unitSuffix} ` +
        `(mean=${formatMetric(s.mean, 4)}${unitSuffix}; CV unavailable because mean is zero/near-zero)` +
        `${s.is_near_constant ? ' [near-constant]' : ''}.`
    }

    return {
      rank:             idx + 1,
      column:           s.column,
      unit:             s.unit,
      validCount:       s.valid_count,
      missingCount:     s.missing_count,
      invalidCount:     s.invalid_count,
      mean:             isFiniteNumber(s.mean) ? s.mean : null,
      std:              isFiniteNumber(s.std) ? s.std : null,
      iqr:              isFiniteNumber(s.iqr) ? s.iqr : null,
      range:            isFiniteNumber(s.range) ? s.range : null,
      cv:               isFiniteNumber(s.cv) ? s.cv : null,
      skewness:         isFiniteNumber(s.skewness) ? s.skewness : null,
      kurtosis:         isFiniteNumber(s.kurtosis) ? s.kurtosis : null,
      isZeroVariance:   s.is_zero_variance,
      isNearConstant:   s.is_near_constant,
      variabilityBasis: basis,
      summaryText,
    }
  })
}

export function formatHighCorrelationPairs(
  correlations: CorrelationDiagnostics,
): FormattedCorrelationPair[] {
  return correlations.high_correlation_pairs.map((p: HighCorrelationPair) => {
    const absR = p.abs_correlation
    const direction: 'positive' | 'negative' = p.correlation >= 0 ? 'positive' : 'negative'
    const strengthLabel =
      absR >= 0.95 ? 'very strong linear association' : 'strong linear association'

    return {
      sensorA:          p.sensor_a,
      sensorB:          p.sensor_b,
      correlation:      p.correlation,
      absCorrelation:   absR,
      observationCount: p.observation_count,
      direction,
      strengthLabel,
      summaryText:
        `${p.sensor_a} ↔ ${p.sensor_b}: r = ${formatMetric(p.correlation, 4)} ` +
        `(|r| = ${formatMetric(absR, 4)}, ${direction}, ${strengthLabel}, n = ${p.observation_count} paired observations).`,
    }
  })
}

export function interpretDatasetProfile(
  profile: DatasetProfileResponse,
  options?: {
    rawDataset?:      DatasetDetail | null
    processedDetail?: ProcessedDatasetDetail | null
  },
): DatasetProfileInsights {
  const { metadata, sensors, correlations, quality, warnings } = profile
  const rankedVariability = rankChannelsByVariability(sensors)
  const highCorrelationPairs = formatHighCorrelationPairs(correlations)

  const excludedCols = [metadata.sample_id_column, metadata.category_column].filter(
    (c): c is string => Boolean(c),
  )
  const metadataExcludedNote =
    excludedCols.length > 0
      ? `Metadata columns (${excludedCols.join(', ')}) were strictly excluded from all sensor statistics and correlations.`
      : 'Only assigned sensor-role columns entered statistics and correlations.'

  let preprocessing: PreprocessingComparisonSummary | null = null
  if (metadata.input_type === 'processed_dataset' || options?.processedDetail) {
    const rawRows = options?.rawDataset?.row_count ?? null
    const rawSensors = options?.rawDataset?.sensor_column_count ?? null
    const procRows = options?.processedDetail?.row_count ?? metadata.sample_count
    const procSensors =
      options?.processedDetail?.sensor_column_count ?? metadata.sensor_feature_count
    let transformations: string[] = []
    if (options?.processedDetail?.transformations_applied) {
      try {
        const parsed = JSON.parse(options.processedDetail.transformations_applied)
        if (Array.isArray(parsed)) {
          transformations = parsed.map((t) => String(t))
        }
      } catch {
        transformations = []
      }
    }
    const sampleRetentionPct =
      rawRows && rawRows > 0 && procRows !== null
        ? (procRows / rawRows) * 100
        : null

    preprocessing = {
      applied:               true,
      scalerType:            options?.processedDetail?.scaler_type ?? metadata.scaler_type,
      preprocessingSummary:  metadata.preprocessing_summary,
      selectedFeatureCount:  procSensors,
      transformations,
      rawSampleCount:        rawRows,
      processedSampleCount:  procRows,
      sampleRetentionPct,
      rawFeatureCount:       rawSensors,
      processedFeatureCount: procSensors,
    }
  }

  return {
    datasetName:          metadata.dataset_name,
    inputType:            metadata.input_type,
    inputId:              metadata.input_id,
    sourceDatasetId:      metadata.source_dataset_id,
    sampleCount:          metadata.sample_count,
    sensorFeatureCount:   metadata.sensor_feature_count,
    categoryColumn:       metadata.category_column,
    sampleIdColumn:       metadata.sample_id_column,
    categoryCounts:       { ...metadata.category_counts },
    metadataExcludedNote,
    rankedVariability,
    highCorrelationPairs,
    correlationNote:      correlations.association_note || CORRELATION_NON_CAUSAL_NOTE,
    zeroVarianceChannels: [...quality.zero_variance_channels],
    nearConstantChannels: [...quality.near_constant_channels],
    totalMissing:         quality.total_missing,
    totalInvalid:         quality.total_invalid,
    duplicateRows:        quality.duplicate_rows,
    duplicateIdCount:     quality.duplicate_id_count,
    preprocessing,
    warnings:             [...warnings],
  }
}

/* ─────────────────────────────────────────────────────────────────
   B. PCA Research Insights (stored values only)
───────────────────────────────────────────────────────────────── */

export interface RankedPcaLoading {
  rank:       number
  feature:    string
  loading:    number
  absLoading: number
  direction:  'positive' | 'negative'
}

export interface PcaComponentSummary {
  componentIndex:     number
  componentLabel:     string
  explainedVariance:  number | null
  cumulativeVariance: number | null
  explainedPctText:   string
  cumulativePctText:  string
  rankedLoadings:     RankedPcaLoading[]
}

export interface PcaInsightsSummary {
  experimentId:       string | null
  experimentName:     string | null
  sourceFilename:     string
  inputType:          InputType
  inputId:            string
  nSamples:           number
  nFeatures:          number
  nComponents:        number
  categoryColumn:     string | null
  totalVariancePct:   string
  componentsToReach80: number | null
  componentsToReach90: number | null
  componentsToReach95: number | null
  components:         PcaComponentSummary[]
  factualSummary:     string
  warnings:           string[]
}

export function rankPcaLoadingsPerComponent(
  pca: PcaResult,
  topK?: number,
): PcaComponentSummary[] {
  const nComp = Math.min(pca.n_components, pca.loadings.length)
  const components: PcaComponentSummary[] = []

  for (let i = 0; i < nComp; i++) {
    const weights = pca.loadings[i] ?? []
    const items: Omit<RankedPcaLoading, 'rank'>[] = []

    const len = Math.min(pca.feature_columns.length, weights.length)
    for (let j = 0; j < len; j++) {
      const feature = pca.feature_columns[j]
      const val = weights[j]
      if (!isFiniteNumber(val)) continue
      items.push({
        feature,
        loading:    val,
        absLoading: Math.abs(val),
        direction:  val >= 0 ? 'positive' : 'negative',
      })
    }

    items.sort((a, b) => {
      if (b.absLoading !== a.absLoading) return b.absLoading - a.absLoading
      return a.feature.localeCompare(b.feature)
    })

    const sliced = typeof topK === 'number' && topK > 0 ? items.slice(0, topK) : items
    const rankedLoadings: RankedPcaLoading[] = sliced.map((entry, idx) => ({
      rank: idx + 1,
      ...entry,
    }))

    const evr = pca.explained_variance_ratio[i]
    const cvr = pca.cumulative_variance_ratio[i]

    components.push({
      componentIndex:     i + 1,
      componentLabel:     `PC${i + 1}`,
      explainedVariance:  isFiniteNumber(evr) ? evr : null,
      cumulativeVariance: isFiniteNumber(cvr) ? cvr : null,
      explainedPctText:   formatPercent(evr, 2, true),
      cumulativePctText:  formatPercent(cvr, 2, true),
      rankedLoadings,
    })
  }

  return components
}

export function summarizePcaVariance(pca: PcaResult): {
  totalVarianceRatio:  number | null
  totalVariancePct:    string
  componentsToReach80: number | null
  componentsToReach90: number | null
  componentsToReach95: number | null
} {
  const cvr = pca.cumulative_variance_ratio.filter(isFiniteNumber)
  if (cvr.length === 0) {
    return {
      totalVarianceRatio:  null,
      totalVariancePct:    UNAVAILABLE_LABEL,
      componentsToReach80: null,
      componentsToReach90: null,
      componentsToReach95: null,
    }
  }

  const findThreshold = (thr: number): number | null => {
    const idx = cvr.findIndex((v) => v >= thr)
    return idx >= 0 ? idx + 1 : null
  }

  const total = cvr[cvr.length - 1]
  return {
    totalVarianceRatio:  total,
    totalVariancePct:    formatPercent(total, 2, true),
    componentsToReach80: findThreshold(0.8),
    componentsToReach90: findThreshold(0.9),
    componentsToReach95: findThreshold(0.95),
  }
}

export function analyzePcaInsights(pca: PcaResult, topK = 5): PcaInsightsSummary {
  const variance = summarizePcaVariance(pca)
  const components = rankPcaLoadingsPerComponent(pca, topK)
  const pc1Top = components[0]?.rankedLoadings[0]
  const pc2Top = components[1]?.rankedLoadings[0]

  const parts: string[] = [
    `Linear PCA on ${pca.n_samples} samples across ${pca.n_features} sensor features retained ${pca.n_components} component(s), explaining ${variance.totalVariancePct} cumulative variance.`,
  ]
  if (components[0]) {
    parts.push(
      `PC1 captures ${components[0].explainedPctText}` +
        (pc1Top
          ? ` (highest magnitude loading: ${pc1Top.feature}, ${formatMetric(pc1Top.loading, 4)}).`
          : '.'),
    )
  }
  if (components[1]) {
    parts.push(
      `PC2 captures ${components[1].explainedPctText}` +
        (pc2Top
          ? ` (highest magnitude loading: ${pc2Top.feature}, ${formatMetric(pc2Top.loading, 4)}).`
          : '.'),
    )
  }

  return {
    experimentId:        pca.experiment_id,
    experimentName:      pca.experiment_name,
    sourceFilename:      pca.source_filename,
    inputType:           pca.input_type,
    inputId:             pca.input_id,
    nSamples:            pca.n_samples,
    nFeatures:           pca.n_features,
    nComponents:         pca.n_components,
    categoryColumn:      pca.category_column,
    totalVariancePct:    variance.totalVariancePct,
    componentsToReach80: variance.componentsToReach80,
    componentsToReach90: variance.componentsToReach90,
    componentsToReach95: variance.componentsToReach95,
    components,
    factualSummary:      parts.join(' '),
    warnings:            [...pca.warnings],
  }
}

/* ─────────────────────────────────────────────────────────────────
   C. t-SNE Research Insights (strictly local-neighborhood scope)
───────────────────────────────────────────────────────────────── */

export interface TsneAlignedPoint {
  sampleId:    string
  category:    string | null
  coordinates: number[]
}

export interface TsneInsightsSummary {
  experimentId:       string | null
  experimentName:     string | null
  sourceFilename:     string
  inputType:          InputType
  inputId:            string
  nSamples:           number
  nFeatures:          number
  nComponents:        number
  hyperparameters: {
    perplexity:         number
    learningRate:       number
    earlyExaggeration:  number
    maxIter:            number
    randomState:        number
    metric:             string
    init:               string
  }
  categoryCounts:     Record<string, number>
  points:             TsneAlignedPoint[]
  alignedCount:       number
  alignmentValid:     boolean
  alignmentError:     string | null
  disclaimer:         string
  factualSummary:     string
  warnings:           string[]
}

export function prepareTsneVisualizationData(tsne: TsneResult): {
  points:         TsneAlignedPoint[]
  categoryCounts: Record<string, number>
  alignmentValid: boolean
  alignmentError: string | null
} {
  if (tsne.sample_ids.length !== tsne.embedding.length) {
    return {
      points:         [],
      categoryCounts: {},
      alignmentValid: false,
      alignmentError: `t-SNE sample_ids length (${tsne.sample_ids.length}) does not match embedding length (${tsne.embedding.length}).`,
    }
  }

  const seen = new Set<string>()
  const points: TsneAlignedPoint[] = []
  const categoryCounts: Record<string, number> = {}

  for (let i = 0; i < tsne.sample_ids.length; i++) {
    const sid = tsne.sample_ids[i]
    const coords = tsne.embedding[i]
    if (!sid || sid.trim() === '') {
      return {
        points:         [],
        categoryCounts: {},
        alignmentValid: false,
        alignmentError: `Empty sample_id at index ${i} in t-SNE embedding.`,
      }
    }
    if (seen.has(sid)) {
      return {
        points:         [],
        categoryCounts: {},
        alignmentValid: false,
        alignmentError: `Duplicate sample_id '${sid}' in t-SNE embedding.`,
      }
    }
    if (
      !Array.isArray(coords) ||
      coords.length < tsne.n_components ||
      !coords.slice(0, tsne.n_components).every(isFiniteNumber)
    ) {
      return {
        points:         [],
        categoryCounts: {},
        alignmentValid: false,
        alignmentError: `Non-finite or incomplete t-SNE coordinates for sample '${sid}'.`,
      }
    }
    seen.add(sid)

    const rawCat = tsne.category_labels.length > i ? tsne.category_labels[i] : ''
    const cat = rawCat && rawCat.trim() !== '' ? rawCat.trim() : null
    if (cat) {
      categoryCounts[cat] = (categoryCounts[cat] ?? 0) + 1
    }

    points.push({
      sampleId:    sid,
      category:    cat,
      coordinates: coords.slice(0, tsne.n_components),
    })
  }

  return {
    points,
    categoryCounts,
    alignmentValid: true,
    alignmentError: null,
  }
}

export function analyzeTsneInsights(tsne: TsneResult): TsneInsightsSummary {
  const prep = prepareTsneVisualizationData(tsne)

  const factualSummary =
    `t-SNE generated a ${tsne.n_components}D exploratory embedding of ${tsne.n_samples} samples ` +
    `from ${tsne.n_features} sensor features ` +
    `(perplexity=${tsne.perplexity}, learning_rate=${formatMetric(tsne.learning_rate, 2)}, ` +
    `max_iter=${tsne.max_iter}, random_state=${tsne.random_state}, metric=${tsne.metric}, init=${tsne.init}). ` +
    `Only local neighborhood groupings are represented; inter-cluster distances are not quantitative.`

  return {
    experimentId:   tsne.experiment_id,
    experimentName: tsne.experiment_name,
    sourceFilename: tsne.source_filename,
    inputType:      tsne.input_type,
    inputId:        tsne.input_id,
    nSamples:       tsne.n_samples,
    nFeatures:      tsne.n_features,
    nComponents:    tsne.n_components,
    hyperparameters: {
      perplexity:        tsne.perplexity,
      learningRate:      tsne.learning_rate,
      earlyExaggeration: tsne.early_exaggeration,
      maxIter:           tsne.max_iter,
      randomState:       tsne.random_state,
      metric:            tsne.metric,
      init:              tsne.init,
    },
    categoryCounts: prep.categoryCounts,
    points:         prep.points,
    alignedCount:   prep.points.length,
    alignmentValid: prep.alignmentValid,
    alignmentError: prep.alignmentError,
    disclaimer:     TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER,
    factualSummary,
    warnings:       [...tsne.warnings],
  }
}

/* ─────────────────────────────────────────────────────────────────
   D. Category Separation & Clustering Evaluation Insights
───────────────────────────────────────────────────────────────── */

export interface EvaluationInsightsSummary {
  experimentId:       string | null
  experimentName:     string | null
  sourceFilename:     string
  inputType:          InputType
  inputId:            string
  sourceDatasetId:    string | null
  algorithm:          EvaluationResult['algorithm']
  algorithmParams:    Record<string, unknown>
  nSamples:           number
  nFeatures:          number
  unsupervisedInternal: {
    evaluationScope:      'exploratory_sensor_space'
    isSupervisedAccuracy: false
    distanceMetric:       string
    evaluatedSampleCount: number
    excludedNoiseCount:   number
    nClustersFound:       number
    nNoiseSamples:        number
    noisePercentage:      number
    clusterCounts:        Record<string, number>
    valid:                boolean
    silhouetteScore:      number | null
    daviesBouldinIndex:   number | null
    calinskiHarabaszIndex: number | null
    silhouetteText:       string
    daviesBouldinText:    string
    calinskiHarabaszText: string
    note:                 string | null
  }
  labelAssistedPostHoc: {
    evaluationScope:      'label_assisted_post_hoc'
    isSupervisedAccuracy: false
    available:            boolean
    categoryColumn:       string | null
    nCategories:          number
    categoryCounts:       Record<string, number>
    valid:                boolean
    categorySilhouette:   number | null
    categoryDbi:          number | null
    categoryCh:           number | null
    categorySilhouetteText: string
    categoryDbiText:      string
    categoryChText:       string
    contingencyAvailable: boolean
    clusterNames:         string[]
    categoryNames:        string[]
    contingencyMatrix:    number[][]
    ari:                  number | null
    nmi:                  number | null
    vMeasure:             number | null
    homogeneity:          number | null
    completeness:         number | null
    ariText:              string
    nmiText:              string
    vMeasureText:         string
    homogeneityText:      string
    completenessText:     string
    note:                 string | null
  }
  interpretiveBoundaryNote: string
  warnings:                 string[]
}

export function analyzeEvaluationInsights(evalResult: EvaluationResult): EvaluationInsightsSummary {
  const internal = evalResult.internal_metrics
  const cat = evalResult.category_evaluation
  const cont = evalResult.contingency_analysis

  const sil = isFiniteNumber(internal.silhouette_score) ? internal.silhouette_score : null
  const dbi = isFiniteNumber(internal.davies_bouldin_index) ? internal.davies_bouldin_index : null
  const ch = isFiniteNumber(internal.calinski_harabasz_index) ? internal.calinski_harabasz_index : null

  const catSil = isFiniteNumber(cat.silhouette_score) ? cat.silhouette_score : null
  const catDbi = isFiniteNumber(cat.davies_bouldin_index) ? cat.davies_bouldin_index : null
  const catCh = isFiniteNumber(cat.calinski_harabasz_index) ? cat.calinski_harabasz_index : null

  const ari = isFiniteNumber(cont.adjusted_rand_index) ? cont.adjusted_rand_index : null
  const nmi = isFiniteNumber(cont.normalized_mutual_info) ? cont.normalized_mutual_info : null
  const vm = isFiniteNumber(cont.v_measure) ? cont.v_measure : null
  const hom = isFiniteNumber(cont.homogeneity) ? cont.homogeneity : null
  const comp = isFiniteNumber(cont.completeness) ? cont.completeness : null

  return {
    experimentId:    evalResult.experiment_id,
    experimentName:  evalResult.experiment_name,
    sourceFilename:  evalResult.source_filename,
    inputType:       evalResult.input_type,
    inputId:         evalResult.input_id,
    sourceDatasetId: evalResult.source_dataset_id,
    algorithm:       evalResult.algorithm,
    algorithmParams: { ...evalResult.algorithm_params },
    nSamples:        evalResult.n_samples,
    nFeatures:       evalResult.n_features,
    unsupervisedInternal: {
      evaluationScope:       'exploratory_sensor_space',
      isSupervisedAccuracy:  false,
      distanceMetric:        internal.distance_metric,
      evaluatedSampleCount:  internal.evaluated_sample_count,
      excludedNoiseCount:    internal.excluded_noise_count,
      nClustersFound:        evalResult.n_clusters_found,
      nNoiseSamples:         evalResult.n_noise_samples,
      noisePercentage:       evalResult.noise_percentage,
      clusterCounts:         { ...evalResult.cluster_counts },
      valid:                 internal.valid,
      silhouetteScore:       sil,
      daviesBouldinIndex:    dbi,
      calinskiHarabaszIndex: ch,
      silhouetteText:        formatMetric(sil, 4),
      daviesBouldinText:     formatMetric(dbi, 4),
      calinskiHarabaszText:  formatMetric(ch, 2),
      note:                  internal.note,
    },
    labelAssistedPostHoc: {
      evaluationScope:        'label_assisted_post_hoc',
      isSupervisedAccuracy:   false,
      available:              cat.available,
      categoryColumn:         cat.category_column,
      nCategories:            cat.n_categories,
      categoryCounts:         { ...cat.category_counts },
      valid:                  cat.valid,
      categorySilhouette:     catSil,
      categoryDbi:            catDbi,
      categoryCh:             catCh,
      categorySilhouetteText: formatMetric(catSil, 4),
      categoryDbiText:        formatMetric(catDbi, 4),
      categoryChText:         formatMetric(catCh, 2),
      contingencyAvailable:   cont.available,
      clusterNames:           [...cont.cluster_names],
      categoryNames:          [...cont.category_names],
      contingencyMatrix:      cont.matrix.map((row) => [...row]),
      ari,
      nmi,
      vMeasure:               vm,
      homogeneity:            hom,
      completeness:           comp,
      ariText:                formatMetric(ari, 4),
      nmiText:                formatMetric(nmi, 4),
      vMeasureText:           formatMetric(vm, 4),
      homogeneityText:        formatMetric(hom, 4),
      completenessText:       formatMetric(comp, 4),
      note:                   cont.note ?? cat.note,
    },
    interpretiveBoundaryNote: EVALUATION_NON_SUPERVISED_NOTE,
    warnings:                 [...evalResult.warnings],
  }
}

/* ─────────────────────────────────────────────────────────────────
   Sample-ID Strict Alignment Across Experiments
───────────────────────────────────────────────────────────────── */

export interface SampleAlignedJoinRecord {
  sampleId:         string
  category:         string | null
  leftIndex:        number
  rightIndex:       number
  categoryMismatch: boolean
}

export type SampleAlignmentOutcome =
  | {
      ok:                true
      records:           SampleAlignedJoinRecord[]
      categoryMismatches: number
    }
  | {
      ok:     false
      error:  string
    }

export function alignExperimentSamplesById(
  left: { sample_ids: string[]; category_labels?: string[]; label?: string },
  right: { sample_ids: string[]; category_labels?: string[]; label?: string },
): SampleAlignmentOutcome {
  const leftLabel = left.label ?? 'Experiment A'
  const rightLabel = right.label ?? 'Experiment B'

  if (left.sample_ids.length === 0 || right.sample_ids.length === 0) {
    return { ok: false, error: 'Cannot align experiments with zero sample_ids.' }
  }

  const leftMap = new Map<string, { idx: number; cat: string | null }>()
  for (let i = 0; i < left.sample_ids.length; i++) {
    const sid = left.sample_ids[i]
    if (!sid || sid.trim() === '') {
      return { ok: false, error: `${leftLabel} has an empty sample_id at row ${i}.` }
    }
    if (leftMap.has(sid)) {
      return { ok: false, error: `Duplicate sample_id '${sid}' in ${leftLabel}.` }
    }
    const rawCat = left.category_labels?.[i] ?? ''
    leftMap.set(sid, { idx: i, cat: rawCat.trim() ? rawCat.trim() : null })
  }

  const rightMap = new Map<string, { idx: number; cat: string | null }>()
  for (let i = 0; i < right.sample_ids.length; i++) {
    const sid = right.sample_ids[i]
    if (!sid || sid.trim() === '') {
      return { ok: false, error: `${rightLabel} has an empty sample_id at row ${i}.` }
    }
    if (rightMap.has(sid)) {
      return { ok: false, error: `Duplicate sample_id '${sid}' in ${rightLabel}.` }
    }
    const rawCat = right.category_labels?.[i] ?? ''
    rightMap.set(sid, { idx: i, cat: rawCat.trim() ? rawCat.trim() : null })
  }

  const missingInRight: string[] = []
  const missingInLeft: string[] = []
  for (const sid of leftMap.keys()) {
    if (!rightMap.has(sid)) missingInRight.push(sid)
  }
  for (const sid of rightMap.keys()) {
    if (!leftMap.has(sid)) missingInLeft.push(sid)
  }

  if (missingInRight.length > 0 || missingInLeft.length > 0) {
    const parts: string[] = []
    if (missingInRight.length > 0) {
      parts.push(`missing in ${rightLabel}: ${missingInRight.slice(0, 5).join(', ')}`)
    }
    if (missingInLeft.length > 0) {
      parts.push(`missing in ${leftLabel}: ${missingInLeft.slice(0, 5).join(', ')}`)
    }
    return { ok: false, error: `Sample ID mismatch (${parts.join('; ')}).` }
  }

  const records: SampleAlignedJoinRecord[] = []
  let categoryMismatches = 0
  for (const [sid, lVal] of leftMap.entries()) {
    const rVal = rightMap.get(sid)!
    const mismatch = lVal.cat !== rVal.cat
    if (mismatch) categoryMismatches += 1
    records.push({
      sampleId:         sid,
      category:         lVal.cat ?? rVal.cat,
      leftIndex:        lVal.idx,
      rightIndex:       rVal.idx,
      categoryMismatch: mismatch,
    })
  }

  return { ok: true, records, categoryMismatches }
}

/* ─────────────────────────────────────────────────────────────────
   E. Same-Type Experiment Compatibility & Comparison (2+ runs)
───────────────────────────────────────────────────────────────── */

export interface ComparableExperimentMeta {
  id:               string
  label:            string
  sourceDatasetId?: string | null
  sourceFilename:   string
  inputType:        InputType
  inputId:          string
  nSamples:         number
  nFeatures:        number
  featureColumns:   string[]
  sampleIds?:       string[]
  categoryLabels?:  string[]
}

export interface CompatibilityCheckResult {
  compatible:       boolean
  reasons:          string[]
  baselineId:       string | null
  baselineLabel:    string | null
  alignedSampleIds: boolean
}

export interface ParameterDiffRow {
  parameter: string
  values:    Record<string, string>
  differs:   boolean
}

export interface MetricDeltaRow {
  metric:       string
  category:     'variance' | 'internal_validity' | 'label_assisted_post_hoc' | 'cluster_counts'
  baselineVal:  number | null
  comparedVal:  number | null
  delta:        number | null
  baselineText: string
  comparedText: string
  deltaText:    string
}

export interface ExperimentComparisonReport {
  experimentType:    'pca' | 'tsne' | 'evaluation'
  compatible:        boolean
  compatibility:     CompatibilityCheckResult
  items:             ComparableExperimentMeta[]
  parameterDiffs:    ParameterDiffRow[]
  metricDeltas:      MetricDeltaRow[]
  pairwiseNotes:     string[]
}

function sameFeaturesExact(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

export function checkExperimentsCompatibility(
  items: ComparableExperimentMeta[],
): CompatibilityCheckResult {
  if (items.length < 2) {
    return {
      compatible:       false,
      reasons:          ['At least two saved experiments of the same type are required for comparison.'],
      baselineId:       items[0]?.id ?? null,
      baselineLabel:    items[0]?.label ?? null,
      alignedSampleIds: false,
    }
  }

  const base = items[0]
  const reasons: string[] = []
  let alignedSampleIds = true

  for (let i = 1; i < items.length; i++) {
    const cur = items[i]
    if (
      base.sourceDatasetId &&
      cur.sourceDatasetId &&
      base.sourceDatasetId !== cur.sourceDatasetId
    ) {
      reasons.push(
        `${cur.label} originates from a different source dataset (${cur.sourceDatasetId}) than ${base.label} (${base.sourceDatasetId}).`,
      )
    } else if (!base.sourceDatasetId && !cur.sourceDatasetId && base.sourceFilename !== cur.sourceFilename) {
      reasons.push(
        `${cur.label} originates from '${cur.sourceFilename}' whereas ${base.label} uses '${base.sourceFilename}'.`,
      )
    }

    if (base.inputType !== cur.inputType) {
      reasons.push(
        `${cur.label} uses '${cur.inputType}' whereas ${base.label} uses '${base.inputType}'.`,
      )
    }

    if (base.inputId !== cur.inputId) {
      reasons.push(
        `${cur.label} targets a different input record (${cur.inputId}) than ${base.label} (${base.inputId}).`,
      )
    }

    if (base.nSamples !== cur.nSamples) {
      reasons.push(
        `${cur.label} has ${cur.nSamples} samples whereas ${base.label} has ${base.nSamples} samples.`,
      )
    }

    if (base.nFeatures !== cur.nFeatures) {
      reasons.push(
        `${cur.label} uses ${cur.nFeatures} sensor features whereas ${base.label} uses ${base.nFeatures}.`,
      )
    }

    if (!sameFeaturesExact(base.featureColumns, cur.featureColumns)) {
      const baseSet = new Set(base.featureColumns)
      const curSet = new Set(cur.featureColumns)
      const onlyBase = base.featureColumns.filter((c) => !curSet.has(c))
      const onlyCur = cur.featureColumns.filter((c) => !baseSet.has(c))
      if (onlyBase.length > 0 || onlyCur.length > 0) {
        reasons.push(
          `Feature column mismatch between ${base.label} and ${cur.label}` +
            (onlyBase.length ? ` (only in ${base.label}: ${onlyBase.join(', ')})` : '') +
            (onlyCur.length ? ` (only in ${cur.label}: ${onlyCur.join(', ')})` : '') +
            '.',
        )
      } else {
        reasons.push(
          `Feature column ordering differs between ${base.label} and ${cur.label}.`,
        )
      }
    }

    if (base.sampleIds && cur.sampleIds) {
      const align = alignExperimentSamplesById(
        { sample_ids: base.sampleIds, category_labels: base.categoryLabels, label: base.label },
        { sample_ids: cur.sampleIds, category_labels: cur.categoryLabels, label: cur.label },
      )
      if (!align.ok) {
        alignedSampleIds = false
        reasons.push(align.error)
      } else if (align.categoryMismatches > 0) {
        alignedSampleIds = false
        reasons.push(
          `${align.categoryMismatches} sample(s) have conflicting category labels between ${base.label} and ${cur.label}.`,
        )
      }
    }
  }

  return {
    compatible:    reasons.length === 0,
    reasons,
    baselineId:    base.id,
    baselineLabel: base.label,
    alignedSampleIds,
  }
}

function buildDiffRows(
  items: { key: string; params: Record<string, unknown> }[],
  keys: string[],
): ParameterDiffRow[] {
  return keys.map((param) => {
    const values: Record<string, string> = {}
    const distinct = new Set<string>()
    for (const item of items) {
      const raw = item.params[param]
      const text =
        raw === null || raw === undefined
          ? UNAVAILABLE_LABEL
          : Array.isArray(raw)
            ? raw.join(', ')
            : String(raw)
      values[item.key] = text
      distinct.add(text)
    }
    return {
      parameter: param,
      values,
      differs:   distinct.size > 1,
    }
  })
}

function buildDeltaRow(params: {
  metric:     string
  category:   MetricDeltaRow['category']
  baseline:   number | null
  compared:   number | null
  decimals?:  number
  asPercent?: boolean
}): MetricDeltaRow {
  const { metric, category, baseline, compared, decimals = 4, asPercent = false } = params
  const bOk = isFiniteNumber(baseline)
  const cOk = isFiniteNumber(compared)
  const delta = bOk && cOk ? (compared as number) - (baseline as number) : null

  const fmtVal = (v: number | null) =>
    asPercent ? formatPercent(v, decimals, true) : formatMetric(v, decimals)
  const fmtDelta = (d: number | null) => {
    if (!isFiniteNumber(d)) return UNAVAILABLE_LABEL
    const prefix = d > 0 ? '+' : ''
    return asPercent
      ? `${prefix}${(d * 100).toFixed(decimals)}%`
      : `${prefix}${d.toFixed(decimals)}`
  }

  return {
    metric,
    category,
    baselineVal:  bOk ? baseline : null,
    comparedVal:  cOk ? compared : null,
    delta,
    baselineText: fmtVal(bOk ? baseline : null),
    comparedText: fmtVal(cOk ? compared : null),
    deltaText:    fmtDelta(delta),
  }
}

export interface PcaComparisonInput {
  result:           PcaResult
  sourceDatasetId?: string | null
  label?:           string
}

export function comparePcaExperiments(
  entries: PcaComparisonInput[],
): ExperimentComparisonReport {
  const metas: ComparableExperimentMeta[] = entries.map((e, idx) => ({
    id:              e.result.experiment_id ?? `pca_${idx}`,
    label:           e.label ?? e.result.experiment_name ?? `PCA #${idx + 1}`,
    sourceDatasetId: e.sourceDatasetId ?? null,
    sourceFilename:  e.result.source_filename,
    inputType:       e.result.input_type,
    inputId:         e.result.input_id,
    nSamples:        e.result.n_samples,
    nFeatures:       e.result.n_features,
    featureColumns:  e.result.feature_columns,
    sampleIds:       e.result.sample_ids,
    categoryLabels:  e.result.category_labels,
  }))

  const compatibility = checkExperimentsCompatibility(metas)
  const parameterDiffs = buildDiffRows(
    entries.map((e, idx) => ({
      key: metas[idx].id,
      params: {
        input_type:            e.result.input_type,
        n_components:          e.result.n_components,
        n_features:            e.result.n_features,
        preprocessing_summary: e.result.preprocessing_summary ?? 'None',
        sklearn_version:       e.result.sklearn_version,
      },
    })),
    ['input_type', 'n_components', 'n_features', 'preprocessing_summary', 'sklearn_version'],
  )

  if (!compatibility.compatible) {
    return {
      experimentType: 'pca',
      compatible:     false,
      compatibility,
      items:          metas,
      parameterDiffs,
      metricDeltas:   [],
      pairwiseNotes:  [
        'Numerical variance deltas are suppressed because the selected PCA experiments are incompatible.',
      ],
    }
  }

  const base = entries[0].result
  const metricDeltas: MetricDeltaRow[] = []
  const pairwiseNotes: string[] = []

  for (let idx = 1; idx < entries.length; idx++) {
    const cmp = entries[idx].result
    const suffix = entries.length > 2 ? ` (${metas[idx].label})` : ''
    const commonComps = Math.min(base.n_components, cmp.n_components)

    for (let k = 0; k < Math.min(commonComps, 2); k++) {
      metricDeltas.push(
        buildDeltaRow({
          metric:    `PC${k + 1} Explained Variance${suffix}`,
          category:  'variance',
          baseline:  isFiniteNumber(base.explained_variance_ratio[k]) ? base.explained_variance_ratio[k] : null,
          compared:  isFiniteNumber(cmp.explained_variance_ratio[k]) ? cmp.explained_variance_ratio[k] : null,
          decimals:  2,
          asPercent: true,
        }),
      )
    }

    const baseCum = base.cumulative_variance_ratio[commonComps - 1]
    const cmpCum = cmp.cumulative_variance_ratio[commonComps - 1]
    metricDeltas.push(
      buildDeltaRow({
        metric:    `Cumulative Variance at ${commonComps} PCs${suffix}`,
        category:  'variance',
        baseline:  isFiniteNumber(baseCum) ? baseCum : null,
        compared:  isFiniteNumber(cmpCum) ? cmpCum : null,
        decimals:  2,
        asPercent: true,
      }),
    )

    const baseTop = rankPcaLoadingsPerComponent(base, 1)[0]?.rankedLoadings[0]?.feature ?? UNAVAILABLE_LABEL
    const cmpTop = rankPcaLoadingsPerComponent(cmp, 1)[0]?.rankedLoadings[0]?.feature ?? UNAVAILABLE_LABEL
    pairwiseNotes.push(
      `${metas[0].label} PC1 top sensor: ${baseTop}; ${metas[idx].label} PC1 top sensor: ${cmpTop}.`,
    )
  }

  return {
    experimentType: 'pca',
    compatible:     true,
    compatibility,
    items:          metas,
    parameterDiffs,
    metricDeltas,
    pairwiseNotes,
  }
}

export interface TsneComparisonInput {
  result:           TsneResult
  sourceDatasetId?: string | null
  label?:           string
}

export function compareTsneExperiments(
  entries: TsneComparisonInput[],
): ExperimentComparisonReport {
  const metas: ComparableExperimentMeta[] = entries.map((e, idx) => ({
    id:              e.result.experiment_id ?? `tsne_${idx}`,
    label:           e.label ?? e.result.experiment_name ?? `t-SNE #${idx + 1}`,
    sourceDatasetId: e.sourceDatasetId ?? null,
    sourceFilename:  e.result.source_filename,
    inputType:       e.result.input_type,
    inputId:         e.result.input_id,
    nSamples:        e.result.n_samples,
    nFeatures:       e.result.n_features,
    featureColumns:  e.result.feature_columns,
    sampleIds:       e.result.sample_ids,
    categoryLabels:  e.result.category_labels,
  }))

  const compatibility = checkExperimentsCompatibility(metas)
  const parameterDiffs = buildDiffRows(
    entries.map((e, idx) => ({
      key: metas[idx].id,
      params: {
        input_type:         e.result.input_type,
        n_components:       e.result.n_components,
        perplexity:         e.result.perplexity,
        learning_rate:      e.result.learning_rate,
        early_exaggeration: e.result.early_exaggeration,
        max_iter:           e.result.max_iter,
        random_state:       e.result.random_state,
        metric:             e.result.metric,
        init:               e.result.init,
      },
    })),
    [
      'input_type',
      'n_components',
      'perplexity',
      'learning_rate',
      'early_exaggeration',
      'max_iter',
      'random_state',
      'metric',
      'init',
    ],
  )

  return {
    experimentType: 'tsne',
    compatible:     compatibility.compatible,
    compatibility,
    items:          metas,
    parameterDiffs,
    // Intentionally NEVER compute global coordinate distances across t-SNE embeddings
    metricDeltas:   [],
    pairwiseNotes: [
      TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER,
      ...(compatibility.compatible
        ? ['Compatible dataset & sample alignment verified; compare hyperparameters and visual local neighborhood consistency only (global coordinate distances omitted).']
        : ['Global comparison blocked due to experiment incompatibility.']),
    ],
  }
}

export interface EvaluationComparisonInput {
  result:           EvaluationResult
  sourceDatasetId?: string | null
  label?:           string
}

export function compareEvaluationExperiments(
  entries: EvaluationComparisonInput[],
): ExperimentComparisonReport {
  const metas: ComparableExperimentMeta[] = entries.map((e, idx) => ({
    id:              e.result.experiment_id ?? `eval_${idx}`,
    label:           e.label ?? e.result.experiment_name ?? `Evaluation #${idx + 1}`,
    sourceDatasetId: e.sourceDatasetId ?? e.result.source_dataset_id ?? null,
    sourceFilename:  e.result.source_filename,
    inputType:       e.result.input_type,
    inputId:         e.result.input_id,
    nSamples:        e.result.n_samples,
    nFeatures:       e.result.n_features,
    featureColumns:  e.result.feature_columns,
    sampleIds:       e.result.sample_ids,
    categoryLabels:  e.result.category_labels,
  }))

  const compatibility = checkExperimentsCompatibility(metas)

  const paramKeySet = new Set<string>(['algorithm', 'input_type', 'preprocessing_summary'])
  for (const e of entries) {
    for (const k of Object.keys(e.result.algorithm_params ?? {})) {
      paramKeySet.add(k)
    }
  }
  const paramKeys = Array.from(paramKeySet)

  const parameterDiffs = buildDiffRows(
    entries.map((e, idx) => ({
      key: metas[idx].id,
      params: {
        algorithm:             e.result.algorithm,
        input_type:            e.result.input_type,
        preprocessing_summary: e.result.preprocessing_summary ?? 'None',
        ...(e.result.algorithm_params ?? {}),
      },
    })),
    paramKeys,
  )

  if (!compatibility.compatible) {
    return {
      experimentType: 'evaluation',
      compatible:     false,
      compatibility,
      items:          metas,
      parameterDiffs,
      metricDeltas:   [],
      pairwiseNotes:  [
        'Metric comparisons are suppressed because the selected Evaluation experiments are incompatible.',
      ],
    }
  }

  const base = entries[0].result
  const metricDeltas: MetricDeltaRow[] = []

  for (let idx = 1; idx < entries.length; idx++) {
    const cmp = entries[idx].result
    const suffix = entries.length > 2 ? ` (${metas[idx].label})` : ''

    metricDeltas.push(
      buildDeltaRow({
        metric:   `Clusters Found${suffix}`,
        category: 'cluster_counts',
        baseline: base.n_clusters_found,
        compared: cmp.n_clusters_found,
        decimals: 0,
      }),
      buildDeltaRow({
        metric:   `Noise Samples (-1)${suffix}`,
        category: 'cluster_counts',
        baseline: base.n_noise_samples,
        compared: cmp.n_noise_samples,
        decimals: 0,
      }),
      buildDeltaRow({
        metric:   `Internal Silhouette (Sensor Space)${suffix}`,
        category: 'internal_validity',
        baseline: base.internal_metrics.silhouette_score,
        compared: cmp.internal_metrics.silhouette_score,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Internal Davies-Bouldin Index (Sensor Space)${suffix}`,
        category: 'internal_validity',
        baseline: base.internal_metrics.davies_bouldin_index,
        compared: cmp.internal_metrics.davies_bouldin_index,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Internal Calinski-Harabasz Index (Sensor Space)${suffix}`,
        category: 'internal_validity',
        baseline: base.internal_metrics.calinski_harabasz_index,
        compared: cmp.internal_metrics.calinski_harabasz_index,
        decimals: 2,
      }),
      buildDeltaRow({
        metric:   `Post-Hoc Adjusted Rand Index (ARI)${suffix}`,
        category: 'label_assisted_post_hoc',
        baseline: base.contingency_analysis.adjusted_rand_index,
        compared: cmp.contingency_analysis.adjusted_rand_index,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Post-Hoc Normalized Mutual Info (NMI)${suffix}`,
        category: 'label_assisted_post_hoc',
        baseline: base.contingency_analysis.normalized_mutual_info,
        compared: cmp.contingency_analysis.normalized_mutual_info,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Post-Hoc V-Measure${suffix}`,
        category: 'label_assisted_post_hoc',
        baseline: base.contingency_analysis.v_measure,
        compared: cmp.contingency_analysis.v_measure,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Post-Hoc Homogeneity${suffix}`,
        category: 'label_assisted_post_hoc',
        baseline: base.contingency_analysis.homogeneity,
        compared: cmp.contingency_analysis.homogeneity,
        decimals: 4,
      }),
      buildDeltaRow({
        metric:   `Post-Hoc Completeness${suffix}`,
        category: 'label_assisted_post_hoc',
        baseline: base.contingency_analysis.completeness,
        compared: cmp.contingency_analysis.completeness,
        decimals: 4,
      }),
    )
  }

  return {
    experimentType: 'evaluation',
    compatible:     true,
    compatibility,
    items:          metas,
    parameterDiffs,
    metricDeltas,
    pairwiseNotes:  [EVALUATION_NON_SUPERVISED_NOTE],
  }
}

/* ─────────────────────────────────────────────────────────────────
   F. Deterministic 4-Section Structured Research Summary
───────────────────────────────────────────────────────────────── */

export interface StructuredResearchSummary {
  observedFacts:             string[]
  calculatedResults:         string[]
  cautiousInterpretations:   string[]
  limitationsAndUnavailable: string[]
}

export interface ResearchSummaryInput {
  datasetInsights?:    DatasetProfileInsights | null
  pcaInsights?:        PcaInsightsSummary | null
  tsneInsights?:       TsneInsightsSummary | null
  evaluationInsights?: EvaluationInsightsSummary | null
  comparisonReports?:  ExperimentComparisonReport[]
}

export function buildStructuredResearchSummary(
  input: ResearchSummaryInput,
): StructuredResearchSummary {
  const observedFacts: string[] = []
  const calculatedResults: string[] = []
  const cautiousInterpretations: string[] = []
  const limitationsAndUnavailable: string[] = []

  const ds = input.datasetInsights ?? null
  const pca = input.pcaInsights ?? null
  const tsne = input.tsneInsights ?? null
  const ev = input.evaluationInsights ?? null

  if (ds) {
    const catEntries = Object.entries(ds.categoryCounts)
    const catDesc =
      ds.categoryColumn && catEntries.length > 0
        ? `Category column '${ds.categoryColumn}' contains ${catEntries.map(([k, v]) => `${k} (n=${v})`).join(', ')}.`
        : 'No botanical category column is assigned on this dataset.'

    observedFacts.push(
      `Analyzed '${ds.datasetName}' (${ds.inputType === 'processed_dataset' ? 'processed dataset' : 'raw dataset'}) with ${ds.sampleCount} samples and ${ds.sensorFeatureCount} sensor channels.`,
      catDesc,
      `Data quality scan recorded ${ds.totalMissing} missing (NaN), ${ds.totalInvalid} invalid (Inf/non-numeric), ${ds.duplicateRows} duplicate sensor rows, and ${ds.duplicateIdCount} duplicate sample IDs.`,
    )
    if (ds.preprocessing) {
      const retention =
        ds.preprocessing.sampleRetentionPct !== null
          ? ` (${formatMetric(ds.preprocessing.sampleRetentionPct, 1)}% row retention from raw ${ds.preprocessing.rawSampleCount} to ${ds.preprocessing.processedSampleCount} samples)`
          : ''
      observedFacts.push(
        `Preprocessing configuration: ${ds.preprocessing.preprocessingSummary ?? ds.preprocessing.scalerType ?? 'Recorded pipeline'}${retention}.`,
      )
    }

    const topVar = ds.rankedVariability.find(
      (c) => c.variabilityBasis === 'cv' || c.variabilityBasis === 'std',
    )
    if (topVar) {
      calculatedResults.push(`Highest-variability sensor channel: ${topVar.summaryText}`)
    }

    if (ds.highCorrelationPairs.length > 0) {
      const topPair = ds.highCorrelationPairs[0]
      calculatedResults.push(
        `Detected ${ds.highCorrelationPairs.length} high linear-correlation sensor pair(s); strongest: ${topPair.summaryText}`,
      )
      cautiousInterpretations.push(
        `Strong pairwise linear correlation between sensor channels suggests shared linear co-variation in sensor responses, which may represent overlapping sensitivity profiles rather than causal mechanisms.`,
      )
    } else {
      calculatedResults.push(
        'No sensor pairs met or exceeded the configured high linear-correlation threshold.',
      )
    }

    if (ds.zeroVarianceChannels.length > 0) {
      limitationsAndUnavailable.push(
        `Zero-variance sensor channel(s) detected (${ds.zeroVarianceChannels.join(', ')}); correlations involving constant channels remain unavailable.`,
      )
    }
    if (ds.nearConstantChannels.length > 0) {
      limitationsAndUnavailable.push(
        `Near-constant sensor channel(s) flagged: ${ds.nearConstantChannels.join(', ')}.`,
      )
    }
    if (ds.totalMissing > 0 || ds.totalInvalid > 0) {
      limitationsAndUnavailable.push(
        `Missing (${ds.totalMissing}) and invalid (${ds.totalInvalid}) sensor entries were not imputed; descriptive and pairwise correlation counts reflect valid finite observations only.`,
      )
    }
    if (!ds.categoryColumn || catEntries.length === 0) {
      limitationsAndUnavailable.push(
        'Category distribution and post-hoc category agreement metrics are unavailable without assigned category labels.',
      )
    }
  } else {
    limitationsAndUnavailable.push('Dataset profile data has not been loaded yet.')
  }

  if (pca) {
    observedFacts.push(
      `Stored PCA run (${pca.experimentName ?? pca.experimentId ?? 'saved'}): ${pca.nComponents} components computed across ${pca.nSamples} samples and ${pca.nFeatures} features.`,
    )
    calculatedResults.push(pca.factualSummary)
    cautiousInterpretations.push(
      `PCA components represent orthogonal linear variance directions in sensor measurements; variance concentration in leading components summarizes linear structure without inferring supervised separability.`,
    )
    for (const w of pca.warnings) {
      limitationsAndUnavailable.push(`PCA warning: ${w}`)
    }
  } else {
    limitationsAndUnavailable.push('No saved PCA experiment is attached to this research summary.')
  }

  if (tsne) {
    observedFacts.push(
      `Stored t-SNE embedding (${tsne.experimentName ?? tsne.experimentId ?? 'saved'}): ${tsne.nComponents}D with perplexity=${tsne.hyperparameters.perplexity}, learning_rate=${formatMetric(tsne.hyperparameters.learningRate, 2)}, random_state=${tsne.hyperparameters.randomState}.`,
    )
    cautiousInterpretations.push(
      `t-SNE coordinates highlight local neighborhood similarity among samples; perceived cluster spacing and global distances should be treated as qualitative visual patterns only.`,
    )
    for (const w of tsne.warnings) {
      limitationsAndUnavailable.push(`t-SNE warning: ${w}`)
    }
  } else {
    limitationsAndUnavailable.push('No saved t-SNE experiment is attached to this research summary.')
  }

  if (ev) {
    const internal = ev.unsupervisedInternal
    const postHoc = ev.labelAssistedPostHoc

    observedFacts.push(
      `Stored Clustering Evaluation (${ev.experimentName ?? ev.experimentId ?? ev.algorithm}): algorithm='${ev.algorithm}', clusters found=${internal.nClustersFound}, noise samples=${internal.nNoiseSamples} (${formatMetric(internal.noisePercentage, 1)}%).`,
    )
    calculatedResults.push(
      `Unsupervised sensor-space validity: Silhouette = ${internal.silhouetteText}, Davies-Bouldin = ${internal.daviesBouldinText}, Calinski-Harabasz = ${internal.calinskiHarabaszText}.`,
    )

    if (postHoc.available && postHoc.contingencyAvailable) {
      calculatedResults.push(
        `Label-assisted post-hoc agreement (descriptive only): ARI = ${postHoc.ariText}, NMI = ${postHoc.nmiText}, Homogeneity = ${postHoc.homogeneityText}, Completeness = ${postHoc.completenessText}, V-measure = ${postHoc.vMeasureText}.`,
      )
      cautiousInterpretations.push(
        `Agreement between unsupervised sensor clusters and category labels (${ev.labelAssistedPostHoc.categoryColumn ?? 'category'}) reflects post-hoc alignment on measured features only and does not establish supervised predictive performance, botanical authenticity, or therapeutic properties.`,
      )
    } else {
      limitationsAndUnavailable.push(
        postHoc.note ?? 'Label-assisted category evaluation and contingency metrics are unavailable.',
      )
    }

    if (!internal.valid) {
      limitationsAndUnavailable.push(
        internal.note ?? 'Internal clustering validity metrics are unavailable for this partition (e.g., all-noise or single-cluster output).',
      )
    }
    for (const w of ev.warnings) {
      limitationsAndUnavailable.push(`Evaluation note: ${w}`)
    }
  } else {
    limitationsAndUnavailable.push('No saved Category Separation evaluation is attached to this research summary.')
  }

  for (const rep of input.comparisonReports ?? []) {
    if (!rep.compatible) {
      limitationsAndUnavailable.push(
        `${rep.experimentType.toUpperCase()} experiment comparison blocked: ${rep.compatibility.reasons.join(' ')}`,
      )
    } else {
      observedFacts.push(
        `Compared ${rep.items.length} compatible ${rep.experimentType.toUpperCase()} experiment(s): ${rep.items.map((i) => i.label).join(' vs ')}.`,
      )
    }
  }

  return {
    observedFacts,
    calculatedResults,
    cautiousInterpretations,
    limitationsAndUnavailable,
  }
}

/* ─────────────────────────────────────────────────────────────────
   Export Builders (JSON, CSV, Markdown) — preserves null/Unavailable
───────────────────────────────────────────────────────────────── */

export interface ResearchInsightsExportPayload {
  summary:           StructuredResearchSummary
  datasetInsights?:  DatasetProfileInsights | null
  pcaInsights?:      PcaInsightsSummary | null
  tsneInsights?:     TsneInsightsSummary | null
  evaluationInsights?: EvaluationInsightsSummary | null
  comparisons?:      ExperimentComparisonReport[]
}

export function buildResearchInsightsJson(payload: ResearchInsightsExportPayload): string {
  const doc = {
    module:      'Module 09 — Research Insights',
    exported_at: new Date().toISOString(),
    scientific_boundaries: {
      correlation_note: CORRELATION_NON_CAUSAL_NOTE,
      tsne_note:        TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER,
      evaluation_note:  EVALUATION_NON_SUPERVISED_NOTE,
    },
    structured_summary: payload.summary,
    dataset_profile:    payload.datasetInsights ?? null,
    pca_insights:       payload.pcaInsights ?? null,
    tsne_insights:      payload.tsneInsights
      ? {
          ...payload.tsneInsights,
          // Keep metadata/hyperparameters/disclaimer compact; omit dense coordinates only if oversized? Retain alignedCount & sample summary cleanly
          points_count: payload.tsneInsights.points.length,
        }
      : null,
    evaluation_insights: payload.evaluationInsights ?? null,
    comparisons:         payload.comparisons ?? [],
  }
  return JSON.stringify(doc, null, 2)
}

export function buildResearchInsightsCsv(payload: ResearchInsightsExportPayload): string {
  const lines: string[] = []
  const pushRow = (...cells: unknown[]) => {
    lines.push(cells.map(escapeCsvCell).join(','))
  }

  pushRow('section', 'key_or_channel', 'metric_or_field', 'value', 'unit_or_context')

  if (payload.datasetInsights) {
    const ds = payload.datasetInsights
    pushRow('Dataset Overview', ds.datasetName, 'input_type', ds.inputType, ds.inputId)
    pushRow('Dataset Overview', ds.datasetName, 'sample_count', ds.sampleCount, 'samples')
    pushRow('Dataset Overview', ds.datasetName, 'sensor_feature_count', ds.sensorFeatureCount, 'channels')
    pushRow('Dataset Overview', ds.datasetName, 'total_missing', ds.totalMissing, 'NaN readings')
    pushRow('Dataset Overview', ds.datasetName, 'total_invalid', ds.totalInvalid, 'Inf/non-numeric readings')

    for (const s of ds.rankedVariability) {
      pushRow('Sensor Variability', s.column, 'rank', s.rank, s.variabilityBasis)
      pushRow('Sensor Variability', s.column, 'mean', formatCsvMetric(s.mean), s.unit ?? '')
      pushRow('Sensor Variability', s.column, 'std_ddof1', formatCsvMetric(s.std), s.unit ?? '')
      pushRow('Sensor Variability', s.column, 'cv', formatCsvMetric(s.cv), s.isZeroVariance ? 'zero-variance' : '')
      pushRow('Sensor Variability', s.column, 'iqr', formatCsvMetric(s.iqr), s.unit ?? '')
    }

    for (const p of ds.highCorrelationPairs) {
      pushRow(
        'Linear Sensor Correlation',
        `${p.sensorA} <-> ${p.sensorB}`,
        'pearson_r',
        formatCsvMetric(p.correlation),
        `n=${p.observationCount}; linear association only`,
      )
    }
  }

  if (payload.pcaInsights) {
    const pca = payload.pcaInsights
    for (const c of pca.components) {
      pushRow('PCA Variance', c.componentLabel, 'explained_variance_ratio', formatCsvMetric(c.explainedVariance), c.explainedPctText)
      pushRow('PCA Variance', c.componentLabel, 'cumulative_variance_ratio', formatCsvMetric(c.cumulativeVariance), c.cumulativePctText)
      for (const l of c.rankedLoadings) {
        pushRow('PCA Top Loadings', `${c.componentLabel}:${l.feature}`, `rank_${l.rank}_loading`, formatCsvMetric(l.loading), l.direction)
      }
    }
  }

  if (payload.tsneInsights) {
    const ts = payload.tsneInsights
    pushRow('t-SNE Exploratory', ts.experimentName ?? ts.experimentId ?? 't-SNE', 'perplexity', ts.hyperparameters.perplexity, 'local neighborhood parameter')
    pushRow('t-SNE Exploratory', ts.experimentName ?? ts.experimentId ?? 't-SNE', 'resolved_learning_rate', formatCsvMetric(ts.hyperparameters.learningRate, 4), 'exploratory')
    pushRow('t-SNE Exploratory', ts.experimentName ?? ts.experimentId ?? 't-SNE', 'disclaimer', TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER, '')
  }

  if (payload.evaluationInsights) {
    const ev = payload.evaluationInsights
    const u = ev.unsupervisedInternal
    const l = ev.labelAssistedPostHoc
    pushRow('Evaluation Internal (Sensor Space)', ev.algorithm, 'clusters_found', u.nClustersFound, `noise=${u.nNoiseSamples}`)
    pushRow('Evaluation Internal (Sensor Space)', ev.algorithm, 'silhouette_score', formatCsvMetric(u.silhouetteScore), 'not classification accuracy')
    pushRow('Evaluation Internal (Sensor Space)', ev.algorithm, 'davies_bouldin_index', formatCsvMetric(u.daviesBouldinIndex), 'not classification accuracy')
    pushRow('Evaluation Internal (Sensor Space)', ev.algorithm, 'calinski_harabasz_index', formatCsvMetric(u.calinskiHarabaszIndex, 4), 'not classification accuracy')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'category_silhouette', formatCsvMetric(l.categorySilhouette), l.categoryColumn ?? 'none')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'adjusted_rand_index', formatCsvMetric(l.ari), 'post-hoc agreement')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'normalized_mutual_info', formatCsvMetric(l.nmi), 'post-hoc agreement')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'homogeneity', formatCsvMetric(l.homogeneity), 'post-hoc agreement')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'completeness', formatCsvMetric(l.completeness), 'post-hoc agreement')
    pushRow('Evaluation Post-Hoc (Label-Assisted)', ev.algorithm, 'v_measure', formatCsvMetric(l.vMeasure), 'post-hoc agreement')
  }

  for (const bullet of payload.summary.observedFacts) {
    pushRow('Summary: Observed Facts', '', 'statement', bullet, '')
  }
  for (const bullet of payload.summary.calculatedResults) {
    pushRow('Summary: Calculated Results', '', 'statement', bullet, '')
  }
  for (const bullet of payload.summary.cautiousInterpretations) {
    pushRow('Summary: Cautious Interpretations', '', 'statement', bullet, '')
  }
  for (const bullet of payload.summary.limitationsAndUnavailable) {
    pushRow('Summary: Limitations & Unavailable', '', 'statement', bullet, '')
  }

  return lines.join('\n')
}

export function buildResearchInsightsMarkdown(payload: ResearchInsightsExportPayload): string {
  const md: string[] = []
  md.push('# DravyaSense — Research Insights Report')
  md.push('')

  if (payload.datasetInsights) {
    const ds = payload.datasetInsights
    md.push(`- **Dataset:** \`${ds.datasetName}\` (\`${ds.inputType}\`)`)
    md.push(`- **Dimensions:** ${ds.sampleCount} samples × ${ds.sensorFeatureCount} sensor channels`)
    md.push('')
  }

  const renderSection = (title: string, items: string[]) => {
    md.push(`## ${title}`)
    if (items.length === 0) {
      md.push('- None reported.')
    } else {
      for (const item of items) md.push(`- ${item}`)
    }
    md.push('')
  }

  renderSection('1. Observed Facts', payload.summary.observedFacts)
  renderSection('2. Calculated Results', payload.summary.calculatedResults)
  renderSection('3. Cautious Interpretations', payload.summary.cautiousInterpretations)
  renderSection('4. Limitations and Unavailable Information', payload.summary.limitationsAndUnavailable)

  if (payload.evaluationInsights) {
    const u = payload.evaluationInsights.unsupervisedInternal
    const l = payload.evaluationInsights.labelAssistedPostHoc
    md.push('## Clustering & Separation Metrics')
    md.push('')
    md.push('> ' + EVALUATION_NON_SUPERVISED_NOTE)
    md.push('')
    md.push('| Scope | Metric | Value |')
    md.push('| :--- | :--- | :--- |')
    md.push(`| Unsupervised (Sensor Space) | Silhouette Score | ${u.silhouetteText} |`)
    md.push(`| Unsupervised (Sensor Space) | Davies–Bouldin Index | ${u.daviesBouldinText} |`)
    md.push(`| Unsupervised (Sensor Space) | Calinski–Harabasz Index | ${u.calinskiHarabaszText} |`)
    md.push(`| Label-Assisted Post-Hoc | Adjusted Rand Index (ARI) | ${l.ariText} |`)
    md.push(`| Label-Assisted Post-Hoc | Normalized Mutual Info (NMI) | ${l.nmiText} |`)
    md.push(`| Label-Assisted Post-Hoc | Homogeneity | ${l.homogeneityText} |`)
    md.push(`| Label-Assisted Post-Hoc | Completeness | ${l.completenessText} |`)
    md.push(`| Label-Assisted Post-Hoc | V-Measure | ${l.vMeasureText} |`)
    md.push('')
  }

  if (payload.datasetInsights?.highCorrelationPairs.length) {
    md.push('## High Linear-Correlation Sensor Pairs')
    md.push('')
    md.push(`> ${payload.datasetInsights.correlationNote}`)
    md.push('')
    md.push('| Sensor A | Sensor B | Pearson r | Paired n |')
    md.push('| :--- | :--- | :---: | :---: |')
    for (const p of payload.datasetInsights.highCorrelationPairs) {
      md.push(`| ${p.sensorA} | ${p.sensorB} | ${formatMetric(p.correlation, 4)} | ${p.observationCount} |`)
    }
    md.push('')
  }

  return md.join('\n')
}
