/**
 * Focused unit tests for frontend/src/utils/researchInsights.ts.
 *
 * Pure synthetic fixtures only — zero network requests, zero DB writes,
 * and zero third-party test-runner dependencies (runs directly on Node 24+).
 */

import type { DatasetProfileResponse } from '../api/insights.ts'
import type { PcaResult } from '../api/pca.ts'
import type { TsneResult } from '../api/tsne.ts'
import type { EvaluationResult } from '../api/evaluation.ts'
import {
  TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER,
  UNAVAILABLE_LABEL,
  alignExperimentSamplesById,
  analyzeEvaluationInsights,
  analyzePcaInsights,
  analyzeTsneInsights,
  buildResearchInsightsCsv,
  buildResearchInsightsJson,
  buildResearchInsightsMarkdown,
  buildStructuredResearchSummary,
  compareEvaluationExperiments,
  comparePcaExperiments,
  compareTsneExperiments,
  escapeCsvCell,
  formatHighCorrelationPairs,
  formatMetric,
  formatPercent,
  interpretDatasetProfile,
  rankPcaLoadingsPerComponent,
} from './researchInsights.ts'

let passed = 0
let failed = 0

function assert(cond: boolean, message: string): void {
  if (!cond) {
    failed += 1
    throw new Error(`ASSERTION FAILED: ${message}`)
  }
}

function test(name: string, fn: () => void): void {
  try {
    fn()
    passed += 1
    console.log(`  PASS  ${name}`)
  } catch (err) {
    failed += 1
    console.error(`  FAIL  ${name}:`, err instanceof Error ? err.message : String(err))
  }
}

function makeProfileFixture(): DatasetProfileResponse {
  return {
    std_convention: 'sample (ddof=1)',
    metadata: {
      input_type:            'raw_dataset',
      input_id:              'ds-1',
      source_dataset_id:     'ds-1',
      dataset_name:          'magnolia_electronic_tongue.csv',
      measurement_type:      'electronic_tongue',
      source_attribution:    'Synthetic Fixture',
      preprocessing_summary: null,
      scaler_type:           null,
      sample_count:          60,
      sensor_feature_count:  4,
      sensor_columns:        ['S_high_cv', 'S_low_cv', 'S_zero_mean', 'S_const'],
      category_column:       'origin',
      sample_id_column:      'sample_id',
      category_counts:       { AYHP: 30, JYHP: 30 },
      column_units:          { S_high_cv: 'mV', S_low_cv: 'mV', S_zero_mean: 'mV', S_const: 'mV' },
    },
    sensors: [
      {
        column: 'S_low_cv', unit: 'mV', valid_count: 60, missing_count: 0, invalid_count: 0, unique_count: 50,
        mean: 100.0, std: 5.0, variance: 25.0, min: 90, q1: 96, median: 100, q3: 104, max: 110,
        iqr: 8.0, range: 20.0, skewness: 0.1, kurtosis: -0.2, cv: 0.05,
        is_zero_variance: false, is_near_constant: false,
      },
      {
        column: 'S_high_cv', unit: 'mV', valid_count: 58, missing_count: 2, invalid_count: 0, unique_count: 58,
        mean: 10.0, std: 4.5, variance: 20.25, min: 1.0, q1: 7.0, median: 10.0, q3: 13.0, max: 19.0,
        iqr: 6.0, range: 18.0, skewness: 0.2, kurtosis: 0.1, cv: 0.45,
        is_zero_variance: false, is_near_constant: false,
      },
      {
        column: 'S_zero_mean', unit: 'mV', valid_count: 60, missing_count: 0, invalid_count: 0, unique_count: 60,
        mean: 0.0, std: 2.0, variance: 4.0, min: -4.0, q1: -1.5, median: 0.0, q3: 1.5, max: 4.0,
        iqr: 3.0, range: 8.0, skewness: 0.0, kurtosis: -1.2, cv: null,
        is_zero_variance: false, is_near_constant: false,
      },
      {
        column: 'S_const', unit: 'mV', valid_count: 60, missing_count: 0, invalid_count: 0, unique_count: 1,
        mean: 5.0, std: 0.0, variance: 0.0, min: 5.0, q1: 5.0, median: 5.0, q3: 5.0, max: 5.0,
        iqr: 0.0, range: 0.0, skewness: null, kurtosis: null, cv: 0.0,
        is_zero_variance: true, is_near_constant: false,
      },
    ],
    correlations: {
      sensor_columns:     ['S_high_cv', 'S_low_cv', 'S_zero_mean', 'S_const'],
      threshold:          0.85,
      method:             'pearson',
      association_note:   'Linear association only; not causal.',
      matrix:             [
        [1, -0.91, 0.2, null],
        [-0.91, 1, 0.1, null],
        [0.2, 0.1, 1, null],
        [null, null, null, null],
      ],
      observation_counts: [
        [58, 58, 58, 58],
        [58, 60, 60, 60],
        [58, 60, 60, 60],
        [58, 60, 60, 60],
      ],
      high_correlation_pairs: [
        {
          sensor_a: 'S_high_cv',
          sensor_b: 'S_low_cv',
          correlation: -0.91,
          abs_correlation: 0.91,
          observation_count: 58,
        },
      ],
    },
    quality: {
      total_missing: 2,
      total_invalid: 0,
      duplicate_rows: 0,
      duplicate_row_sample_ids: [],
      duplicate_id_count: 0,
      duplicate_ids: [],
      zero_variance_channels: ['S_const'],
      near_constant_channels: [],
      columns: [],
    },
    warnings: ['Zero-variance sensor channel(s) detected: S_const.'],
  }
}

function makePcaFixture(overrides: Partial<PcaResult> = {}): PcaResult {
  return {
    experiment_id:             'pca-1',
    input_type:                'raw_dataset',
    input_id:                  'ds-1',
    source_filename:           'magnolia_electronic_tongue.csv',
    preprocessing_summary:     null,
    experiment_name:           'PCA Run A',
    n_samples:                 4,
    n_features:                3,
    n_components:              2,
    feature_columns:           ['S1', 'S2', 'S3'],
    sample_ids:                ['A1', 'A2', 'B1', 'B2'],
    category_labels:           ['AYHP', 'AYHP', 'JYHP', 'JYHP'],
    category_column:           'origin',
    explained_variance_ratio:  [0.725, 0.215],
    cumulative_variance_ratio: [0.725, 0.94],
    scores:                    [[1.2, -0.3], [0.8, 0.2], [-1.1, 0.4], [-0.9, -0.3]],
    loadings:                  [
      [0.35, -0.92, 0.16],
      [-0.65, 0.1, 0.75],
    ],
    sklearn_version: '1.5.2',
    warnings:        [],
    created_at:      '2026-11-30T00:00:00Z',
    ...overrides,
  }
}

function makeTsneFixture(overrides: Partial<TsneResult> = {}): TsneResult {
  return {
    experiment_id:         'tsne-1',
    input_type:            'raw_dataset',
    input_id:              'ds-1',
    source_filename:       'magnolia_electronic_tongue.csv',
    preprocessing_summary: null,
    experiment_name:       't-SNE Run A',
    n_samples:             4,
    n_features:            3,
    n_components:          2,
    feature_columns:       ['S1', 'S2', 'S3'],
    sample_ids:            ['A1', 'A2', 'B1', 'B2'],
    category_labels:       ['AYHP', 'AYHP', 'JYHP', 'JYHP'],
    category_column:       'origin',
    perplexity:            15,
    learning_rate:         50,
    early_exaggeration:    12,
    max_iter:              1000,
    random_state:          42,
    metric:                'euclidean',
    init:                  'pca',
    embedding:             [[2.1, -1.4], [1.9, -1.2], [-2.0, 1.5], [-1.8, 1.3]],
    sklearn_version:       '1.5.2',
    warnings:              [],
    created_at:            '2026-11-30T00:00:00Z',
    ...overrides,
  }
}

function makeEvalFixture(overrides: Partial<EvaluationResult> = {}): EvaluationResult {
  return {
    experiment_id:         'eval-1',
    experiment_name:       'K-Means Eval A',
    input_type:            'raw_dataset',
    input_id:              'ds-1',
    source_dataset_id:     'ds-1',
    source_filename:       'magnolia_electronic_tongue.csv',
    preprocessing_summary: null,
    preprocessing_config:  null,
    n_samples:             4,
    n_features:            3,
    feature_columns:       ['S1', 'S2', 'S3'],
    sample_ids:            ['A1', 'A2', 'B1', 'B2'],
    category_labels:       ['AYHP', 'AYHP', 'JYHP', 'JYHP'],
    category_column:       'origin',
    algorithm:             'kmeans',
    algorithm_params:      { n_clusters: 2, random_state: 42, n_init: 10 },
    cluster_labels:        [0, 0, 1, 1],
    n_clusters_found:      2,
    n_noise_samples:       0,
    noise_percentage:      0,
    cluster_counts:        { 'Cluster 0': 2, 'Cluster 1': 2 },
    internal_metrics: {
      valid:                   true,
      distance_metric:         'euclidean',
      evaluated_sample_count:  4,
      excluded_noise_count:    0,
      silhouette_score:        0.5123,
      davies_bouldin_index:    0.6543,
      calinski_harabasz_index: 42.5,
      note:                    'Sensor-space metrics',
    },
    category_evaluation: {
      available:               true,
      evaluation_type:         'label_assisted_post_hoc',
      category_column:         'origin',
      n_categories:            2,
      category_counts:         { AYHP: 2, JYHP: 2 },
      valid:                   true,
      silhouette_score:        0.48,
      davies_bouldin_index:    0.71,
      calinski_harabasz_index: 38.2,
      note:                    'Label-assisted only',
    },
    contingency_analysis: {
      available:              true,
      evaluation_type:        'post_hoc_descriptive_agreement',
      cluster_names:          ['Cluster 0', 'Cluster 1'],
      category_names:         ['AYHP', 'JYHP'],
      matrix:                 [[2, 0], [0, 2]],
      adjusted_rand_index:    1.0,
      normalized_mutual_info: 1.0,
      v_measure:              1.0,
      homogeneity:            1.0,
      completeness:           1.0,
      note:                   'Post-hoc contingency',
    },
    embeddings: {
      pca:  { available: false, experiment_id: null, experiment_name: null, n_components: null, explained_variance_ratio: [], sample_ids: [], coordinates_2d: [], reason: null },
      tsne: { available: false, experiment_id: null, experiment_name: null, perplexity: null, learning_rate: null, max_iter: null, random_state: null, sample_ids: [], coordinates_2d: [], reason: null },
    },
    warnings:        [],
    sklearn_version: '1.5.2',
    created_at:      '2026-11-30T00:00:00Z',
    ...overrides,
  }
}

export function runAllResearchInsightsTests(): { passed: number; failed: number } {
  test('1. Null and non-finite formatting never produces zero', () => {
    assert(formatMetric(null) === UNAVAILABLE_LABEL, 'null should render Unavailable')
    assert(formatMetric(undefined) === UNAVAILABLE_LABEL, 'undefined should render Unavailable')
    assert(formatMetric(Number.NaN) === UNAVAILABLE_LABEL, 'NaN should render Unavailable')
    assert(formatMetric(Number.POSITIVE_INFINITY) === UNAVAILABLE_LABEL, 'Inf should render Unavailable')
    assert(formatPercent(Number.NaN) === UNAVAILABLE_LABEL, 'NaN percent should render Unavailable')
    assert(formatMetric(0, 4) === '0.0000', 'actual numeric 0 must still format as 0.0000')
  })

  test('2. Dataset variability ranking & non-causal correlation pair formatting', () => {
    const profile = makeProfileFixture()
    const insights = interpretDatasetProfile(profile)
    assert(insights.rankedVariability[0].column === 'S_high_cv', 'S_high_cv (CV=0.45) should rank 1st')
    assert(insights.rankedVariability[1].column === 'S_low_cv', 'S_low_cv (CV=0.05) should rank 2nd')
    const zeroMeanItem = insights.rankedVariability.find((c) => c.column === 'S_zero_mean')
    assert(zeroMeanItem?.variabilityBasis === 'std' && zeroMeanItem.cv === null, 'zero-mean channel uses std fallback')
    const constItem = insights.rankedVariability.find((c) => c.column === 'S_const')
    assert(constItem?.isZeroVariance === true && constItem.variabilityBasis === 'constant', 'zero-variance retained')

    const pairs = formatHighCorrelationPairs(profile.correlations)
    assert(pairs.length === 1, 'should format 1 high correlation pair')
    assert(pairs[0].direction === 'negative' && pairs[0].observationCount === 58, 'negative direction & n=58')
  })

  test('3. PCA loading ranking by absolute magnitude & variance thresholds', () => {
    const pca = makePcaFixture()
    const ranked = rankPcaLoadingsPerComponent(pca)
    assert(ranked[0].rankedLoadings[0].feature === 'S2', 'PC1 top loading should be S2 (|-0.92|)')
    assert(ranked[0].rankedLoadings[0].direction === 'negative', 'S2 loading direction negative')
    assert(ranked[0].rankedLoadings[1].feature === 'S1', 'PC1 2nd loading S1 (0.35)')

    const summary = analyzePcaInsights(pca)
    assert(summary.totalVariancePct === '94.00%', `expected 94.00%, got ${summary.totalVariancePct}`)
    assert(summary.componentsToReach80 === 2, 'reaches 80% at PC2')
    assert(summary.componentsToReach90 === 2, 'reaches 90% at PC2')
    assert(summary.componentsToReach95 === null, '95% not reached within 2 components')
    assert(formatPercent(pca.explained_variance_ratio[0], 2, true) === '72.50%', 'PC1 formatted 72.50%')
  })

  test('4. t-SNE disclaimer & local-neighborhood aligned points', () => {
    const tsne = makeTsneFixture()
    const summary = analyzeTsneInsights(tsne)
    assert(summary.alignmentValid === true && summary.alignedCount === 4, 'all 4 points aligned')
    assert(summary.disclaimer === TSNE_LOCAL_NEIGHBORHOOD_DISCLAIMER, 'mandatory t-SNE disclaimer attached')
    assert(summary.disclaimer.includes('MUST NOT be interpreted quantitatively'), 'warns against quantitative distance')
  })

  test('5. Evaluation metric separation & null metrics stay Unavailable', () => {
    const dbscanNull = makeEvalFixture({
      algorithm:        'dbscan',
      n_clusters_found: 0,
      n_noise_samples:  4,
      noise_percentage: 100,
      internal_metrics: {
        valid:                   false,
        distance_metric:         'euclidean',
        evaluated_sample_count:  0,
        excluded_noise_count:    4,
        silhouette_score:        null,
        davies_bouldin_index:    null,
        calinski_harabasz_index: null,
        note:                    'All noise (-1).',
      },
      contingency_analysis: {
        available:              false,
        evaluation_type:        'post_hoc_descriptive_agreement',
        cluster_names:          [],
        category_names:         [],
        matrix:                 [],
        adjusted_rand_index:    null,
        normalized_mutual_info: null,
        v_measure:              null,
        homogeneity:            null,
        completeness:           null,
        note:                   'Unavailable',
      },
    })
    const summary = analyzeEvaluationInsights(dbscanNull)
    assert(summary.unsupervisedInternal.isSupervisedAccuracy === false, 'not supervised accuracy')
    assert(summary.unsupervisedInternal.silhouetteText === UNAVAILABLE_LABEL, 'null silhouette renders Unavailable')
    assert(summary.unsupervisedInternal.daviesBouldinText === UNAVAILABLE_LABEL, 'null DBI renders Unavailable')
    assert(summary.unsupervisedInternal.calinskiHarabaszText === UNAVAILABLE_LABEL, 'null CH renders Unavailable')
    assert(summary.labelAssistedPostHoc.ariText === UNAVAILABLE_LABEL, 'null ARI renders Unavailable')
  })

  test('6. Sample ID alignment joins out-of-order samples and detects mismatches/duplicates', () => {
    const left = { sample_ids: ['S1', 'S2', 'S3'], category_labels: ['AYHP', 'JYHP', 'AYHP'], label: 'PCA' }
    const rightReordered = { sample_ids: ['S3', 'S1', 'S2'], category_labels: ['AYHP', 'AYHP', 'JYHP'], label: 't-SNE' }
    const okJoin = alignExperimentSamplesById(left, rightReordered)
    assert(okJoin.ok === true && okJoin.records.length === 3 && okJoin.categoryMismatches === 0, 'aligned by ID')
    if (okJoin.ok) {
      assert(okJoin.records[0].sampleId === 'S1' && okJoin.records[0].rightIndex === 1, 'S1 mapped to index 1')
    }

    const dup = alignExperimentSamplesById({ sample_ids: ['S1', 'S1'] }, { sample_ids: ['S1', 'S2'] })
    assert(dup.ok === false && dup.error.includes('Duplicate'), 'duplicate sample_id rejected')

    const mismatch = alignExperimentSamplesById({ sample_ids: ['S1', 'S2'] }, { sample_ids: ['S1', 'S9'] })
    assert(mismatch.ok === false && mismatch.error.includes('mismatch'), 'ID mismatch rejected')
  })

  test('7. Compatible & incompatible experiment comparisons + parameter differences', () => {
    const pcaA = makePcaFixture({ experiment_id: 'p1', experiment_name: 'PCA n=2', n_components: 2 })
    const pcaB = makePcaFixture({
      experiment_id:             'p2',
      experiment_name:           'PCA n=3',
      n_components:              3,
      explained_variance_ratio:  [0.75, 0.2, 0.04],
      cumulative_variance_ratio: [0.75, 0.95, 0.99],
      loadings:                  [
        [0.4, -0.89, 0.21],
        [-0.6, 0.1, 0.79],
        [0.2, 0.4, 0.89],
      ],
    })
    const compatPca = comparePcaExperiments([
      { result: pcaA, sourceDatasetId: 'ds-1' },
      { result: pcaB, sourceDatasetId: 'ds-1' },
    ])
    assert(compatPca.compatible === true, 'PCA runs on same input should be compatible')
    assert(compatPca.parameterDiffs.find((d) => d.parameter === 'n_components')?.differs === true, 'n_components differs')
    assert(compatPca.metricDeltas.length >= 2, 'PCA variance deltas computed')

    // Incompatible (different feature subset / different input_type)
    const pcaDiffInput = makePcaFixture({
      experiment_id: 'p3',
      input_type:    'processed_dataset',
      input_id:      'proc-1',
      feature_columns: ['S1', 'S2'],
      n_features:    2,
    })
    const incompatPca = comparePcaExperiments([
      { result: pcaA, sourceDatasetId: 'ds-1' },
      { result: pcaDiffInput, sourceDatasetId: 'ds-1' },
    ])
    assert(incompatPca.compatible === false, 'raw vs processed & feature mismatch blocked')
    assert(incompatPca.metricDeltas.length === 0, 'incompatible delta array suppressed')
    assert(incompatPca.compatibility.reasons.length >= 2, 'explicit incompatibility reasons returned')

    // t-SNE comparison NEVER emits global coordinate deltas
    const tsA = makeTsneFixture({ experiment_id: 't1', perplexity: 10 })
    const tsB = makeTsneFixture({ experiment_id: 't2', perplexity: 25 })
    const tsCmp = compareTsneExperiments([
      { result: tsA, sourceDatasetId: 'ds-1' },
      { result: tsB, sourceDatasetId: 'ds-1' },
    ])
    assert(tsCmp.compatible === true && tsCmp.metricDeltas.length === 0, 't-SNE omits coordinate deltas')
    assert(tsCmp.parameterDiffs.find((d) => d.parameter === 'perplexity')?.differs === true, 'perplexity diff flagged')

    // Evaluation comparison preserves null deltas safely
    const evA = makeEvalFixture({ experiment_id: 'e1', algorithm_params: { n_clusters: 2 } })
    const evB = makeEvalFixture({
      experiment_id:    'e2',
      experiment_name:  'Agglomerative k=3',
      algorithm:        'agglomerative',
      algorithm_params: { n_clusters: 3, linkage: 'ward' },
      n_clusters_found: 3,
      internal_metrics: {
        valid:                   true,
        distance_metric:         'euclidean',
        evaluated_sample_count:  4,
        excluded_noise_count:    0,
        silhouette_score:        0.6123,
        davies_bouldin_index:    0.5543,
        calinski_harabasz_index: 50.0,
        note:                    'Ward linkage',
      },
    })
    const evCmp = compareEvaluationExperiments([{ result: evA }, { result: evB }])
    assert(evCmp.compatible === true, 'evaluations on identical input are compatible')
    const silDelta = evCmp.metricDeltas.find((m) => m.metric.includes('Silhouette'))
    assert(silDelta !== undefined && Math.abs((silDelta.delta ?? 0) - 0.1) < 1e-6, 'Silhouette delta = +0.1000')
    assert(evCmp.parameterDiffs.find((d) => d.parameter === 'algorithm')?.differs === true, 'algorithm diff flagged')
  })

  test('8. Structured 4-section summary & CSV/JSON/Markdown exports with CSV escaping', () => {
    const profile = makeProfileFixture()
    const dsInsights = interpretDatasetProfile(profile)
    const pcaInsights = analyzePcaInsights(makePcaFixture())
    const tsneInsights = analyzeTsneInsights(makeTsneFixture())
    const evInsights = analyzeEvaluationInsights(
      makeEvalFixture({
        internal_metrics: {
          valid: false,
          distance_metric: 'euclidean',
          evaluated_sample_count: 0,
          excluded_noise_count: 4,
          silhouette_score: null,
          davies_bouldin_index: null,
          calinski_harabasz_index: null,
          note: 'All noise partition.',
        },
      }),
    )

    const summary = buildStructuredResearchSummary({
      datasetInsights:    dsInsights,
      pcaInsights,
      tsneInsights,
      evaluationInsights: evInsights,
    })
    assert(summary.observedFacts.length >= 4, 'Observed Facts populated')
    assert(summary.calculatedResults.length >= 3, 'Calculated Results populated')
    assert(summary.cautiousInterpretations.length >= 3, 'Cautious Interpretations populated')
    assert(summary.limitationsAndUnavailable.length >= 2, 'Limitations & Unavailable populated')

    assert(escapeCsvCell('a,b"c\nd') === '"a,b""c\nd"', 'CSV escaping conforms to RFC-4180')

    const payload = { summary, datasetInsights: dsInsights, pcaInsights, tsneInsights, evaluationInsights: evInsights }
    const csv = buildResearchInsightsCsv(payload)
    assert(csv.includes('silhouette_score,Unavailable'), 'CSV preserves null silhouette as Unavailable')
    assert(!csv.includes('silhouette_score,0,'), 'CSV never turns null silhouette into 0')

    const jsonStr = buildResearchInsightsJson(payload)
    const parsed = JSON.parse(jsonStr) as Record<string, unknown>
    assert(parsed.module === 'Module 09 — Research Insights', 'JSON module title present')
    assert((parsed.evaluation_insights as { unsupervisedInternal: { silhouetteScore: unknown } }).unsupervisedInternal.silhouetteScore === null, 'JSON preserves null')

    const md = buildResearchInsightsMarkdown(payload)
    assert(md.includes('## 1. Observed Facts') && md.includes('## 4. Limitations and Unavailable Information'), 'Markdown headings present')
    assert(md.includes('| Unsupervised (Sensor Space) | Silhouette Score | Unavailable |'), 'Markdown preserves Unavailable')
  })

  console.log(`\nResearch Insights Unit Tests: ${passed} passed, ${failed} failed`)
  return { passed, failed }
}

const result = runAllResearchInsightsTests()
if (result.failed > 0) {
  throw new Error(`${result.failed} researchInsights unit test(s) failed.`)
}
