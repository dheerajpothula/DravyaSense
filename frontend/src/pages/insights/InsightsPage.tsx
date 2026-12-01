import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import type { UnifiedHistoryItem } from '../../api/history'
import {
  ApiError,
  type DatasetSummary,
  type EvaluationExperimentSummary,
  type EvaluationResult,
  type InsightsDatasetBundle,
  type PcaExperimentSummary,
  type PcaResult,
  type TsneExperimentSummary,
  type TsneResult,
  getEvaluationExperiment,
  getPcaExperiment,
  getTsneExperiment,
  listDatasets,
  listEvaluationExperiments,
  listHistoryExperiments,
  listPcaExperiments,
  listTsneExperiments,
  loadInsightsDatasetContext,
} from '../../api/insights'
import { MEASUREMENT_TYPE_LABELS, type MeasurementType } from '../../api/datasets'
import {
  CORRELATION_NON_CAUSAL_NOTE,
  type ExperimentComparisonReport,
  UNAVAILABLE_LABEL,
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
  formatMetric,
  interpretDatasetProfile,
} from '../../utils/researchInsights'
import {
  ContingencyHeatmapChart,
  CorrelationHeatmapChart,
  PcaLoadingsBarChart,
  PcaVarianceChart,
  TsneEmbeddingScatterChart,
} from './InsightsCharts'

/* ─────────────────────────────────────────────────────────────────
   Safe download helper (deferred URL revocation prevents aborted saves)
───────────────────────────────────────────────────────────────── */
function downloadTextFile(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.style.display = 'none'
  document.body.appendChild(link)
  try {
    link.click()
  } finally {
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}

function scalerDisplayLabel(scaler: string | null | undefined): string {
  switch (scaler) {
    case 'standard': return 'StandardScaler'
    case 'minmax':   return 'MinMaxScaler [0,1]'
    case 'robust':   return 'RobustScaler'
    case 'none':     return 'No Scaling'
    default:         return scaler || 'Processed'
  }
}

function measurementLabel(m: string | null | undefined): string {
  if (!m) return 'Unclassified'
  return MEASUREMENT_TYPE_LABELS[m as MeasurementType] ?? m
}

function formatUtcShort(iso: string | null | undefined): string {
  if (!iso) return UNAVAILABLE_LABEL
  const norm = iso.endsWith('Z') || iso.includes('+') ? iso : `${iso}Z`
  const dt = new Date(norm)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toLocaleString('en-US', {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC',
  }) + ' UTC'
}

type ComparisonType = 'pca' | 'tsne' | 'evaluation'

export default function InsightsPage() {
  const navigate = useNavigate()

  // ── A. Dataset & Processed Version State ────────────────────────
  const [datasets, setDatasets] = useState<DatasetSummary[]>([])
  const [datasetsLoading, setDatasetsLoading] = useState(true)
  const [datasetsError, setDatasetsError] = useState<string | null>(null)

  const [selectedRawId, setSelectedRawId] = useState<string>('')
  const [selectedProcessedId, setSelectedProcessedId] = useState<string>('')
  const [corrThreshold, setCorrThreshold] = useState<number>(0.85)

  const [contextBundle, setContextBundle] = useState<InsightsDatasetBundle | null>(null)
  const [bundleLoading, setBundleLoading] = useState(false)
  const [bundleError, setBundleError] = useState<string | null>(null)

  // ── Global Saved Experiments Inventory (for Sections C–F) ───────
  const [allPcaList, setAllPcaList] = useState<PcaExperimentSummary[]>([])
  const [allTsneList, setAllTsneList] = useState<TsneExperimentSummary[]>([])
  const [allEvalList, setAllEvalList] = useState<EvaluationExperimentSummary[]>([])
  const [historyMetaByRawId, setHistoryMetaByRawId] = useState<Map<string, UnifiedHistoryItem>>(new Map())

  // Selected experiments for current dataset's insights (C, D, E)
  const [selectedPcaId, setSelectedPcaId] = useState<string>('')
  const [selectedTsneId, setSelectedTsneId] = useState<string>('')
  const [selectedEvalId, setSelectedEvalId] = useState<string>('')

  const [pcaResult, setPcaResult] = useState<PcaResult | null>(null)
  const [pcaLoading, setPcaLoading] = useState(false)
  const [pcaError, setPcaError] = useState<string | null>(null)
  const [activePcIdx, setActivePcIdx] = useState<number>(0)

  const [tsneResult, setTsneResult] = useState<TsneResult | null>(null)
  const [tsneLoading, setTsneLoading] = useState(false)
  const [tsneError, setTsneError] = useState<string | null>(null)

  const [evalResult, setEvalResult] = useState<EvaluationResult | null>(null)
  const [evalLoading, setEvalLoading] = useState(false)
  const [evalError, setEvalError] = useState<string | null>(null)

  // ── F. Experiment Comparison State ──────────────────────────────
  const [compareType, setCompareType] = useState<ComparisonType>('pca')
  const [compareSelectedIds, setCompareSelectedIds] = useState<string[]>([])
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)
  const [comparisonReport, setComparisonReport] = useState<ExperimentComparisonReport | null>(null)

  // ── Initial Load (Datasets + Saved Experiment Lists) ────────────
  const loadInventories = useCallback(async () => {
    setDatasetsLoading(true)
    setDatasetsError(null)
    try {
      const [dsList, pcaList, tsneList, evalList, historyRes] = await Promise.all([
        listDatasets(),
        listPcaExperiments().catch(() => [] as PcaExperimentSummary[]),
        listTsneExperiments().catch(() => [] as TsneExperimentSummary[]),
        listEvaluationExperiments().catch(() => [] as EvaluationExperimentSummary[]),
        listHistoryExperiments({ page: 1, page_size: 100 }).catch(() => null),
      ])

      setDatasets(dsList)
      setAllPcaList(pcaList)
      setAllTsneList(tsneList)
      setAllEvalList(evalList)

      const map = new Map<string, UnifiedHistoryItem>()
      if (historyRes?.items) {
        for (const item of historyRes.items) {
          map.set(item.raw_id, item)
        }
      }
      setHistoryMetaByRawId(map)

      setSelectedRawId((prev) => {
        if (prev && dsList.some((d) => d.id === prev)) return prev
        const preferred =
          dsList.find((d) => d.measurement_type === 'electronic_tongue') ?? dsList[0]
        return preferred?.id ?? ''
      })
    } catch (err) {
      setDatasetsError(
        err instanceof ApiError ? err.message : 'Could not load datasets or experiment inventories.',
      )
    } finally {
      setDatasetsLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadInventories()
  }, [loadInventories])

  // ── Load Selected Raw/Processed Profile Bundle ──────────────────
  useEffect(() => {
    if (!selectedRawId) {
      setContextBundle(null)
      return
    }
    const ctrl = new AbortController()
    setBundleLoading(true)
    setBundleError(null)

    loadInsightsDatasetContext({
      datasetId:     selectedRawId,
      processedId:   selectedProcessedId || null,
      corrThreshold,
      signal:        ctrl.signal,
    })
      .then((bundle) => {
        setContextBundle(bundle)
        setBundleLoading(false)
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setBundleError(err instanceof ApiError ? err.message : 'Failed to load dataset profile.')
        setBundleLoading(false)
      })

    return () => ctrl.abort()
  }, [selectedRawId, selectedProcessedId, corrThreshold])

  // ── Scope Saved Experiments to Active Source Dataset ────────────
  const datasetHistoryIds = useMemo(() => {
    const rawSet = new Set<string>([selectedRawId])
    if (contextBundle?.processedVersions) {
      for (const p of contextBundle.processedVersions) rawSet.add(p.id)
    }
    return rawSet
  }, [selectedRawId, contextBundle])

  const scopedPcaList = useMemo(
    () => allPcaList.filter((e) => datasetHistoryIds.has(e.input_id)),
    [allPcaList, datasetHistoryIds],
  )
  const scopedTsneList = useMemo(
    () => allTsneList.filter((e) => datasetHistoryIds.has(e.input_id)),
    [allTsneList, datasetHistoryIds],
  )
  const scopedEvalList = useMemo(
    () => allEvalList.filter((e) => datasetHistoryIds.has(e.input_id)),
    [allEvalList, datasetHistoryIds],
  )

  useEffect(() => {
    setSelectedPcaId((prev) =>
      prev && scopedPcaList.some((e) => e.id === prev) ? prev : (scopedPcaList[0]?.id ?? ''),
    )
  }, [scopedPcaList])

  useEffect(() => {
    setSelectedTsneId((prev) =>
      prev && scopedTsneList.some((e) => e.id === prev) ? prev : (scopedTsneList[0]?.id ?? ''),
    )
  }, [scopedTsneList])

  useEffect(() => {
    setSelectedEvalId((prev) =>
      prev && scopedEvalList.some((e) => e.id === prev) ? prev : (scopedEvalList[0]?.id ?? ''),
    )
  }, [scopedEvalList])

  // ── Retrieve Stored PCA Experiment (Zero Recomputation) ─────────
  useEffect(() => {
    if (!selectedPcaId) {
      setPcaResult(null)
      setPcaError(null)
      return
    }
    let cancelled = false
    setPcaLoading(true)
    setPcaError(null)
    getPcaExperiment(selectedPcaId)
      .then((res) => {
        if (cancelled) return
        setPcaResult(res)
        setActivePcIdx(0)
        setPcaLoading(false)
      })
      .catch((err) => {
        if (cancelled) return
        setPcaError(err instanceof ApiError ? err.message : 'Could not retrieve PCA experiment.')
        setPcaLoading(false)
      })
    return () => { cancelled = true }
  }, [selectedPcaId])

  // ── Retrieve Stored t-SNE Experiment (Zero Recomputation) ───────
  useEffect(() => {
    if (!selectedTsneId) {
      setTsneResult(null)
      setTsneError(null)
      return
    }
    let cancelled = false
    setTsneLoading(true)
    setTsneError(null)
    getTsneExperiment(selectedTsneId)
      .then((res) => {
        if (cancelled) return
        setTsneResult(res)
        setTsneLoading(false)
      })
      .catch((err) => {
        if (cancelled) return
        setTsneError(err instanceof ApiError ? err.message : 'Could not retrieve t-SNE experiment.')
        setTsneLoading(false)
      })
    return () => { cancelled = true }
  }, [selectedTsneId])

  // ── Retrieve Stored Evaluation Experiment (Zero Recomputation) ──
  useEffect(() => {
    if (!selectedEvalId) {
      setEvalResult(null)
      setEvalError(null)
      return
    }
    let cancelled = false
    setEvalLoading(true)
    setEvalError(null)
    getEvaluationExperiment(selectedEvalId)
      .then((res) => {
        if (cancelled) return
        setEvalResult(res)
        setEvalLoading(false)
      })
      .catch((err) => {
        if (cancelled) return
        setEvalError(err instanceof ApiError ? err.message : 'Could not retrieve evaluation experiment.')
        setEvalLoading(false)
      })
    return () => { cancelled = true }
  }, [selectedEvalId])

  // ── Deterministic Derived Insights (Sections B–G) ───────────────
  const activeProfile = contextBundle?.processedProfile ?? contextBundle?.rawProfile ?? null
  const datasetInsights = useMemo(() => {
    if (!activeProfile || !contextBundle) return null
    return interpretDatasetProfile(activeProfile, {
      rawDataset:      contextBundle.datasetDetail,
      processedDetail: contextBundle.processedDetail,
    })
  }, [activeProfile, contextBundle])

  const pcaInsights = useMemo(
    () => (pcaResult ? analyzePcaInsights(pcaResult, 6) : null),
    [pcaResult],
  )
  const tsneInsights = useMemo(
    () => (tsneResult ? analyzeTsneInsights(tsneResult) : null),
    [tsneResult],
  )
  const evalInsights = useMemo(
    () => (evalResult ? analyzeEvaluationInsights(evalResult) : null),
    [evalResult],
  )

  // ── Comparison Candidate Handling (Section F) ───────────────────
  const compareCandidates = useMemo(() => {
    if (compareType === 'pca') {
      return allPcaList.map((e) => ({
        id:        e.id,
        label:     e.experiment_name || `PCA ${e.id.slice(0, 8)}`,
        dataset:   e.source_filename,
        inputType: e.input_type,
        meta:      `${e.n_samples}×${e.n_features} · ${e.n_components} PCs`,
      }))
    }
    if (compareType === 'tsne') {
      return allTsneList.map((e) => ({
        id:        e.id,
        label:     e.experiment_name || `t-SNE ${e.id.slice(0, 8)}`,
        dataset:   e.source_filename,
        inputType: e.input_type,
        meta:      `${e.n_samples}×${e.n_features} · p=${e.perplexity} · seed=${e.random_state}`,
      }))
    }
    return allEvalList.map((e) => ({
      id:        e.id,
      label:     e.experiment_name || `${e.algorithm.toUpperCase()} ${e.id.slice(0, 8)}`,
      dataset:   e.source_filename,
      inputType: e.input_type,
      meta:      `${e.n_samples}×${e.n_features} · ${e.algorithm} (${e.n_clusters_found} clusters)`,
    }))
  }, [compareType, allPcaList, allTsneList, allEvalList])

  // Clear compare selection when switching type or preselect up to 2 when available
  useEffect(() => {
    setCompareError(null)
    setComparisonReport(null)
    if (compareCandidates.length >= 2) {
      setCompareSelectedIds([compareCandidates[0].id, compareCandidates[1].id])
    } else {
      setCompareSelectedIds([])
    }
  }, [compareType, compareCandidates])

  useEffect(() => {
    const candidateIdSet = new Set(compareCandidates.map((c) => c.id))
    const validSelectedIds = compareSelectedIds.filter((id) => candidateIdSet.has(id))
    if (validSelectedIds.length !== compareSelectedIds.length) {
      return
    }
    if (validSelectedIds.length < 2) {
      setComparisonReport(null)
      setCompareError(null)
      return
    }
    let cancelled = false
    setCompareLoading(true)
    setCompareError(null)

    const resolveDatasetId = (rawId: string) => historyMetaByRawId.get(rawId)?.dataset_id ?? null

    if (compareType === 'pca') {
      Promise.all(validSelectedIds.map((id) => getPcaExperiment(id)))
        .then((results) => {
          if (cancelled) return
          const rep = comparePcaExperiments(
            results.map((result) => ({
              result,
              sourceDatasetId: resolveDatasetId(result.experiment_id ?? result.input_id),
            })),
          )
          setComparisonReport(rep)
          setCompareLoading(false)
        })
        .catch((err) => {
          if (cancelled) return
          setCompareError(err instanceof ApiError ? err.message : 'Failed to load PCA experiments for comparison.')
          setCompareLoading(false)
        })
    } else if (compareType === 'tsne') {
      Promise.all(validSelectedIds.map((id) => getTsneExperiment(id)))
        .then((results) => {
          if (cancelled) return
          const rep = compareTsneExperiments(
            results.map((result) => ({
              result,
              sourceDatasetId: resolveDatasetId(result.experiment_id ?? result.input_id),
            })),
          )
          setComparisonReport(rep)
          setCompareLoading(false)
        })
        .catch((err) => {
          if (cancelled) return
          setCompareError(err instanceof ApiError ? err.message : 'Failed to load t-SNE experiments for comparison.')
          setCompareLoading(false)
        })
    } else {
      Promise.all(validSelectedIds.map((id) => getEvaluationExperiment(id)))
        .then((results) => {
          if (cancelled) return
          const rep = compareEvaluationExperiments(
            results.map((result) => ({
              result,
              sourceDatasetId: result.source_dataset_id ?? resolveDatasetId(result.experiment_id ?? result.input_id),
            })),
          )
          setComparisonReport(rep)
          setCompareLoading(false)
        })
        .catch((err) => {
          if (cancelled) return
          setCompareError(err instanceof ApiError ? err.message : 'Failed to load Evaluation experiments for comparison.')
          setCompareLoading(false)
        })
    }

    return () => { cancelled = true }
  }, [compareType, compareSelectedIds, compareCandidates, historyMetaByRawId])

  const toggleCompareSelection = (id: string) => {
    setCompareSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    )
  }

  // ── G. Deterministic 4-Section Research Summary ─────────────────
  const structuredSummary = useMemo(
    () =>
      buildStructuredResearchSummary({
        datasetInsights,
        pcaInsights,
        tsneInsights,
        evaluationInsights: evalInsights,
        comparisonReports:  comparisonReport ? [comparisonReport] : [],
      }),
    [datasetInsights, pcaInsights, tsneInsights, evalInsights, comparisonReport],
  )

  // ── H. Export Actions ───────────────────────────────────────────
  const exportPayload = useMemo(
    () => ({
      summary:            structuredSummary,
      datasetInsights,
      pcaInsights,
      tsneInsights,
      evaluationInsights: evalInsights,
      comparisons:        comparisonReport ? [comparisonReport] : [],
    }),
    [structuredSummary, datasetInsights, pcaInsights, tsneInsights, evalInsights, comparisonReport],
  )

  const exportStem = (contextBundle?.datasetDetail.original_filename ?? 'dravyasense').replace(
    /\.(csv|xlsx|xls)$/i,
    '',
  )

  const handleExportJson = () => {
    downloadTextFile(
      `research_insights_${exportStem}.json`,
      buildResearchInsightsJson(exportPayload),
      'application/json;charset=utf-8;',
    )
  }

  const handleExportCsv = () => {
    downloadTextFile(
      `research_insights_${exportStem}.csv`,
      buildResearchInsightsCsv(exportPayload),
      'text/csv;charset=utf-8;',
    )
  }

  const handleExportMarkdown = () => {
    downloadTextFile(
      `research_insights_${exportStem}.md`,
      buildResearchInsightsMarkdown(exportPayload),
      'text/markdown;charset=utf-8;',
    )
  }

  /* ═══════════════════════════════════════════════════════════════
     Render
  ═══════════════════════════════════════════════════════════════ */
  return (
    <div className="flex flex-col gap-8">

      {/* ── Page Header & Research Exports (Section H) ───────────── */}
      <div className="pb-6 border-b border-surface-border flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow mb-3">
            <span className="w-5 h-px bg-text-muted inline-block" />
            Module 09
          </p>
          <h1 className="font-serif text-display-sm text-text-primary mb-2 leading-tight">
            Research Insights
          </h1>
          <p className="text-text-secondary text-sm leading-relaxed max-w-2xl">
            Synthesize full-dataset sensor diagnostics, preprocessing provenance, stored PCA/t-SNE embeddings,
            unsupervised separation metrics, and structured research summaries without recomputing experiments.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void loadInventories()}
            disabled={datasetsLoading || bundleLoading}
            className="px-3 py-1.5 text-xs font-medium border border-surface-border bg-brand-white
                       text-text-primary rounded-sm hover:border-forest-900/40 disabled:opacity-50"
          >
            Refresh
          </button>
          <button
            type="button"
            onClick={handleExportJson}
            disabled={!contextBundle}
            className="px-3 py-1.5 text-xs font-medium border border-surface-border bg-brand-white
                       text-text-primary rounded-sm hover:border-forest-900/40 disabled:opacity-40"
          >
            Export JSON
          </button>
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={!contextBundle}
            className="px-3 py-1.5 text-xs font-medium border border-surface-border bg-brand-white
                       text-text-primary rounded-sm hover:border-forest-900/40 disabled:opacity-40"
          >
            Export CSV
          </button>
          <button
            type="button"
            onClick={handleExportMarkdown}
            disabled={!contextBundle}
            className="px-3 py-1.5 text-xs font-medium bg-forest-900 text-brand-white
                       rounded-sm hover:bg-forest-800 disabled:opacity-40"
          >
            Export Markdown
          </button>
        </div>
      </div>

      {/* ── Scientific Scope Notice ──────────────────────────────── */}
      <div className="px-4 py-3 bg-surface-overlay border border-surface-border rounded-sm text-xs text-text-secondary leading-relaxed">
        <span className="font-medium text-text-primary">Scientific Boundaries: </span>
        All statistics, correlations, embeddings, and clustering metrics reflect stored datasets and saved exploratory experiments.
        Sample IDs and category labels never enter sensor features or correlation matrices, and metrics do not represent supervised
        classification accuracy, botanical authenticity, or medicinal efficacy.
      </div>

      {/* ── Initial Load / Error / Empty Dataset States ──────────── */}
      {datasetsLoading && (
        <div className="border border-surface-border bg-brand-white p-8 flex items-center justify-center gap-3">
          <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
          <p className="text-sm text-text-secondary">Loading datasets and saved experiment inventories…</p>
        </div>
      )}

      {datasetsError && (
        <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-sm text-xs text-red-700">
          {datasetsError}
        </div>
      )}

      {!datasetsLoading && !datasetsError && datasets.length === 0 && (
        <div className="border border-surface-border bg-brand-white p-10 text-center">
          <p className="text-sm font-medium text-text-primary mb-1">No datasets uploaded</p>
          <p className="text-xs text-text-muted mb-4">
            Upload a dataset in Module 01 (Dataset Management) to inspect Research Insights.
          </p>
          <button
            type="button"
            onClick={() => navigate('/dashboard/datasets')}
            className="px-3.5 py-2 text-xs font-medium bg-forest-900 text-brand-white rounded-sm hover:bg-forest-800"
          >
            Go to Dataset Management
          </button>
        </div>
      )}

      {/* ═══════════════════════════════════════════════════════════
          A. Dataset Selection & Overview
      ═══════════════════════════════════════════════════════════ */}
      {!datasetsLoading && datasets.length > 0 && (
        <>
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-serif text-base text-text-primary">A. Dataset Selection &amp; Overview</h2>
                <p className="text-[11px] text-text-muted mt-0.5">
                  Select a raw source dataset and optionally inspect a saved Preprocessing Studio version alongside it.
                </p>
              </div>
              {activeProfile && (
                <span
                  className={[
                    'px-2 py-0.5 text-[11px] font-mono border rounded-sm',
                    activeProfile.metadata.input_type === 'processed_dataset'
                      ? 'bg-sky-50 text-sky-900 border-sky-200'
                      : 'bg-surface-overlay text-text-secondary border-surface-border',
                  ].join(' ')}
                >
                  Active View: {activeProfile.metadata.input_type === 'processed_dataset' ? 'Processed Dataset' : 'Raw Dataset'}
                </span>
              )}
            </div>

            <div className="p-5 flex flex-col gap-5">
              <div className="grid md:grid-cols-3 gap-4">
                <div>
                  <label className="text-[10px] font-medium uppercase tracking-[0.12em] text-text-muted block mb-1.5">
                    Raw Source Dataset
                  </label>
                  <select
                    aria-label="Raw Source Dataset"
                    value={selectedRawId}
                    onChange={(e) => {
                      setSelectedRawId(e.target.value)
                      setSelectedProcessedId('')
                    }}
                    className="w-full text-xs border border-surface-border bg-brand-white text-text-primary
                               rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40"
                  >
                    {datasets.map((ds) => (
                      <option key={ds.id} value={ds.id}>
                        {ds.original_filename} ({ds.row_count}×{ds.sensor_column_count})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-[10px] font-medium uppercase tracking-[0.12em] text-text-muted block mb-1.5">
                    Processed Dataset Comparison
                  </label>
                  <select
                    aria-label="Processed Dataset Comparison"
                    value={selectedProcessedId}
                    onChange={(e) => setSelectedProcessedId(e.target.value)}
                    disabled={!contextBundle || contextBundle.processedVersions.length === 0}
                    className="w-full text-xs border border-surface-border bg-brand-white text-text-primary
                               rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 disabled:opacity-60"
                  >
                    <option value="">Raw Dataset Only (No Processed Overlay)</option>
                    {contextBundle?.processedVersions.map((p) => (
                      <option key={p.id} value={p.id}>
                        {scalerDisplayLabel(p.scaler_type)} · {p.row_count}×{p.sensor_column_count} · {formatUtcShort(p.created_at)}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-[10px] font-medium uppercase tracking-[0.12em] text-text-muted block mb-1.5">
                    Correlation Threshold (|r|)
                  </label>
                  <select
                    aria-label="Correlation Threshold"
                    value={String(corrThreshold)}
                    onChange={(e) => setCorrThreshold(Number(e.target.value))}
                    className="w-full text-xs border border-surface-border bg-brand-white text-text-primary
                               rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40"
                  >
                    {[0.7, 0.8, 0.85, 0.9, 0.95].map((thr) => (
                      <option key={thr} value={String(thr)}>
                        |r| ≥ {thr.toFixed(2)}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {bundleLoading && (
                <div className="py-6 flex items-center gap-2 text-xs text-text-muted">
                  <SpinnerIcon className="w-4 h-4 animate-spin" />
                  Computing full-dataset sensor &amp; correlation profile…
                </div>
              )}

              {bundleError && (
                <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-sm text-xs text-red-700">
                  {bundleError}
                </div>
              )}

              {!bundleLoading && contextBundle && activeProfile && datasetInsights && (
                <div className="grid lg:grid-cols-2 gap-4">
                  {/* Raw Provenance Card */}
                  <div className="border border-surface-border rounded-sm p-4 bg-surface-overlay/25">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-[10px] uppercase tracking-[0.12em] font-medium text-text-muted">
                        Raw Dataset Baseline
                      </span>
                      <span className="px-2 py-0.5 text-[10px] font-mono bg-brand-white border border-surface-border rounded-sm">
                        raw_dataset
                      </span>
                    </div>
                    <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                      <InfoRow label="Dataset Name" value={contextBundle.rawProfile.metadata.dataset_name} mono />
                      <InfoRow label="Measurement Type" value={measurementLabel(contextBundle.rawProfile.metadata.measurement_type)} />
                      <InfoRow label="Samples" value={String(contextBundle.rawProfile.metadata.sample_count)} mono />
                      <InfoRow label="Sensor Features" value={String(contextBundle.rawProfile.metadata.sensor_feature_count)} mono />
                      <InfoRow
                        label="Category Column"
                        value={
                          contextBundle.rawProfile.metadata.category_column
                            ? `${contextBundle.rawProfile.metadata.category_column} (${Object.entries(contextBundle.rawProfile.metadata.category_counts).map(([k, v]) => `${k}:${v}`).join(', ')})`
                            : 'None assigned'
                        }
                      />
                      <InfoRow
                        label="Quality Flags"
                        value={`NaN ${contextBundle.rawProfile.quality.total_missing} · Inf ${contextBundle.rawProfile.quality.total_invalid} · Dup rows ${contextBundle.rawProfile.quality.duplicate_rows}`}
                        mono
                      />
                    </dl>
                    {contextBundle.rawProfile.metadata.source_attribution && (
                      <p className="mt-3 pt-2 border-t border-surface-border text-[11px] text-text-muted">
                        Source: {contextBundle.rawProfile.metadata.source_attribution}
                      </p>
                    )}
                  </div>

                  {/* Processed Comparison Card */}
                  <div className="border border-surface-border rounded-sm p-4 bg-brand-white">
                    <div className="flex items-center justify-between mb-3">
                      <span className="text-[10px] uppercase tracking-[0.12em] font-medium text-text-muted">
                        Preprocessing &amp; Processed Version
                      </span>
                      <span
                        className={[
                          'px-2 py-0.5 text-[10px] font-mono border rounded-sm',
                          contextBundle.processedProfile
                            ? 'bg-sky-50 text-sky-900 border-sky-200'
                            : 'bg-surface-overlay text-text-muted border-surface-border',
                        ].join(' ')}
                      >
                        {contextBundle.processedProfile ? 'processed_dataset' : 'Not selected'}
                      </span>
                    </div>

                    {contextBundle.processedProfile && contextBundle.processedDetail && datasetInsights.preprocessing ? (
                      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                        <InfoRow label="Scaler Method" value={scalerDisplayLabel(datasetInsights.preprocessing.scalerType)} />
                        <InfoRow label="Processed Samples" value={String(datasetInsights.preprocessing.processedSampleCount ?? 'Unavailable')} mono />
                        <InfoRow
                          label="Sample Retention"
                          value={
                            datasetInsights.preprocessing.sampleRetentionPct !== null
                              ? `${formatMetric(datasetInsights.preprocessing.sampleRetentionPct, 1)}%`
                              : UNAVAILABLE_LABEL
                          }
                          mono
                        />
                        <InfoRow label="Selected Sensors" value={String(datasetInsights.preprocessing.selectedFeatureCount)} mono />
                        <InfoRow
                          label="Processed Quality"
                          value={`NaN ${contextBundle.processedProfile.quality.total_missing} · Inf ${contextBundle.processedProfile.quality.total_invalid}`}
                          mono
                        />
                        <InfoRow label="sklearn Version" value={contextBundle.processedDetail.sklearn_version} mono />
                        <div className="col-span-2 mt-1">
                          <dt className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Pipeline Summary</dt>
                          <dd className="text-xs text-text-primary mt-0.5">
                            {datasetInsights.preprocessing.preprocessingSummary ?? 'Recorded preprocessed dataset'}
                          </dd>
                        </div>
                      </dl>
                    ) : (
                      <p className="text-xs text-text-muted leading-relaxed">
                        {contextBundle.processedVersions.length > 0
                          ? `${contextBundle.processedVersions.length} processed version(s) exist for this dataset. Select one above to inspect post-preprocessing statistics and correlations separately from raw measurements.`
                          : 'No saved processed versions exist for this source dataset yet.'}
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* ═════════════════════════════════════════════════════════
              B. Sensor Diagnostics
          ═════════════════════════════════════════════════════════ */}
          {!bundleLoading && activeProfile && datasetInsights && (
            <section className="border border-surface-border bg-brand-white">
              <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-serif text-base text-text-primary">
                    B. Sensor Diagnostics ({activeProfile.metadata.input_type === 'processed_dataset' ? 'Processed Measurements' : 'Raw Measurements'})
                  </h2>
                  <p className="text-[11px] text-text-muted mt-0.5">
                    {datasetInsights.metadataExcludedNote} Standard deviation convention: {activeProfile.std_convention}.
                  </p>
                </div>
                <span className="text-[11px] font-mono text-text-muted">
                  n = {activeProfile.metadata.sample_count} samples
                </span>
              </div>

              <div className="p-5 flex flex-col gap-6">
                {/* Constant / Quality Warnings */}
                {(datasetInsights.zeroVarianceChannels.length > 0 ||
                  datasetInsights.nearConstantChannels.length > 0 ||
                  datasetInsights.warnings.length > 0) && (
                  <div className="px-4 py-3 bg-amber-50 border border-amber-200 rounded-sm text-xs text-amber-900 flex flex-col gap-1">
                    {datasetInsights.zeroVarianceChannels.length > 0 && (
                      <p>
                        <span className="font-semibold">Zero-variance channels: </span>
                        {datasetInsights.zeroVarianceChannels.join(', ')}
                      </p>
                    )}
                    {datasetInsights.nearConstantChannels.length > 0 && (
                      <p>
                        <span className="font-semibold">Near-constant channels: </span>
                        {datasetInsights.nearConstantChannels.join(', ')}
                      </p>
                    )}
                    {datasetInsights.warnings.map((w, idx) => (
                      <p key={idx}>{w}</p>
                    ))}
                  </div>
                )}

                {/* Sensor Variability Ranked Table */}
                <div className="overflow-x-auto border border-surface-border rounded-sm">
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="bg-surface-overlay/40 border-b border-surface-border text-left">
                        <th className="px-3 py-2 font-medium text-text-muted">Rank</th>
                        <th className="px-3 py-2 font-medium text-text-muted">Sensor</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">Valid</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">Miss/Inv</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">Mean</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">SD</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">Range</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">IQR</th>
                        <th className="px-3 py-2 font-medium text-text-muted text-right">CV</th>
                        <th className="px-3 py-2 font-medium text-text-muted">Flag</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-surface-border">
                      {datasetInsights.rankedVariability.map((s) => (
                        <tr key={s.column} className="hover:bg-surface-overlay/20">
                          <td className="px-3 py-2 font-mono text-text-muted">#{s.rank}</td>
                          <td className="px-3 py-2 font-mono font-medium text-text-primary">
                            {s.column}
                            {s.unit && <span className="ml-1 text-[10px] text-text-muted">({s.unit})</span>}
                          </td>
                          <td className="px-3 py-2 text-right font-mono">{s.validCount}</td>
                          <td className="px-3 py-2 text-right font-mono text-text-muted">
                            {s.missingCount}/{s.invalidCount}
                          </td>
                          <td className="px-3 py-2 text-right font-mono">{formatMetric(s.mean, 4)}</td>
                          <td className="px-3 py-2 text-right font-mono">{formatMetric(s.std, 4)}</td>
                          <td className="px-3 py-2 text-right font-mono">{formatMetric(s.range, 4)}</td>
                          <td className="px-3 py-2 text-right font-mono">{formatMetric(s.iqr, 4)}</td>
                          <td className="px-3 py-2 text-right font-mono">{formatMetric(s.cv, 4)}</td>
                          <td className="px-3 py-2">
                            {s.isZeroVariance ? (
                              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-amber-50 text-amber-800 border border-amber-200 rounded-sm">
                                Zero-Variance
                              </span>
                            ) : s.isNearConstant ? (
                              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-amber-50 text-amber-800 border border-amber-200 rounded-sm">
                                Near-Constant
                              </span>
                            ) : s.validCount === 0 ? (
                              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-red-50 text-red-700 border border-red-200 rounded-sm">
                                No Valid Data
                              </span>
                            ) : (
                              <span className="text-[10px] text-text-muted">Normal</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Correlation Heatmap + High-Correlation Pairs */}
                <div className="grid lg:grid-cols-5 gap-6 items-start">
                  <div className="lg:col-span-3 border border-surface-border rounded-sm p-3 bg-brand-white">
                    <p className="text-xs font-medium text-text-primary mb-1">
                      Pairwise Sensor Pearson Correlation Matrix (Full Dataset)
                    </p>
                    <CorrelationHeatmapChart correlations={activeProfile.correlations} />
                  </div>

                  <div className="lg:col-span-2 flex flex-col gap-3">
                    <div className="px-3.5 py-2.5 bg-surface-overlay/50 border border-surface-border rounded-sm text-xs text-text-secondary leading-relaxed">
                      <span className="font-medium text-text-primary">Linear Association Note: </span>
                      {CORRELATION_NON_CAUSAL_NOTE}
                    </div>

                    <div className="border border-surface-border rounded-sm overflow-hidden">
                      <div className="px-4 py-2.5 bg-surface-overlay/40 border-b border-surface-border flex items-center justify-between">
                        <span className="text-xs font-medium text-text-primary">
                          High-Correlation Pairs (|r| ≥ {activeProfile.correlations.threshold.toFixed(2)})
                        </span>
                        <span className="font-mono text-[11px] text-text-muted">
                          {datasetInsights.highCorrelationPairs.length} pair(s)
                        </span>
                      </div>

                      {datasetInsights.highCorrelationPairs.length === 0 ? (
                        <p className="p-4 text-xs text-text-muted">
                          No sensor pairs meet |r| ≥ {activeProfile.correlations.threshold.toFixed(2)} in this dataset.
                        </p>
                      ) : (
                        <div className="max-h-72 overflow-y-auto divide-y divide-surface-border">
                          {datasetInsights.highCorrelationPairs.map((p) => (
                            <div key={`${p.sensorA}-${p.sensorB}`} className="px-4 py-2.5 text-xs flex items-center justify-between gap-2">
                              <div>
                                <p className="font-mono font-medium text-text-primary">
                                  {p.sensorA} ↔ {p.sensorB}
                                </p>
                                <p className="text-[11px] text-text-muted">
                                  {p.direction} {p.strengthLabel} · n = {p.observationCount}
                                </p>
                              </div>
                              <span
                                className={[
                                  'font-mono font-semibold px-2 py-0.5 rounded-sm border',
                                  p.direction === 'positive'
                                    ? 'bg-forest-900/[0.08] text-forest-900 border-forest-900/20'
                                    : 'bg-[#C25E3A]/10 text-[#8B3D1E] border-[#C25E3A]/25',
                                ].join(' ')}
                              >
                                r = {formatMetric(p.correlation, 4)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* ═════════════════════════════════════════════════════════
              C. PCA Insights (Saved Experiments Only)
          ═════════════════════════════════════════════════════════ */}
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-serif text-base text-text-primary">C. PCA Insights (Stored Experiments)</h2>
                <p className="text-[11px] text-text-muted mt-0.5">
                  Reads persisted PCA variance ratios and eigenvector loadings without recomputing PCA.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Select Saved PCA Experiment"
                  value={selectedPcaId}
                  onChange={(e) => setSelectedPcaId(e.target.value)}
                  disabled={scopedPcaList.length === 0}
                  className="text-xs border border-surface-border bg-brand-white text-text-primary rounded-sm px-3 py-1.5"
                >
                  {scopedPcaList.length === 0 ? (
                    <option value="">No saved PCA experiments for this dataset</option>
                  ) : (
                    scopedPcaList.map((e) => (
                      <option key={e.id} value={e.id}>
                        {(e.experiment_name || `PCA ${e.id.slice(0, 8)}`)} ({e.input_type === 'processed_dataset' ? 'Processed' : 'Raw'} · {e.n_components} PCs)
                      </option>
                    ))
                  )}
                </select>
                {pcaResult?.experiment_id && (
                  <button
                    type="button"
                    onClick={() => navigate(`/dashboard/pca?experiment=${encodeURIComponent(pcaResult.experiment_id!)}`)}
                    className="px-2.5 py-1.5 text-xs font-medium border border-surface-border rounded-sm hover:border-forest-900/40"
                  >
                    Open in Module 04
                  </button>
                )}
              </div>
            </div>

            <div className="p-5">
              {pcaLoading && (
                <div className="py-6 flex items-center gap-2 text-xs text-text-muted">
                  <SpinnerIcon className="w-4 h-4 animate-spin" /> Loading stored PCA experiment…
                </div>
              )}
              {pcaError && <p className="text-xs text-red-700">{pcaError}</p>}
              {!pcaLoading && !pcaError && !pcaResult && (
                <div className="p-6 text-center bg-surface-overlay/25 border border-surface-border rounded-sm">
                  <p className="text-xs text-text-muted mb-3">
                    No saved PCA experiment found for this dataset.
                  </p>
                  <button
                    type="button"
                    onClick={() => navigate('/dashboard/pca')}
                    className="px-3 py-1.5 text-xs font-medium bg-forest-900 text-brand-white rounded-sm"
                  >
                    Run &amp; Save in Module 04
                  </button>
                </div>
              )}

              {!pcaLoading && pcaResult && pcaInsights && (
                <div className="flex flex-col gap-5">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    <StatTile label="Cumulative Variance" value={pcaInsights.totalVariancePct} />
                    <StatTile label="Components / Features" value={`${pcaInsights.nComponents} / ${pcaInsights.nFeatures}`} mono />
                    <StatTile label="Input Provenance" value={`${pcaInsights.inputType === 'processed_dataset' ? 'Processed' : 'Raw'} (${pcaInsights.nSamples} rows)`} />
                    <StatTile label="PCs for ≥90% Var" value={pcaInsights.componentsToReach90 !== null ? `${pcaInsights.componentsToReach90} PCs` : 'Not reached'} />
                  </div>

                  <p className="text-xs text-text-secondary bg-surface-overlay/40 border border-surface-border px-4 py-2.5 rounded-sm">
                    {pcaInsights.factualSummary}
                  </p>

                  <div className="grid lg:grid-cols-2 gap-5">
                    <div className="border border-surface-border rounded-sm p-3">
                      <p className="text-xs font-medium text-text-primary mb-1">Explained &amp; Cumulative Variance</p>
                      <PcaVarianceChart pca={pcaResult} />
                    </div>
                    <div className="border border-surface-border rounded-sm p-3">
                      <div className="flex items-center justify-between mb-1">
                        <p className="text-xs font-medium text-text-primary">Sensor Loadings Ranked by |Weight|</p>
                        <select
                          aria-label="Inspect Principal Component Loadings"
                          value={activePcIdx}
                          onChange={(e) => setActivePcIdx(Number(e.target.value))}
                          className="text-xs border border-surface-border rounded-sm px-2 py-1"
                        >
                          {pcaInsights.components.map((c, idx) => (
                            <option key={c.componentLabel} value={idx}>
                              {c.componentLabel} ({c.explainedPctText})
                            </option>
                          ))}
                        </select>
                      </div>
                      <PcaLoadingsBarChart pca={pcaResult} componentIndex={activePcIdx} />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* ═════════════════════════════════════════════════════════
              D. t-SNE Insights (Stored Embeddings Only)
          ═════════════════════════════════════════════════════════ */}
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-serif text-base text-text-primary">D. t-SNE Insights (Stored Embeddings)</h2>
                <p className="text-[11px] text-text-muted mt-0.5">
                  Displays persisted t-SNE coordinates, sample alignment, and local-neighborhood scope without recomputing t-SNE.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Select Saved t-SNE Experiment"
                  value={selectedTsneId}
                  onChange={(e) => setSelectedTsneId(e.target.value)}
                  disabled={scopedTsneList.length === 0}
                  className="text-xs border border-surface-border bg-brand-white text-text-primary rounded-sm px-3 py-1.5"
                >
                  {scopedTsneList.length === 0 ? (
                    <option value="">No saved t-SNE experiments for this dataset</option>
                  ) : (
                    scopedTsneList.map((e) => (
                      <option key={e.id} value={e.id}>
                        {(e.experiment_name || `t-SNE ${e.id.slice(0, 8)}`)} ({e.n_components}D · p={e.perplexity} · seed={e.random_state})
                      </option>
                    ))
                  )}
                </select>
                {tsneResult?.experiment_id && (
                  <button
                    type="button"
                    onClick={() => navigate(`/dashboard/tsne?experiment=${encodeURIComponent(tsneResult.experiment_id!)}`)}
                    className="px-2.5 py-1.5 text-xs font-medium border border-surface-border rounded-sm hover:border-forest-900/40"
                  >
                    Open in Module 05
                  </button>
                )}
              </div>
            </div>

            <div className="p-5">
              {tsneLoading && (
                <div className="py-6 flex items-center gap-2 text-xs text-text-muted">
                  <SpinnerIcon className="w-4 h-4 animate-spin" /> Loading stored t-SNE embedding…
                </div>
              )}
              {tsneError && <p className="text-xs text-red-700">{tsneError}</p>}
              {!tsneLoading && !tsneError && !tsneResult && (
                <div className="p-6 text-center bg-surface-overlay/25 border border-surface-border rounded-sm">
                  <p className="text-xs text-text-muted mb-3">
                    No saved t-SNE experiment found for this dataset.
                  </p>
                  <button
                    type="button"
                    onClick={() => navigate('/dashboard/tsne')}
                    className="px-3 py-1.5 text-xs font-medium bg-forest-900 text-brand-white rounded-sm"
                  >
                    Run &amp; Save in Module 05
                  </button>
                </div>
              )}

              {!tsneLoading && tsneResult && tsneInsights && (
                <div className="flex flex-col gap-4">
                  <div className="px-4 py-3 bg-amber-50 border border-amber-200 rounded-sm text-xs text-amber-900 leading-relaxed">
                    <span className="font-semibold">Interpretation Safeguard: </span>
                    {tsneInsights.disclaimer}
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    <StatTile label="Dimensions / Perplexity" value={`${tsneInsights.nComponents}D · p=${tsneInsights.hyperparameters.perplexity}`} mono />
                    <StatTile label="Resolved Learning Rate" value={formatMetric(tsneInsights.hyperparameters.learningRate, 1)} mono />
                    <StatTile label="Iterations / Seed" value={`${tsneInsights.hyperparameters.maxIter} · seed ${tsneInsights.hyperparameters.randomState}`} mono />
                    <StatTile label="Sample Alignment" value={tsneInsights.alignmentValid ? `${tsneInsights.alignedCount} aligned` : 'Mismatch'} />
                  </div>

                  <div className="border border-surface-border rounded-sm p-3">
                    <TsneEmbeddingScatterChart tsne={tsneResult} />
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* ═════════════════════════════════════════════════════════
              E. Category Separation & Clustering Evaluation Insights
          ═════════════════════════════════════════════════════════ */}
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-serif text-base text-text-primary">E. Evaluation Insights (Stored Clustering Runs)</h2>
                <p className="text-[11px] text-text-muted mt-0.5">
                  Separates unsupervised sensor-space cluster validity from label-assisted post-hoc category agreement.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Select Saved Evaluation Experiment"
                  value={selectedEvalId}
                  onChange={(e) => setSelectedEvalId(e.target.value)}
                  disabled={scopedEvalList.length === 0}
                  className="text-xs border border-surface-border bg-brand-white text-text-primary rounded-sm px-3 py-1.5"
                >
                  {scopedEvalList.length === 0 ? (
                    <option value="">No saved evaluation experiments for this dataset</option>
                  ) : (
                    scopedEvalList.map((e) => (
                      <option key={e.id} value={e.id}>
                        {(e.experiment_name || `${e.algorithm.toUpperCase()} ${e.id.slice(0, 8)}`)} ({e.n_clusters_found} clusters)
                      </option>
                    ))
                  )}
                </select>
                {evalResult?.experiment_id && (
                  <button
                    type="button"
                    onClick={() => navigate(`/dashboard/evaluation?experiment=${encodeURIComponent(evalResult.experiment_id!)}`)}
                    className="px-2.5 py-1.5 text-xs font-medium border border-surface-border rounded-sm hover:border-forest-900/40"
                  >
                    Open in Module 07
                  </button>
                )}
              </div>
            </div>

            <div className="p-5">
              {evalLoading && (
                <div className="py-6 flex items-center gap-2 text-xs text-text-muted">
                  <SpinnerIcon className="w-4 h-4 animate-spin" /> Loading stored evaluation results…
                </div>
              )}
              {evalError && <p className="text-xs text-red-700">{evalError}</p>}
              {!evalLoading && !evalError && !evalResult && (
                <div className="p-6 text-center bg-surface-overlay/25 border border-surface-border rounded-sm">
                  <p className="text-xs text-text-muted mb-3">
                    No saved Category Separation evaluation found for this dataset.
                  </p>
                  <button
                    type="button"
                    onClick={() => navigate('/dashboard/evaluation')}
                    className="px-3 py-1.5 text-xs font-medium bg-forest-900 text-brand-white rounded-sm"
                  >
                    Run &amp; Save in Module 07
                  </button>
                </div>
              )}

              {!evalLoading && evalResult && evalInsights && (
                <div className="flex flex-col gap-5">
                  <div className="px-4 py-2.5 bg-surface-overlay/40 border border-surface-border rounded-sm text-xs text-text-secondary">
                    <span className="font-medium text-text-primary">Scope Notice: </span>
                    {evalInsights.interpretiveBoundaryNote}
                  </div>

                  <div className="grid lg:grid-cols-2 gap-5">
                    {/* Internal Metrics */}
                    <div className="border border-surface-border rounded-sm p-4">
                      <div className="flex items-center justify-between mb-3">
                        <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-forest-900">
                          Internal Metrics (Sensor Feature Space)
                        </h3>
                        <span className="px-2 py-0.5 text-[10px] font-mono bg-forest-900/[0.08] text-forest-900 rounded-sm">
                          Unsupervised
                        </span>
                      </div>
                      <dl className="grid grid-cols-2 gap-3 text-xs">
                        <InfoRow label="Algorithm" value={evalInsights.algorithm.toUpperCase()} mono />
                        <InfoRow label="Clusters Found" value={`${evalInsights.unsupervisedInternal.nClustersFound} (Noise: ${evalInsights.unsupervisedInternal.nNoiseSamples})`} mono />
                        <InfoRow label="Silhouette Score" value={evalInsights.unsupervisedInternal.silhouetteText} mono />
                        <InfoRow label="Davies–Bouldin Index" value={evalInsights.unsupervisedInternal.daviesBouldinText} mono />
                        <InfoRow label="Calinski–Harabasz" value={evalInsights.unsupervisedInternal.calinskiHarabaszText} mono />
                        <InfoRow label="Evaluated Samples" value={String(evalInsights.unsupervisedInternal.evaluatedSampleCount)} mono />
                      </dl>
                      {evalInsights.unsupervisedInternal.note && (
                        <p className="mt-3 pt-2 border-t border-surface-border text-[11px] text-text-muted">
                          {evalInsights.unsupervisedInternal.note}
                        </p>
                      )}
                    </div>

                    {/* Label-Assisted Post-Hoc Metrics */}
                    <div className="border border-surface-border rounded-sm p-4">
                      <div className="flex items-center justify-between mb-3">
                        <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#8B3D1E]">
                          Label-Assisted Post-Hoc Metrics
                        </h3>
                        <span className="px-2 py-0.5 text-[10px] font-mono bg-amber-50 text-amber-800 border border-amber-200 rounded-sm">
                          Post-Hoc Only (Not Accuracy)
                        </span>
                      </div>
                      <dl className="grid grid-cols-2 gap-3 text-xs">
                        <InfoRow label="Category Column" value={evalInsights.labelAssistedPostHoc.categoryColumn ?? UNAVAILABLE_LABEL} />
                        <InfoRow label="Category Silhouette" value={evalInsights.labelAssistedPostHoc.categorySilhouetteText} mono />
                        <InfoRow label="Adjusted Rand Index (ARI)" value={evalInsights.labelAssistedPostHoc.ariText} mono />
                        <InfoRow label="Normalized Mutual Info" value={evalInsights.labelAssistedPostHoc.nmiText} mono />
                        <InfoRow label="Homogeneity" value={evalInsights.labelAssistedPostHoc.homogeneityText} mono />
                        <InfoRow label="Completeness / V-Measure" value={`${evalInsights.labelAssistedPostHoc.completenessText} / ${evalInsights.labelAssistedPostHoc.vMeasureText}`} mono />
                      </dl>
                      {evalInsights.labelAssistedPostHoc.note && (
                        <p className="mt-3 pt-2 border-t border-surface-border text-[11px] text-text-muted">
                          {evalInsights.labelAssistedPostHoc.note}
                        </p>
                      )}
                    </div>
                  </div>

                  {evalInsights.labelAssistedPostHoc.contingencyAvailable && (
                    <div className="border border-surface-border rounded-sm p-3">
                      <p className="text-xs font-medium text-text-primary mb-1">
                        Post-Hoc Cluster × Category Contingency Matrix
                      </p>
                      <ContingencyHeatmapChart contingency={evalResult.contingency_analysis} />
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* ═════════════════════════════════════════════════════════
              F. Experiment Comparison (Compatibility-Validated)
          ═════════════════════════════════════════════════════════ */}
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-serif text-base text-text-primary">F. Experiment Comparison</h2>
                <p className="text-[11px] text-text-muted mt-0.5">
                  Select 2 or more saved experiments of the same type. Compatibility checks enforce matching source input, sample counts, and feature sets.
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                {(['pca', 'tsne', 'evaluation'] as ComparisonType[]).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setCompareType(t)}
                    className={[
                      'px-3 py-1.5 text-xs font-medium rounded-sm border transition-colors',
                      compareType === t
                        ? 'bg-forest-900 text-brand-white border-forest-900'
                        : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/40',
                    ].join(' ')}
                  >
                    {t === 'pca' ? 'PCA vs PCA' : t === 'tsne' ? 't-SNE vs t-SNE' : 'Evaluation vs Evaluation'}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-5 flex flex-col gap-5">
              {compareCandidates.length < 2 ? (
                <p className="text-xs text-text-muted p-4 bg-surface-overlay/25 border border-surface-border rounded-sm">
                  At least 2 saved {compareType.toUpperCase()} experiments are needed across your workspace to compare configurations.
                </p>
              ) : (
                <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                  {compareCandidates.map((cand) => {
                    const checked = compareSelectedIds.includes(cand.id)
                    return (
                      <label
                        key={cand.id}
                        className={[
                          'flex items-start gap-2.5 p-3 border rounded-sm cursor-pointer text-xs transition-colors',
                          checked
                            ? 'border-forest-900 bg-forest-900/[0.04]'
                            : 'border-surface-border bg-brand-white hover:border-forest-900/30',
                        ].join(' ')}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleCompareSelection(cand.id)}
                          className="mt-0.5 accent-forest-900"
                        />
                        <div className="min-w-0">
                          <p className="font-medium text-text-primary truncate">{cand.label}</p>
                          <p className="text-[11px] font-mono text-text-muted truncate">{cand.dataset} · {cand.inputType === 'processed_dataset' ? 'Processed' : 'Raw'}</p>
                          <p className="text-[11px] text-text-muted">{cand.meta}</p>
                        </div>
                      </label>
                    )
                  })}
                </div>
              )}

              {compareSelectedIds.length === 1 && (
                <p className="text-xs text-text-muted">Select at least one more experiment to run compatibility validation.</p>
              )}

              {compareLoading && (
                <div className="py-4 flex items-center gap-2 text-xs text-text-muted">
                  <SpinnerIcon className="w-4 h-4 animate-spin" /> Validating compatibility and comparing stored parameters…
                </div>
              )}

              {compareError && <p className="text-xs text-red-700">{compareError}</p>}

              {!compareLoading && comparisonReport && (
                <div className="flex flex-col gap-4">
                  {/* Compatibility Verdict Banner */}
                  <div
                    className={[
                      'px-4 py-3 border rounded-sm text-xs',
                      comparisonReport.compatible
                        ? 'bg-forest-900/[0.06] border-forest-900/20 text-text-primary'
                        : 'bg-red-50 border-red-200 text-red-800',
                    ].join(' ')}
                  >
                    <p className="font-semibold mb-1">
                      Compatibility Status: {comparisonReport.compatible ? 'Compatible' : 'Incompatible — Metric Deltas Suppressed'}
                    </p>
                    {!comparisonReport.compatible && (
                      <ul className="list-disc pl-4 space-y-0.5">
                        {comparisonReport.compatibility.reasons.map((r, idx) => (
                          <li key={idx}>{r}</li>
                        ))}
                      </ul>
                    )}
                    {comparisonReport.pairwiseNotes.map((n, idx) => (
                      <p key={idx} className="mt-1 text-text-secondary">{n}</p>
                    ))}
                  </div>

                  {/* Parameter Diff Table */}
                  <div className="overflow-x-auto border border-surface-border rounded-sm">
                    <table className="w-full text-xs border-collapse">
                      <thead>
                        <tr className="bg-surface-overlay/40 border-b border-surface-border text-left">
                          <th className="px-3 py-2 font-medium text-text-muted">Parameter</th>
                          {comparisonReport.items.map((item) => (
                            <th key={item.id} className="px-3 py-2 font-medium text-text-primary">
                              {item.label}
                            </th>
                          ))}
                          <th className="px-3 py-2 font-medium text-text-muted">Differs</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-surface-border">
                        {comparisonReport.parameterDiffs.map((row) => (
                          <tr key={row.parameter} className={row.differs ? 'bg-amber-50/50' : ''}>
                            <td className="px-3 py-2 font-mono text-text-muted">{row.parameter}</td>
                            {comparisonReport.items.map((item) => (
                              <td key={item.id} className="px-3 py-2 font-mono text-text-primary">
                                {row.values[item.id] ?? UNAVAILABLE_LABEL}
                              </td>
                            ))}
                            <td className="px-3 py-2 font-mono">
                              {row.differs ? 'Yes' : 'No'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Metric Deltas (only shown when compatible and NOT t-SNE coordinates) */}
                  {comparisonReport.compatible && comparisonReport.metricDeltas.length > 0 && (
                    <div className="overflow-x-auto border border-surface-border rounded-sm">
                      <table className="w-full text-xs border-collapse">
                        <thead>
                          <tr className="bg-surface-overlay/40 border-b border-surface-border text-left">
                            <th className="px-3 py-2 font-medium text-text-muted">Metric</th>
                            <th className="px-3 py-2 font-medium text-text-muted">Scope</th>
                            <th className="px-3 py-2 font-medium text-text-muted text-right">Baseline</th>
                            <th className="px-3 py-2 font-medium text-text-muted text-right">Compared</th>
                            <th className="px-3 py-2 font-medium text-text-muted text-right">Delta</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-surface-border">
                          {comparisonReport.metricDeltas.map((d) => (
                            <tr key={d.metric}>
                              <td className="px-3 py-2 text-text-primary font-medium">{d.metric}</td>
                              <td className="px-3 py-2 font-mono text-[11px] text-text-muted">{d.category}</td>
                              <td className="px-3 py-2 font-mono text-right">{d.baselineText}</td>
                              <td className="px-3 py-2 font-mono text-right">{d.comparedText}</td>
                              <td className="px-3 py-2 font-mono text-right font-semibold">{d.deltaText}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* ═════════════════════════════════════════════════════════
              G. Structured 4-Section Research Summary
          ═════════════════════════════════════════════════════════ */}
          <section className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border">
              <h2 className="font-serif text-base text-text-primary">G. Structured Research Summary</h2>
              <p className="text-[11px] text-text-muted mt-0.5">
                Deterministic synthesis strictly separated into Observed Facts, Calculated Results, Cautious Interpretations, and Limitations.
              </p>
            </div>

            <div className="p-5 grid md:grid-cols-2 gap-4">
              <SummaryCard title="1. Observed Facts" items={structuredSummary.observedFacts} />
              <SummaryCard title="2. Calculated Results" items={structuredSummary.calculatedResults} />
              <SummaryCard title="3. Cautious Interpretations" items={structuredSummary.cautiousInterpretations} />
              <SummaryCard title="4. Limitations and Unavailable Information" items={structuredSummary.limitationsAndUnavailable} tone="warning" />
            </div>
          </section>
        </>
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Small Presentational Helpers
───────────────────────────────────────────────────────────────── */
function InfoRow({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <dt className="text-[10px] uppercase tracking-[0.1em] text-text-muted">{label}</dt>
      <dd className={`text-xs text-text-primary mt-0.5 break-words ${mono ? 'font-mono' : ''}`}>{value}</dd>
    </div>
  )
}

function StatTile({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="px-3 py-2.5 bg-surface-overlay/40 border border-surface-border rounded-sm">
      <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">{label}</p>
      <p className={`text-sm font-medium text-text-primary mt-0.5 ${mono ? 'font-mono' : ''}`}>{value}</p>
    </div>
  )
}

function SummaryCard({
  title,
  items,
  tone = 'default',
}: {
  title: string
  items: string[]
  tone?: 'default' | 'warning'
}) {
  return (
    <div
      className={[
        'border rounded-sm p-4',
        tone === 'warning' ? 'bg-amber-50/40 border-amber-200/80' : 'bg-surface-overlay/20 border-surface-border',
      ].join(' ')}
    >
      <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-text-primary mb-2.5">
        {title}
      </h3>
      {items.length === 0 ? (
        <p className="text-xs text-text-muted">None reported.</p>
      ) : (
        <ul className="list-disc pl-4 space-y-1.5 text-xs text-text-secondary leading-relaxed">
          {items.map((text, idx) => (
            <li key={idx}>{text}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

function SpinnerIcon({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="9" strokeOpacity="0.25" />
      <path d="M21 12a9 9 0 0 0-9-9" strokeLinecap="round" />
    </svg>
  )
}
