import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  type DatasetDetail,
  type DatasetSummary,
  getDataset,
  listDatasets,
} from '../../api/datasets'
import {
  type ProcessedDatasetDetail,
  type ProcessedDatasetSummary,
  getProcessedDetail,
  listProcessedDatasets,
} from '../../api/preprocessing'
import { type PcaExperimentSummary, listPcaExperiments } from '../../api/pca'
import { type TsneExperimentSummary, listTsneExperiments } from '../../api/tsne'
import {
  type AgglomerativeLinkage,
  type ClusteringAlgorithm,
  type DistanceMetric,
  type EvaluationExperimentSummary,
  type EvaluationResult,
  type InputType,
  ApiError as EvaluationApiError,
  deleteEvaluationExperiment,
  getEvaluationExperiment,
  listEvaluationExperiments,
  runEvaluation,
  saveEvaluation,
} from '../../api/evaluation'
import PlotlyChart, { type PlotlyPointClick } from '../../components/PlotlyChart'
import {
  type EvaluationSampleRow,
  alignEvaluationSamples,
  buildEvaluationCsv,
  buildEvaluationJson,
} from '../../utils/evaluationExport'

/* ─────────────────────────────────────────────────────────────────
   Formatting & palette helpers
───────────────────────────────────────────────────────────────── */
function fmt(n: number | null | undefined, decimals = 4): string {
  if (n === null || n === undefined || Number.isNaN(n) || !Number.isFinite(n)) return 'N/A'
  return n.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

function prettyDatasetName(filename: string): string {
  return filename
    .replace(/\.csv$/i, '')
    .replace(/_electronic_tongue/i, ' E-tongue')
    .replace(/_electronic_nose/i, ' E-nose')
    .replace(/_chemical_analysis/i, ' Chemical')
    .replace(/^magnolia_/, 'Magnolia ')
    .replace(/_/g, ' ')
}

function scalerLabel(method: string | null | undefined): string {
  switch (method) {
    case 'standard': return 'StandardScaler'
    case 'minmax':   return 'MinMaxScaler'
    case 'robust':   return 'RobustScaler'
    case 'none':     return 'No scaling'
    default:         return method ?? 'Unknown scaler'
  }
}

function algoLabel(algo: string): string {
  switch (algo) {
    case 'kmeans':        return 'K-Means'
    case 'agglomerative': return 'Agglomerative'
    case 'dbscan':        return 'DBSCAN'
    default:              return algo
  }
}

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

const CATEGORY_COLORS: Record<string, string> = {
  JYHP: '#2D4A3E',
  AYHP: '#C25E3A',
}
const CATEGORY_FALLBACK = ['#32493F', '#8A9E90', '#C25E3A', '#5A8A7A', '#7E6551', '#1C2A22']
const CLUSTER_PALETTE   = ['#1D4ED8', '#B45309', '#0F766E', '#9333EA', '#BE123C', '#4D7C0F', '#0369A1', '#A16207']
const NOISE_COLOR       = '#64748B'

function categoryColor(label: string, idx: number): string {
  return CATEGORY_COLORS[label] ?? CATEGORY_FALLBACK[idx % CATEGORY_FALLBACK.length]
}

function clusterColor(clusterId: number): string {
  if (clusterId === -1) return NOISE_COLOR
  return CLUSTER_PALETTE[Math.abs(clusterId) % CLUSTER_PALETTE.length]
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

const MEASUREMENT_LABELS: Record<string, string> = {
  electronic_tongue: 'Electronic Tongue',
  electronic_nose:   'Electronic Nose',
  chemical_analysis: 'Chemical Analysis',
}

type SpaceMode = 'both' | 'pca' | 'tsne'
type ColorMode = 'both' | 'category' | 'cluster'

interface RestoredEvalTarget {
  inputType:     InputType
  processedId:   string | null
  features:      string[]
  algorithm:     ClusteringAlgorithm
  params:        Record<string, unknown>
}

/* ─────────────────────────────────────────────────────────────────
   Main Workspace
───────────────────────────────────────────────────────────────── */
export default function EvaluationPage() {
  // ── Dataset catalog ──────────────────────────────────────────
  const [datasets, setDatasets]       = useState<DatasetSummary[]>([])
  const [listLoading, setListLoading] = useState(true)

  // ── Input provenance ─────────────────────────────────────────
  const [inputType, setInputType]                     = useState<InputType>('processed_dataset')
  const [selectedRawId, setSelectedRawId]             = useState<string | null>(null)
  const [processedList, setProcessedList]             = useState<ProcessedDatasetSummary[]>([])
  const [selectedProcessedId, setSelectedProcessedId] = useState<string | null>(null)
  const [processedDetail, setProcessedDetail]         = useState<ProcessedDatasetDetail | null>(null)
  const [detail, setDetail]                           = useState<DatasetDetail | null>(null)
  const [selectedFeatures, setSelectedFeatures]       = useState<string[]>([])

  // ── Compatible saved embedding options ───────────────────────
  const [compatiblePcaList, setCompatiblePcaList]   = useState<PcaExperimentSummary[]>([])
  const [compatibleTsneList, setCompatibleTsneList] = useState<TsneExperimentSummary[]>([])
  const [pcaExpOverride, setPcaExpOverride]         = useState<string>('auto')
  const [tsneExpOverride, setTsneExpOverride]       = useState<string>('auto')

  // ── Clustering configuration ─────────────────────────────────
  const [algorithm, setAlgorithm]     = useState<ClusteringAlgorithm>('kmeans')
  const [nClusters, setNClusters]     = useState<number>(2)
  const [randomState, setRandomState] = useState<number>(42)
  const [nInit, setNInit]             = useState<number>(10)
  const [linkage, setLinkage]           = useState<AgglomerativeLinkage>('ward')
  const [agglomMetric, setAgglomMetric] = useState<DistanceMetric>('euclidean')
  const [dbscanMetric, setDbscanMetric] = useState<DistanceMetric>('euclidean')
  const [eps, setEps]                 = useState<number>(1.5)
  const [minSamples, setMinSamples]   = useState<number>(5)

  // ── Execution & result state ─────────────────────────────────
  const [result, setResult]                     = useState<EvaluationResult | null>(null)
  const [running, setRunning]                   = useState(false)
  const [saving, setSaving]                     = useState(false)
  const [error, setError]                       = useState<string | null>(null)
  const [isLoadedExperiment, setIsLoadedExperiment] = useState(false)
  const [experimentName, setExperimentName]     = useState('')
  const [saveMessage, setSaveMessage]           = useState<string | null>(null)

  // ── Saved evaluation history ─────────────────────────────────
  const [history, setHistory]               = useState<EvaluationExperimentSummary[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyFilter, setHistoryFilter]   = useState<'all' | ClusteringAlgorithm>('all')
  const [deletingId, setDeletingId]         = useState<string | null>(null)

  // ── Visualization state ──────────────────────────────────────
  const [spaceMode, setSpaceMode]               = useState<SpaceMode>('both')
  const [colorMode, setColorMode]               = useState<ColorMode>('both')
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)

  const resultsRef          = useRef<HTMLDivElement>(null)
  const restoringRef        = useRef<RestoredEvalTarget | null>(null)
  const [searchParams]      = useSearchParams()
  const deepLinkHandledRef  = useRef<string | null>(null)
  const [loadingExperiment, setLoadingExperiment] = useState(false)

  /* ── Derived dataset metadata ────────────────────────────────── */
  const sensorColumns = useMemo(() => {
    if (!detail) return []
    try {
      const roles: Record<string, string> = JSON.parse(detail.column_roles || '{}')
      return Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c)
    } catch {
      return []
    }
  }, [detail])

  const categoryColumns = useMemo(() => {
    if (!detail) return []
    try {
      const roles: Record<string, string> = JSON.parse(detail.column_roles || '{}')
      return Object.entries(roles).filter(([, r]) => r === 'category').map(([c]) => c)
    } catch {
      return []
    }
  }, [detail])

  const columnUnits = useMemo((): Record<string, string> => {
    if (!detail?.column_units) return {}
    try { return JSON.parse(detail.column_units) } catch { return {} }
  }, [detail])

  const activeProcessed = useMemo(
    () => processedList.find((p) => p.id === selectedProcessedId) ?? null,
    [processedList, selectedProcessedId]
  )

  const activeInputId = inputType === 'raw_dataset' ? selectedRawId : selectedProcessedId

  const actualSampleCount = useMemo(() => {
    if (inputType === 'processed_dataset') {
      return processedDetail?.row_count ?? activeProcessed?.row_count ?? null
    }
    return detail?.row_count ?? null
  }, [inputType, processedDetail, activeProcessed, detail])

  const minRequiredSamples = algorithm === 'dbscan' ? 2 : 3
  const maxAllowedClusters = actualSampleCount !== null ? Math.max(2, actualSampleCount - 1) : 20

  const hasValidInput = inputType === 'raw_dataset'
    ? !!selectedRawId && !!detail
    : !!selectedProcessedId && processedList.some((p) => p.id === selectedProcessedId)

  const sampleCountValid = actualSampleCount !== null && actualSampleCount >= minRequiredSamples
  const featuresValid    = selectedFeatures.length >= 1

  const kMeansValid =
    algorithm !== 'kmeans' ||
    (Number.isInteger(nClusters) &&
      actualSampleCount !== null &&
      nClusters >= 2 &&
      nClusters < actualSampleCount &&
      Number.isInteger(randomState) &&
      randomState >= 0 &&
      Number.isInteger(nInit) &&
      nInit >= 1 &&
      nInit <= 100)

  const agglomValid =
    algorithm !== 'agglomerative' ||
    (Number.isInteger(nClusters) &&
      actualSampleCount !== null &&
      nClusters >= 2 &&
      nClusters < actualSampleCount &&
      !(linkage === 'ward' && agglomMetric !== 'euclidean'))

  const dbscanValid =
    algorithm !== 'dbscan' ||
    (Number.isFinite(eps) &&
      eps > 0 &&
      Number.isInteger(minSamples) &&
      minSamples >= 1)

  const canRun =
    hasValidInput &&
    sampleCountValid &&
    featuresValid &&
    kMeansValid &&
    agglomValid &&
    dbscanValid &&
    !running

  // ── Align samples for charts & selection strip ────────────────
  const alignment = useMemo(() => (result ? alignEvaluationSamples(result) : null), [result])

  const selectedRecord: EvaluationSampleRow | null = useMemo(() => {
    if (!alignment || !selectedSampleId) return null
    return alignment.byId.get(selectedSampleId) ?? null
  }, [alignment, selectedSampleId])

  /* ── Initial mount: load datasets + saved evaluation history ─── */
  const refreshHistory = useCallback(async () => {
    setHistoryLoading(true)
    try {
      const list = await listEvaluationExperiments()
      setHistory(list)
    } catch {
      /* non-fatal */
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => {
    const hasDeepLink = !!new URLSearchParams(window.location.search).get('experiment')
    listDatasets()
      .then((list) => {
        setDatasets(list)
        setListLoading(false)
        if (hasDeepLink) return
        const preferred =
          list.find((d) =>
            d.measurement_type === 'electronic_tongue' &&
            (d.source_attribution?.toLowerCase().includes('magnolia') ||
             d.original_filename.toLowerCase().includes('magnolia'))
          ) ??
          list.find((d) => d.measurement_type === 'electronic_tongue') ??
          list[0]
        if (preferred) setSelectedRawId(preferred.id)
      })
      .catch(() => setListLoading(false))

    refreshHistory()
  }, [refreshHistory])

  /* ── Load raw dataset detail when raw mode active ────────────── */
  useEffect(() => {
    if (!selectedRawId || inputType !== 'raw_dataset') return
    let cancelled = false
    setDetail(null)
    setProcessedDetail(null)
    setError(null)

    getDataset(selectedRawId)
      .then((d) => {
        if (cancelled) return
        setDetail(d)
        const restored = restoringRef.current
        if (restored && restored.inputType === 'raw_dataset') {
          restoringRef.current = null
          setSelectedFeatures(restored.features)
          return
        }
        const roles: Record<string, string> = JSON.parse(d.column_roles || '{}')
        const sensors = Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c)
        setSelectedFeatures(sensors)
        setNClusters((k) => Math.max(2, Math.min(k, Math.max(2, d.row_count - 1))))
      })
      .catch(() => { if (!cancelled) setError('Failed to load dataset metadata.') })

    return () => { cancelled = true }
  }, [selectedRawId, inputType])

  /* ── Load processed dataset list & source detail ─────────────── */
  useEffect(() => {
    if (!selectedRawId || inputType !== 'processed_dataset') return
    let cancelled = false
    setProcessedList([])
    setSelectedProcessedId(null)
    setProcessedDetail(null)
    setError(null)

    Promise.all([listProcessedDatasets(selectedRawId), getDataset(selectedRawId)])
      .then(([list, d]) => {
        if (cancelled) return
        setDetail(d)
        setProcessedList(list)
        const restored = restoringRef.current
        if (restored && restored.inputType === 'processed_dataset' && list.length > 0) {
          const match = (restored.processedId
            ? list.find((p) => p.id === restored.processedId)
            : undefined) ?? list[0]
          setSelectedProcessedId(match.id)
          return
        }
        if (list.length > 0) {
          setSelectedProcessedId(list[0].id)
          const feats: string[] = (() => {
            try { return JSON.parse(list[0].selected_features) } catch { return [] }
          })()
          setSelectedFeatures(feats)
          setNClusters((k) => Math.max(2, Math.min(k, Math.max(2, list[0].row_count - 1))))
        } else {
          restoringRef.current = null
          const roles: Record<string, string> = JSON.parse(d.column_roles || '{}')
          setSelectedFeatures(Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c))
        }
      })
      .catch(() => { if (!cancelled) setError('Failed to load processed dataset metadata.') })

    return () => { cancelled = true }
  }, [selectedRawId, inputType])

  /* ── Load processed detail when processed version changes ────── */
  useEffect(() => {
    if (inputType !== 'processed_dataset' || !selectedProcessedId || processedList.length === 0) return
    const proc = processedList.find((p) => p.id === selectedProcessedId)
    if (!proc) return
    let cancelled = false

    const restored = restoringRef.current
    if (restored && restored.inputType === 'processed_dataset' && restored.processedId === selectedProcessedId) {
      restoringRef.current = null
      setSelectedFeatures(restored.features)
      getProcessedDetail(selectedProcessedId)
        .then((d) => { if (!cancelled) setProcessedDetail(d) })
        .catch(() => { if (!cancelled) setProcessedDetail(null) })
      return () => { cancelled = true }
    }

    const feats: string[] = (() => {
      try { return JSON.parse(proc.selected_features) } catch { return [] }
    })()
    setSelectedFeatures(feats)
    getProcessedDetail(selectedProcessedId)
      .then((d) => {
        if (cancelled) return
        setProcessedDetail(d)
        setNClusters((k) => Math.max(2, Math.min(k, Math.max(2, d.row_count - 1))))
      })
      .catch(() => { if (!cancelled) setProcessedDetail(null) })

    return () => { cancelled = true }
  }, [inputType, selectedProcessedId, processedList])

  /* ── Fetch compatible saved PCA / t-SNE embeddings for current input ── */
  useEffect(() => {
    if (!activeInputId) {
      setCompatiblePcaList([])
      setCompatibleTsneList([])
      setPcaExpOverride('auto')
      setTsneExpOverride('auto')
      return
    }
    let cancelled = false
    Promise.all([
      listPcaExperiments(activeInputId, inputType).catch(() => [] as PcaExperimentSummary[]),
      listTsneExperiments(activeInputId, inputType).catch(() => [] as TsneExperimentSummary[]),
    ]).then(([pcaExps, tsneExps]) => {
      if (cancelled) return
      setCompatiblePcaList(pcaExps.filter((p) => p.n_components >= 2))
      setCompatibleTsneList(tsneExps.filter((t) => t.n_components === 2))
      setPcaExpOverride('auto')
      setTsneExpOverride('auto')
    })
    return () => { cancelled = true }
  }, [activeInputId, inputType])

  /* ── Enforce Ward + Euclidean constraint cleanly ─────────────── */
  const handleLinkageChange = (next: AgglomerativeLinkage) => {
    setLinkage(next)
    if (next === 'ward' && agglomMetric !== 'euclidean') {
      setAgglomMetric('euclidean')
    }
  }

  /* ── Build request payload ───────────────────────────────────── */
  const buildRequestPayload = useCallback((expName: string | null = null) => {
    if (!activeInputId) return null
    const resolvedMetric: DistanceMetric =
      algorithm === 'dbscan'
        ? dbscanMetric
        : linkage === 'ward'
          ? 'euclidean'
          : agglomMetric
    return {
      input_type:                     inputType,
      input_id:                       activeInputId,
      feature_columns:                selectedFeatures.length > 0 ? selectedFeatures : null,
      experiment_name:                expName,
      algorithm,
      n_clusters:                     nClusters,
      random_state:                   randomState,
      n_init:                         nInit,
      linkage,
      metric:                         resolvedMetric,
      eps,
      min_samples:                    minSamples,
      pca_experiment_id:              pcaExpOverride === 'auto' ? null : pcaExpOverride,
      tsne_experiment_id:             tsneExpOverride === 'auto' ? null : tsneExpOverride,
      include_compatible_embeddings:  true,
    }
  }, [
    activeInputId, inputType, selectedFeatures, algorithm,
    nClusters, randomState, nInit, linkage, agglomMetric, dbscanMetric, eps, minSamples,
    pcaExpOverride, tsneExpOverride,
  ])

  /* ── Run transient evaluation ────────────────────────────────── */
  const handleRun = useCallback(async () => {
    const req = buildRequestPayload(null)
    if (!req || !canRun) return
    setRunning(true)
    setError(null)
    setSaveMessage(null)
    setIsLoadedExperiment(false)
    setSelectedSampleId(null)

    try {
      const res = await runEvaluation(req)
      setResult(res)
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60)
    } catch (err) {
      setError(err instanceof EvaluationApiError ? err.message : 'Evaluation run failed.')
    } finally {
      setRunning(false)
    }
  }, [buildRequestPayload, canRun])

  /* ── Save evaluation experiment ──────────────────────────────── */
  const handleSave = useCallback(async () => {
    const req = buildRequestPayload(experimentName.trim() || null)
    if (!req || !canRun || saving) return
    setSaving(true)
    setError(null)
    setSaveMessage(null)

    try {
      const saved = await saveEvaluation(req)
      setResult(saved)
      setIsLoadedExperiment(false)
      setSaveMessage(`Saved experiment "${saved.experiment_name || algoLabel(saved.algorithm)}" (${saved.experiment_id?.slice(0, 8)}).`)
      refreshHistory()
    } catch (err) {
      setError(err instanceof EvaluationApiError ? err.message : 'Failed to save evaluation experiment.')
    } finally {
      setSaving(false)
    }
  }, [buildRequestPayload, canRun, experimentName, saving, refreshHistory])

  /* ── Load saved evaluation without recomputation ─────────────── */
  const handleLoadExperiment = useCallback(async (id: string) => {
    setLoadingExperiment(true)
    setError(null)
    setSaveMessage(null)
    setSelectedSampleId(null)

    try {
      const loaded = await getEvaluationExperiment(id)
      setResult(loaded)
      setIsLoadedExperiment(true)

      const rawSourceId = loaded.source_dataset_id ?? (loaded.input_type === 'raw_dataset' ? loaded.input_id : null)
      if (rawSourceId) {
        restoringRef.current = {
          inputType:   loaded.input_type,
          processedId: loaded.input_type === 'processed_dataset' ? loaded.input_id : null,
          features:    loaded.feature_columns,
          algorithm:   loaded.algorithm,
          params:      loaded.algorithm_params,
        }
        setInputType(loaded.input_type)
        setSelectedRawId(rawSourceId)
        if (loaded.input_type === 'processed_dataset') {
          setSelectedProcessedId(loaded.input_id)
        }
      }

      // Restore algorithm parameters into config controls
      setAlgorithm(loaded.algorithm)
      const p = loaded.algorithm_params
      if (typeof p.n_clusters === 'number')   setNClusters(p.n_clusters)
      if (typeof p.random_state === 'number') setRandomState(p.random_state)
      if (typeof p.n_init === 'number')       setNInit(p.n_init)
      if (typeof p.linkage === 'string')      setLinkage(p.linkage as AgglomerativeLinkage)
      if (typeof p.metric === 'string') {
        if (loaded.algorithm === 'dbscan') {
          setDbscanMetric(p.metric as DistanceMetric)
        } else {
          setAgglomMetric(p.metric as DistanceMetric)
        }
      }
      if (typeof p.eps === 'number')          setEps(p.eps)
      if (typeof p.min_samples === 'number')  setMinSamples(p.min_samples)

      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60)
    } catch (err) {
      setError(err instanceof EvaluationApiError ? err.message : 'Failed to load evaluation experiment.')
    } finally {
      setLoadingExperiment(false)
    }
  }, [])

  /* ── Deep-link reopen via ?experiment=<uuid> (NO recalculation) ─ */
  const deepLinkExpId = searchParams.get('experiment')
  useEffect(() => {
    if (!deepLinkExpId || deepLinkHandledRef.current === deepLinkExpId) return
    deepLinkHandledRef.current = deepLinkExpId
    if (!UUID_RE.test(deepLinkExpId)) {
      setError(`Invalid evaluation experiment identifier "${deepLinkExpId}" in URL.`)
      return
    }
    handleLoadExperiment(deepLinkExpId)
  }, [deepLinkExpId, handleLoadExperiment])

  /* ── Delete saved evaluation ─────────────────────────────────── */
  const handleDeleteExperiment = useCallback(async (id: string) => {
    setDeletingId(id)
    setError(null)
    try {
      await deleteEvaluationExperiment(id)
      setHistory((prev) => prev.filter((item) => item.id !== id))
      if (result?.experiment_id === id) {
        setResult((prev) => (prev ? { ...prev, experiment_id: null, created_at: null } : null))
        setIsLoadedExperiment(false)
      }
    } catch (err) {
      setError(err instanceof EvaluationApiError ? err.message : 'Failed to delete experiment.')
    } finally {
      setDeletingId(null)
    }
  }, [result])

  /* ── Export CSV & JSON ───────────────────────────────────────── */
  const handleExportCsv = () => {
    if (!result) return
    const stem = result.source_filename.replace(/\.csv$/i, '')
    downloadTextFile(`${stem}_${result.algorithm}_evaluation.csv`, buildEvaluationCsv(result), 'text/csv;charset=utf-8;')
  }

  const handleExportJson = () => {
    if (!result) return
    const stem = result.source_filename.replace(/\.csv$/i, '')
    downloadTextFile(`${stem}_${result.algorithm}_evaluation.json`, buildEvaluationJson(result), 'application/json;charset=utf-8;')
  }

  /* ── Reset transient results when changing dataset interactively ─ */
  const clearTransientResult = () => {
    restoringRef.current = null
    setResult(null)
    setIsLoadedExperiment(false)
    setSelectedSampleId(null)
    setSaveMessage(null)
    setError(null)
  }

  const toggleFeature = (col: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    )
  }

  const toggleAllFeatures = () => {
    setSelectedFeatures(selectedFeatures.length === sensorColumns.length ? [] : [...sensorColumns])
  }

  /* ── Filtered history ────────────────────────────────────────── */
  const filteredHistory = useMemo(
    () => (historyFilter === 'all' ? history : history.filter((h) => h.algorithm === historyFilter)),
    [history, historyFilter]
  )

  return (
    <div className="flex flex-col gap-8">

      {/* ── Page Header ──────────────────────────────────────────── */}
      <div className="pb-6 border-b border-surface-border">
        <p className="eyebrow mb-3">
          <span className="w-5 h-px bg-text-muted inline-block" />
          Module 07
        </p>
        <h1 className="font-serif text-display-sm text-text-primary mb-2 leading-tight">
          Category Separation Analysis
        </h1>
        <p className="text-text-secondary text-sm leading-relaxed max-w-2xl">
          Evaluate natural structure in the numerical sensor space using unsupervised clustering
          (K-Means, Agglomerative, DBSCAN) and internal validity indices, then compare discovered
          clusters post-hoc against known botanical categories without supervised label leakage.
        </p>
      </div>

      {/* ── Loading datasets state ───────────────────────────────── */}
      {listLoading && (
        <div className="border border-surface-border bg-brand-white p-8 flex items-center justify-center gap-3">
          <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
          <p className="text-sm text-text-secondary">Loading datasets…</p>
        </div>
      )}

      {loadingExperiment && !result && (
        <div className="border border-surface-border bg-brand-white p-6 flex items-center gap-3">
          <SpinnerIcon className="w-4 h-4 animate-spin text-forest-900" />
          <p className="text-sm text-text-secondary">Loading saved evaluation experiment…</p>
        </div>
      )}

      {/* ── Empty datasets state ─────────────────────────────────── */}
      {!listLoading && datasets.length === 0 && (
        <div className="border border-surface-border bg-brand-white p-8 text-center">
          <p className="text-sm font-medium text-text-primary mb-1">No datasets uploaded yet</p>
          <p className="text-xs text-text-muted">
            Upload a dataset in Module 01 (Dataset Management) to begin category separation analysis.
          </p>
        </div>
      )}

      {/* ── Configuration + Saved History Grid ───────────────────── */}
      {!listLoading && datasets.length > 0 && (
        <div className="grid lg:grid-cols-5 gap-6 items-start">

          {/* Left Column (3/5): Input Selector + Clustering Config */}
          <div className="lg:col-span-3 flex flex-col gap-5">

            {/* A. Dataset Selection */}
            <div className="border border-surface-border bg-brand-white">
              <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between gap-2">
                <h2 className="font-serif text-base text-text-primary">A. Dataset Selection</h2>
                {actualSampleCount !== null && (
                  <span className="font-mono text-xs text-text-muted">
                    {actualSampleCount} samples · {selectedFeatures.length}/{sensorColumns.length} sensors
                  </span>
                )}
              </div>

              <div className="p-5 flex flex-col gap-4">
                <div className="flex gap-2">
                  <TabBtn
                    active={inputType === 'processed_dataset'}
                    onClick={() => { setInputType('processed_dataset'); clearTransientResult() }}
                  >
                    Processed Dataset
                  </TabBtn>
                  <TabBtn
                    active={inputType === 'raw_dataset'}
                    onClick={() => { setInputType('raw_dataset'); clearTransientResult() }}
                  >
                    Raw Dataset
                  </TabBtn>
                </div>

                <div>
                  <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                    {inputType === 'processed_dataset' ? 'Source Dataset' : 'Dataset'}
                  </label>
                  <select
                    aria-label="Source Dataset"
                    value={selectedRawId ?? ''}
                    onChange={(e) => { setSelectedRawId(e.target.value); clearTransientResult() }}
                    className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                               rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 cursor-pointer"
                  >
                    {datasets.map((ds) => (
                      <option key={ds.id} value={ds.id}>
                        {ds.original_filename} — {ds.row_count} rows · {ds.sensor_column_count} sensors
                        {ds.measurement_type ? ` · ${MEASUREMENT_LABELS[ds.measurement_type] ?? ds.measurement_type}` : ''}
                      </option>
                    ))}
                  </select>
                </div>

                {inputType === 'processed_dataset' && (
                  <div>
                    <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                      Processed Version
                    </label>
                    <select
                      aria-label="Processed Version"
                      value={selectedProcessedId ?? ''}
                      onChange={(e) => { setSelectedProcessedId(e.target.value); clearTransientResult() }}
                      disabled={processedList.length === 0}
                      className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                                 rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 cursor-pointer
                                 disabled:opacity-60 disabled:cursor-not-allowed"
                    >
                      {processedList.length === 0 ? (
                        <option value="">No processed versions — run Preprocessing Studio first or switch to Raw Dataset</option>
                      ) : (
                        processedList.map((p) => (
                          <option key={p.id} value={p.id}>
                            {prettyDatasetName(p.source_filename)} | {scalerLabel(p.scaler_type)} | {p.row_count} samples |{' '}
                            {new Date(p.created_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })} |{' '}
                            {new Date(p.created_at).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false })}
                          </option>
                        ))
                      )}
                    </select>
                  </div>
                )}

                {inputType === 'raw_dataset' && detail && (
                  <div className="px-3 py-2 bg-amber-50/70 border border-amber-200/70 rounded-sm text-xs text-amber-800">
                    <span className="font-medium">Scaling note: </span>
                    Raw measurements are unscaled. Distance-based clustering (K-Means, Agglomerative, and especially DBSCAN)
                    is sensitive to sensor magnitude differences — prefer a StandardScaled processed dataset for comparable distances.
                  </div>
                )}

                {inputType === 'processed_dataset' && processedDetail && (
                  <ProcessedConfigStrip detail={processedDetail} />
                )}

                {/* Dataset summary & botanical category status */}
                {detail && (
                  <div className="grid sm:grid-cols-3 gap-3 pt-1 text-xs">
                    <div className="px-3 py-2 bg-surface-overlay/40 border border-surface-border rounded-sm">
                      <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Active Samples</p>
                      <p className="font-mono font-medium text-text-primary mt-0.5">{actualSampleCount ?? '—'}</p>
                    </div>
                    <div className="px-3 py-2 bg-surface-overlay/40 border border-surface-border rounded-sm">
                      <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Sensor Features</p>
                      <p className="font-mono font-medium text-text-primary mt-0.5">
                        {selectedFeatures.length} selected ({sensorColumns.length} total)
                      </p>
                    </div>
                    <div className="px-3 py-2 bg-surface-overlay/40 border border-surface-border rounded-sm">
                      <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Botanical Categories</p>
                      <p className="font-mono font-medium text-text-primary mt-0.5">
                        {categoryColumns.length > 0 ? categoryColumns.join(', ') : 'None (clustering only)'}
                      </p>
                    </div>
                  </div>
                )}

                {/* Sensor column toggles */}
                {sensorColumns.length > 0 && (
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <p className="text-xs font-medium text-text-muted uppercase tracking-[0.1em]">
                        Numerical Sensor Features ({selectedFeatures.length}/{sensorColumns.length})
                      </p>
                      <button
                        type="button"
                        onClick={toggleAllFeatures}
                        className="text-xs text-text-muted hover:text-text-primary underline underline-offset-2"
                      >
                        {selectedFeatures.length === sensorColumns.length ? 'Deselect all' : 'Select all'}
                      </button>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {sensorColumns.map((col) => {
                        const checked = selectedFeatures.includes(col)
                        const unit = columnUnits[col]
                        return (
                          <button
                            key={col}
                            type="button"
                            onClick={() => toggleFeature(col)}
                            className={[
                              'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm border text-xs font-mono transition-colors',
                              checked
                                ? 'bg-forest-900 text-brand-white border-forest-900'
                                : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
                            ].join(' ')}
                          >
                            {col}
                            {unit && (
                              <span className={`text-[9px] ${checked ? 'text-brand-white/70' : 'text-text-muted'}`}>{unit}</span>
                            )}
                          </button>
                        )
                      })}
                    </div>
                    {!featuresValid && (
                      <p className="text-xs text-red-700 mt-1.5">
                        Select at least 1 numerical sensor feature to run evaluation.
                      </p>
                    )}
                  </div>
                )}
              </div>
            </div>

            {/* C. Clustering Configuration */}
            <div className="border border-surface-border bg-brand-white">
              <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between gap-2">
                <h2 className="font-serif text-base text-text-primary">Clustering Configuration</h2>
                <span className="text-[11px] text-text-muted">Runs strictly on numerical sensor matrix</span>
              </div>

              <div className="p-5 flex flex-col gap-5">
                {/* Algorithm selector */}
                <div>
                  <p className="text-xs text-text-muted uppercase tracking-[0.1em] mb-2">Algorithm</p>
                  <div className="flex flex-wrap gap-2">
                    <TabBtn active={algorithm === 'kmeans'} onClick={() => setAlgorithm('kmeans')}>
                      K-Means
                    </TabBtn>
                    <TabBtn active={algorithm === 'agglomerative'} onClick={() => setAlgorithm('agglomerative')}>
                      Agglomerative Clustering
                    </TabBtn>
                    <TabBtn active={algorithm === 'dbscan'} onClick={() => setAlgorithm('dbscan')}>
                      DBSCAN
                    </TabBtn>
                  </div>
                </div>

                {/* Algorithm-specific controls */}
                {algorithm === 'kmeans' && (
                  <div className="grid sm:grid-cols-3 gap-4">
                    <div className="sm:col-span-3">
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        Number of Clusters (k)
                        <span className="normal-case font-normal ml-1">
                          (2 – {actualSampleCount ? actualSampleCount - 1 : '—'})
                        </span>
                      </label>
                      <div className="flex items-center gap-3">
                        <input
                          type="range"
                          min={2}
                          max={maxAllowedClusters}
                          step={1}
                          value={Math.max(2, Math.min(Number.isFinite(nClusters) ? nClusters : 2, maxAllowedClusters))}
                          onChange={(e) => setNClusters(parseInt(e.target.value, 10))}
                          className="flex-1 accent-forest-900"
                        />
                        <input
                          aria-label="K-Means Clusters"
                          type="number"
                          min={2}
                          max={maxAllowedClusters}
                          step={1}
                          value={Number.isNaN(nClusters) ? '' : nClusters}
                          onChange={(e) => setNClusters(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                          className="w-20 text-sm border border-surface-border rounded-sm px-2 py-1.5 font-mono text-center"
                        />
                      </div>
                      {!kMeansValid && actualSampleCount !== null && (nClusters < 2 || nClusters >= actualSampleCount || !Number.isInteger(nClusters)) && (
                        <p className="text-xs text-red-700 mt-1">
                          k must be an integer between 2 and {actualSampleCount - 1}.
                        </p>
                      )}
                    </div>

                    <div>
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        Random Seed
                      </label>
                      <input
                        aria-label="K-Means Random Seed"
                        type="number"
                        min={0}
                        step={1}
                        value={Number.isNaN(randomState) ? '' : randomState}
                        onChange={(e) => setRandomState(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                        className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 font-mono"
                      />
                    </div>

                    <div>
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        n_init Restarts (1–100)
                      </label>
                      <input
                        aria-label="K-Means n_init"
                        type="number"
                        min={1}
                        max={100}
                        step={1}
                        value={Number.isNaN(nInit) ? '' : nInit}
                        onChange={(e) => setNInit(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                        className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 font-mono"
                      />
                    </div>
                  </div>
                )}

                {algorithm === 'agglomerative' && (
                  <div className="grid sm:grid-cols-3 gap-4">
                    <div className="sm:col-span-3">
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        Number of Clusters (k)
                        <span className="normal-case font-normal ml-1">
                          (2 – {actualSampleCount ? actualSampleCount - 1 : '—'})
                        </span>
                      </label>
                      <div className="flex items-center gap-3">
                        <input
                          type="range"
                          min={2}
                          max={maxAllowedClusters}
                          step={1}
                          value={Math.max(2, Math.min(Number.isFinite(nClusters) ? nClusters : 2, maxAllowedClusters))}
                          onChange={(e) => setNClusters(parseInt(e.target.value, 10))}
                          className="flex-1 accent-forest-900"
                        />
                        <input
                          aria-label="Agglomerative Clusters"
                          type="number"
                          min={2}
                          max={maxAllowedClusters}
                          step={1}
                          value={Number.isNaN(nClusters) ? '' : nClusters}
                          onChange={(e) => setNClusters(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                          className="w-20 text-sm border border-surface-border rounded-sm px-2 py-1.5 font-mono text-center"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        Linkage Criterion
                      </label>
                      <select
                        aria-label="Agglomerative Linkage"
                        value={linkage}
                        onChange={(e) => handleLinkageChange(e.target.value as AgglomerativeLinkage)}
                        className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 bg-brand-white"
                      >
                        <option value="ward">ward</option>
                        <option value="complete">complete</option>
                        <option value="average">average</option>
                        <option value="single">single</option>
                      </select>
                    </div>

                    <div className="sm:col-span-2">
                      <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                        Distance Metric
                      </label>
                      <select
                        aria-label="Agglomerative Distance Metric"
                        value={linkage === 'ward' ? 'euclidean' : agglomMetric}
                        disabled={linkage === 'ward'}
                        onChange={(e) => setAgglomMetric(e.target.value as DistanceMetric)}
                        className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 bg-brand-white disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        <option value="euclidean">euclidean</option>
                        <option value="manhattan">manhattan</option>
                        <option value="cosine">cosine</option>
                      </select>
                      {linkage === 'ward' && (
                        <p className="text-[11px] text-text-muted mt-1">
                          Ward linkage minimizes within-cluster variance and strictly requires Euclidean distance.
                        </p>
                      )}
                    </div>
                  </div>
                )}

                {algorithm === 'dbscan' && (
                  <div className="flex flex-col gap-4">
                    <div className="grid sm:grid-cols-3 gap-4">
                      <div>
                        <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                          Epsilon (eps &gt; 0)
                        </label>
                        <input
                          aria-label="DBSCAN eps"
                          type="number"
                          min={0.0001}
                          step={0.1}
                          value={Number.isNaN(eps) ? '' : eps}
                          onChange={(e) => setEps(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                          className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 font-mono"
                        />
                        {(!Number.isFinite(eps) || eps <= 0) && (
                          <p className="text-xs text-red-700 mt-1">eps must be strictly &gt; 0.</p>
                        )}
                      </div>

                      <div>
                        <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                          min_samples (&ge; 1)
                        </label>
                        <input
                          aria-label="DBSCAN min_samples"
                          type="number"
                          min={1}
                          max={actualSampleCount ?? 1000}
                          step={1}
                          value={Number.isNaN(minSamples) ? '' : minSamples}
                          onChange={(e) => setMinSamples(e.target.value.trim() === '' ? Number.NaN : Number(e.target.value))}
                          className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 font-mono"
                        />
                      </div>

                      <div>
                        <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                          Distance Metric
                        </label>
                        <select
                          aria-label="DBSCAN Metric"
                          value={dbscanMetric}
                          onChange={(e) => setDbscanMetric(e.target.value as DistanceMetric)}
                          className="w-full text-sm border border-surface-border rounded-sm px-3 py-1.5 bg-brand-white"
                        >
                          <option value="euclidean">euclidean</option>
                          <option value="manhattan">manhattan</option>
                          <option value="cosine">cosine</option>
                        </select>
                      </div>
                    </div>

                    <div className="px-3.5 py-2.5 bg-surface-overlay/50 border border-surface-border rounded-sm text-xs text-text-secondary leading-relaxed">
                      <span className="font-medium text-text-primary">DBSCAN sensitivity &amp; scaling guidance: </span>
                      <span className="font-mono">eps</span> defines neighbourhood radius directly in the feature matrix units.
                      On <span className="font-mono">StandardScaler</span> datasets, neighbourhoods typically emerge around{' '}
                      <span className="font-mono">eps ≈ 0.8–2.5</span>; on <span className="font-mono">MinMaxScaler</span> [0, 1] features,
                      try <span className="font-mono">eps ≈ 0.1–0.5</span>. Small values label sparse points as noise (<span className="font-mono">-1</span>),
                      while overly large values merge all points into one cluster.
                    </div>
                  </div>
                )}

                {/* Compatible saved embeddings selector (no recomputation) */}
                <div className="border-t border-surface-border pt-4 grid sm:grid-cols-2 gap-4">
                  <div>
                    <label className="text-[11px] text-text-muted uppercase tracking-[0.1em] block mb-1">
                      Saved PCA Attachment ({compatiblePcaList.length} compatible)
                    </label>
                    <select
                      aria-label="Saved PCA Attachment"
                      value={pcaExpOverride}
                      onChange={(e) => setPcaExpOverride(e.target.value)}
                      disabled={compatiblePcaList.length === 0}
                      className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-1.5 bg-brand-white disabled:opacity-60"
                    >
                      {compatiblePcaList.length === 0 ? (
                        <option value="auto">None saved for this input (run Module 04 to save)</option>
                      ) : (
                        <>
                          <option value="auto">Auto (latest compatible saved PCA)</option>
                          {compatiblePcaList.map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.experiment_name || `PCA (${p.n_components} comps)`} · {p.n_samples}s
                            </option>
                          ))}
                        </>
                      )}
                    </select>
                  </div>
                  <div>
                    <label className="text-[11px] text-text-muted uppercase tracking-[0.1em] block mb-1">
                      Saved 2D t-SNE Attachment ({compatibleTsneList.length} compatible)
                    </label>
                    <select
                      aria-label="Saved t-SNE Attachment"
                      value={tsneExpOverride}
                      onChange={(e) => setTsneExpOverride(e.target.value)}
                      disabled={compatibleTsneList.length === 0}
                      className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-1.5 bg-brand-white disabled:opacity-60"
                    >
                      {compatibleTsneList.length === 0 ? (
                        <option value="auto">None saved for this input (run Module 05 to save)</option>
                      ) : (
                        <>
                          <option value="auto">Auto (latest compatible saved 2D t-SNE)</option>
                          {compatibleTsneList.map((t) => (
                            <option key={t.id} value={t.id}>
                              {t.experiment_name || `t-SNE p=${t.perplexity}`} · seed {t.random_state}
                            </option>
                          ))}
                        </>
                      )}
                    </select>
                  </div>
                </div>

                {/* Validation / Run Button */}
                {!sampleCountValid && actualSampleCount !== null && (
                  <p className="text-xs text-red-700">
                    At least {minRequiredSamples} samples are required for {algoLabel(algorithm)} (current input has {actualSampleCount}).
                  </p>
                )}

                <div className="pt-2 border-t border-surface-border flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={handleRun}
                    disabled={!canRun}
                    className="inline-flex items-center gap-2 px-6 py-2.5 text-sm font-medium
                               bg-forest-900 text-brand-white rounded-sm hover:bg-forest-800
                               transition-colors duration-150 disabled:opacity-40 disabled:cursor-not-allowed"
                  >
                    {running
                      ? <><SpinnerIcon className="w-4 h-4 animate-spin" />Evaluating Separation…</>
                      : <>Run Evaluation</>}
                  </button>
                  <span className="text-xs text-text-muted">
                    Clusters and metrics run in original {selectedFeatures.length}D sensor space; saved embeddings are attached without recomputation.
                  </span>
                </div>

                {error && (
                  <div className="flex items-start gap-2 px-4 py-3 bg-red-50 border border-red-200 rounded-sm">
                    <WarnIcon className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                    <p className="text-xs text-red-700">{error}</p>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Right Column (2/5): Scientific Guarantees + Saved Evaluation History */}
          <div className="lg:col-span-2 flex flex-col gap-5">
            <div className="border border-surface-border bg-brand-white">
              <div className="px-5 py-4 border-b border-surface-border">
                <h2 className="font-serif text-base text-text-primary">Scientific Protocol</h2>
              </div>
              <div className="p-5 flex flex-col gap-2.5 text-xs text-text-secondary leading-relaxed">
                <ProtocolItem text="Clustering fits strictly on numerical sensor features — sample IDs and botanical labels never enter clustering." />
                <ProtocolItem text="Silhouette, Davies–Bouldin, and Calinski–Harabasz indices are computed in original sensor feature space, never in t-SNE coordinates." />
                <ProtocolItem text="DBSCAN noise points (-1) are excluded from internal validity metrics and shown distinctly." />
                <ProtocolItem text="ARI, NMI, and V-Measure summarize post-hoc cluster–category alignment only — never supervised accuracy." />
              </div>
            </div>

            <SavedEvaluationsPanel
              experiments={filteredHistory}
              totalCount={history.length}
              filter={historyFilter}
              onFilterChange={setHistoryFilter}
              loading={historyLoading}
              deletingId={deletingId}
              activeId={result?.experiment_id ?? null}
              onLoad={handleLoadExperiment}
              onDelete={handleDeleteExperiment}
            />
          </div>
        </div>
      )}

      {/* ═════════════════════════════════════════════════════════════
          EVALUATION RESULTS WORKSPACE
      ═════════════════════════════════════════════════════════════ */}
      {result && alignment && (
        <div ref={resultsRef} className="flex flex-col gap-6 pt-2">

          {/* Loaded experiment notice */}
          {isLoadedExperiment && result.experiment_id && (
            <div className="flex items-start gap-2.5 px-4 py-3 bg-forest-900/[0.06] border border-forest-900/20 rounded-sm">
              <HistoryIcon className="w-4 h-4 text-forest-900 shrink-0 mt-0.5" />
              <div className="text-xs">
                <p className="font-medium text-forest-900">
                  Loaded Saved Evaluation{result.experiment_name ? `: ${result.experiment_name}` : ''}
                </p>
                <p className="text-[11px] text-text-muted font-mono mt-0.5">
                  Restored directly from SQLite ({result.experiment_id}) without recomputing clustering or embeddings.
                </p>
              </div>
            </div>
          )}

          {/* Save & Export Toolbar */}
          <div className="border border-surface-border bg-brand-white px-5 py-4 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
                <input
                  aria-label="Experiment Name"
                  type="text"
                  value={experimentName}
                  onChange={(e) => setExperimentName(e.target.value)}
                  placeholder="Optional experiment name (e.g. E-Tongue K-Means k=2)"
                  className="flex-1 min-w-[220px] text-xs border border-surface-border rounded-sm px-3 py-2
                             bg-brand-white text-text-primary placeholder:text-text-muted focus:outline-none focus:border-forest-900/40"
                />
                <button
                  type="button"
                  onClick={handleSave}
                  disabled={saving || !canRun}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium
                             bg-forest-900 text-brand-white rounded-sm hover:bg-forest-800
                             transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  {saving
                    ? <><SpinnerIcon className="w-3.5 h-3.5 animate-spin" />Saving…</>
                    : <><SaveIcon className="w-3.5 h-3.5" />Save Evaluation</>}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleExportCsv}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-surface-border
                             bg-brand-white text-text-primary rounded-sm hover:border-forest-900/40 transition-colors"
                >
                  <DownloadIcon className="w-3.5 h-3.5" />
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={handleExportJson}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-surface-border
                             bg-brand-white text-text-primary rounded-sm hover:border-forest-900/40 transition-colors"
                >
                  <DownloadIcon className="w-3.5 h-3.5" />
                  Export JSON
                </button>
              </div>
            </div>

            {saveMessage && (
              <p className="text-xs text-forest-900 font-medium">{saveMessage}</p>
            )}
          </div>

          {/* Warnings banner */}
          {result.warnings.length > 0 && (
            <div className="flex flex-col gap-2">
              {result.warnings.map((w, i) => (
                <div key={i} className="flex items-start gap-2.5 px-4 py-3 bg-amber-50 border border-amber-200 rounded-sm">
                  <WarnIcon className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                  <p className="text-xs text-amber-800 leading-relaxed">{w}</p>
                </div>
              ))}
            </div>
          )}

          {/* Alignment note if any */}
          {alignment.alignmentNote && (
            <div className="flex items-start gap-2.5 px-4 py-3 bg-red-50 border border-red-200 rounded-sm">
              <WarnIcon className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
              <p className="text-xs text-red-800">{alignment.alignmentNote}</p>
            </div>
          )}

          {/* D. KPI Summary + Sensor-Space Metrics vs Label-Assisted Metrics */}
          <div className="border border-surface-border bg-brand-white">
            <div className="px-6 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="font-serif text-base text-text-primary">
                  Evaluation Summary — {algoLabel(result.algorithm)}
                </h2>
                <p className="text-xs text-text-muted mt-0.5">
                  {result.source_filename} · {result.preprocessing_summary || 'Raw unscaled input'} · sklearn {result.sklearn_version}
                </p>
              </div>
              <span className="font-mono text-[11px] text-text-muted">
                {Object.entries(result.algorithm_params).map(([k, v]) => `${k}=${String(v)}`).join(' · ')}
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-surface-border border-b border-surface-border">
              <StatCell label="Clusters Found" value={String(result.n_clusters_found)} highlight />
              <StatCell
                label="Noise Samples (-1)"
                value={`${result.n_noise_samples} (${result.noise_percentage.toFixed(1)}%)`}
              />
              <StatCell label="Evaluated Samples" value={`${result.internal_metrics.evaluated_sample_count} / ${result.n_samples}`} />
              <StatCell label="Sensor Dimensions" value={`${result.n_features} features`} />
            </div>

            {/* Side-by-side internal cluster metrics vs label-assisted category metrics */}
            <div className="grid lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-surface-border">
              {/* Unsupervised Cluster Metrics */}
              <div className="p-5 flex flex-col gap-3">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <h3 className="font-serif text-sm text-text-primary">Unsupervised Cluster Validity</h3>
                  <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                                   bg-forest-900/[0.07] text-forest-900 border border-forest-900/20">
                    Original Sensor Space
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-3">
                  <MetricTile
                    label="Silhouette Score"
                    hint="[-1, +1] higher better"
                    value={fmt(result.internal_metrics.silhouette_score)}
                    available={result.internal_metrics.silhouette_score !== null}
                  />
                  <MetricTile
                    label="Davies–Bouldin"
                    hint=">= 0 lower better"
                    value={fmt(result.internal_metrics.davies_bouldin_index)}
                    available={result.internal_metrics.davies_bouldin_index !== null}
                  />
                  <MetricTile
                    label="Calinski–Harabasz"
                    hint=">= 0 higher better"
                    value={fmt(result.internal_metrics.calinski_harabasz_index, 2)}
                    available={result.internal_metrics.calinski_harabasz_index !== null}
                  />
                </div>
                {result.internal_metrics.note && (
                  <p className="text-xs text-text-secondary leading-relaxed">
                    {result.internal_metrics.note}
                  </p>
                )}
              </div>

              {/* Label-Assisted Botanical Category Metrics */}
              <div className="p-5 flex flex-col gap-3 bg-surface-overlay/20">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <h3 className="font-serif text-sm text-text-primary">Botanical Category Separation</h3>
                  <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                                   bg-amber-100/80 text-amber-900 border border-amber-300/70">
                    Label-Assisted Post-Hoc Only
                  </span>
                </div>
                {result.category_evaluation.available ? (
                  <>
                    <div className="grid grid-cols-3 gap-3">
                      <MetricTile
                        label="Category Silhouette"
                        hint={`${result.category_evaluation.n_categories} categories`}
                        value={fmt(result.category_evaluation.silhouette_score)}
                        available={result.category_evaluation.silhouette_score !== null}
                      />
                      <MetricTile
                        label="Category DBI"
                        hint="lower better"
                        value={fmt(result.category_evaluation.davies_bouldin_index)}
                        available={result.category_evaluation.davies_bouldin_index !== null}
                      />
                      <MetricTile
                        label="Category CH"
                        hint="higher better"
                        value={fmt(result.category_evaluation.calinski_harabasz_index, 2)}
                        available={result.category_evaluation.calinski_harabasz_index !== null}
                      />
                    </div>
                    {result.category_evaluation.note && (
                      <p className="text-xs text-text-secondary leading-relaxed">
                        {result.category_evaluation.note}
                      </p>
                    )}
                  </>
                ) : (
                  <div className="px-4 py-4 border border-dashed border-surface-border bg-brand-white rounded-sm text-xs text-text-secondary">
                    <p className="font-medium text-text-primary mb-1">No Botanical Category Labels Present</p>
                    <p>{result.category_evaluation.note || 'Label-assisted category metrics were skipped for this dataset.'}</p>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* B. Category Distribution vs Discovered Cluster Distribution */}
          <DistributionSection result={result} />

          {/* E. Projection Visualizations (PCA & t-SNE by Category vs Cluster) */}
          <div className="border border-surface-border bg-brand-white">
            <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-serif text-base text-text-primary">Projection Visualizations</h2>
                <p className="text-xs text-text-muted mt-0.5">
                  Compatible saved embeddings aligned by <span className="font-mono">sample_id</span>. Clustering was never fit on t-SNE coordinates.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] uppercase tracking-[0.1em] text-text-muted mr-1">Space:</span>
                  <SmallModeBtn active={spaceMode === 'both'} onClick={() => setSpaceMode('both')}>PCA + t-SNE</SmallModeBtn>
                  <SmallModeBtn active={spaceMode === 'pca'} onClick={() => setSpaceMode('pca')}>PCA Only</SmallModeBtn>
                  <SmallModeBtn active={spaceMode === 'tsne'} onClick={() => setSpaceMode('tsne')}>t-SNE Only</SmallModeBtn>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] uppercase tracking-[0.1em] text-text-muted mr-1">Colour:</span>
                  <SmallModeBtn active={colorMode === 'both'} onClick={() => setColorMode('both')}>Category vs Cluster</SmallModeBtn>
                  <SmallModeBtn active={colorMode === 'category'} onClick={() => setColorMode('category')}>Category</SmallModeBtn>
                  <SmallModeBtn active={colorMode === 'cluster'} onClick={() => setColorMode('cluster')}>Cluster</SmallModeBtn>
                </div>
              </div>
            </div>

            {/* Selected Sample Inspector Strip */}
            <SelectedSampleStrip
              record={selectedRecord}
              categoryColumn={result.category_column}
              onClear={() => setSelectedSampleId(null)}
            />

            <div className="p-5 flex flex-col gap-5">
              {(spaceMode === 'both' || spaceMode === 'pca') && (
                <EmbeddingSpaceRow
                  space="pca"
                  result={result}
                  rows={alignment.rows}
                  colorMode={colorMode}
                  selectedSampleId={selectedSampleId}
                  onSelectSample={(sid) => setSelectedSampleId((prev) => (prev === sid ? null : sid))}
                />
              )}

              {(spaceMode === 'both' || spaceMode === 'tsne') && (
                <EmbeddingSpaceRow
                  space="tsne"
                  result={result}
                  rows={alignment.rows}
                  colorMode={colorMode}
                  selectedSampleId={selectedSampleId}
                  onSelectSample={(sid) => setSelectedSampleId((prev) => (prev === sid ? null : sid))}
                />
              )}
            </div>
          </div>

          {/* F. Post-Hoc Cluster–Category Agreement & Contingency Matrix */}
          <ContingencySection result={result} />
        </div>
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   B. Distribution Section
───────────────────────────────────────────────────────────────── */
function DistributionSection({ result }: { result: EvaluationResult }) {
  const clusterEntries = useMemo(() => Object.entries(result.cluster_counts), [result.cluster_counts])
  const categoryEntries = useMemo(
    () => (result.category_evaluation.available ? Object.entries(result.category_evaluation.category_counts) : []),
    [result.category_evaluation]
  )

  const clusterChartData = useMemo(() => [{
    type: 'bar' as const,
    x: clusterEntries.map(([k]) => k),
    y: clusterEntries.map(([, v]) => v),
    marker: {
      color: clusterEntries.map(([name]) => {
        if (name === 'Noise (-1)') return NOISE_COLOR
        const parsed = parseInt(name.replace('Cluster ', ''), 10)
        return clusterColor(Number.isNaN(parsed) ? 0 : parsed)
      }),
    },
    hovertemplate: '<b>%{x}</b><br>Samples: %{y}<extra></extra>',
  }], [clusterEntries])

  const categoryChartData = useMemo(() => [{
    type: 'bar' as const,
    x: categoryEntries.map(([k]) => k),
    y: categoryEntries.map(([, v]) => v),
    marker: {
      color: categoryEntries.map(([name], idx) => categoryColor(name, idx)),
    },
    hovertemplate: '<b>%{x}</b><br>Samples: %{y}<extra></extra>',
  }], [categoryEntries])

  const barLayout = useMemo(() => ({
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, system-ui, sans-serif', size: 11, color: '#4A5E50' },
    margin: { t: 10, r: 16, b: 40, l: 44 },
    yaxis: { title: { text: 'Samples', font: { size: 11 } }, gridcolor: '#D2DCDB', rangemode: 'tozero' as const },
    xaxis: { linecolor: '#D2DCDB' },
    showlegend: false,
  }), [])

  return (
    <div className="grid lg:grid-cols-2 gap-6">
      {/* Known Botanical Category Distribution */}
      <div className="border border-surface-border bg-brand-white">
        <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between gap-2">
          <div>
            <h3 className="font-serif text-sm text-text-primary">Known Botanical Category Distribution</h3>
            <p className="text-[11px] text-text-muted mt-0.5">Metadata only — never passed into clustering</p>
          </div>
          <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                           bg-amber-100/80 text-amber-900 border border-amber-300/70">
            Ground Metadata
          </span>
        </div>
        <div className="p-5">
          {result.category_evaluation.available && categoryEntries.length > 0 ? (
            <>
              <div className="flex flex-wrap gap-3 mb-3">
                {categoryEntries.map(([cat, count], idx) => (
                  <div key={cat} className="flex items-center gap-2 px-3 py-1.5 border border-surface-border rounded-sm text-xs">
                    <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: categoryColor(cat, idx) }} />
                    <span className="font-medium text-text-primary">{cat}</span>
                    <span className="font-mono text-text-muted">
                      {count} ({((count / result.n_samples) * 100).toFixed(1)}%)
                    </span>
                  </div>
                ))}
              </div>
              <PlotlyChart data={categoryChartData} layout={barLayout} style={{ width: '100%', height: 220 }} />
            </>
          ) : (
            <div className="py-10 px-4 text-center border border-dashed border-surface-border rounded-sm">
              <p className="text-xs font-medium text-text-primary mb-1">No Category Column Assigned</p>
              <p className="text-xs text-text-muted">
                This dataset has no botanical category labels; only unsupervised cluster distributions are available.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Discovered Cluster Distribution */}
      <div className="border border-surface-border bg-brand-white">
        <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between gap-2">
          <div>
            <h3 className="font-serif text-sm text-text-primary">Discovered Cluster Distribution</h3>
            <p className="text-[11px] text-text-muted mt-0.5">
              Generated by {algoLabel(result.algorithm)} in sensor feature space
            </p>
          </div>
          <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                           bg-forest-900/[0.07] text-forest-900 border border-forest-900/20">
            Unsupervised Output
          </span>
        </div>
        <div className="p-5">
          <div className="flex flex-wrap gap-3 mb-3">
            {clusterEntries.map(([name, count]) => {
              const cid = name === 'Noise (-1)' ? -1 : parseInt(name.replace('Cluster ', ''), 10)
              return (
                <div key={name} className="flex items-center gap-2 px-3 py-1.5 border border-surface-border rounded-sm text-xs">
                  <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: clusterColor(Number.isNaN(cid) ? 0 : cid) }} />
                  <span className="font-medium text-text-primary">{name}</span>
                  <span className="font-mono text-text-muted">
                    {count} ({((count / result.n_samples) * 100).toFixed(1)}%)
                  </span>
                </div>
              )
            })}
          </div>
          <PlotlyChart data={clusterChartData} layout={barLayout} style={{ width: '100%', height: 220 }} />
        </div>
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   E. Projection Space Row & Shared Scatter Component
───────────────────────────────────────────────────────────────── */
function EmbeddingSpaceRow({
  space, result, rows, colorMode, selectedSampleId, onSelectSample,
}: {
  space:            'pca' | 'tsne'
  result:           EvaluationResult
  rows:             EvaluationSampleRow[]
  colorMode:        ColorMode
  selectedSampleId: string | null
  onSelectSample:   (sid: string) => void
}) {
  const isPca = space === 'pca'
  const att = isPca ? result.embeddings.pca : result.embeddings.tsne

  if (!att.available) {
    return (
      <div className="border border-dashed border-surface-border bg-surface-overlay/25 p-5 rounded-sm">
        <p className="text-xs font-medium text-text-primary mb-1">
          {isPca ? 'PCA Projection' : 't-SNE Projection'} — Compatible Saved Embedding Unavailable
        </p>
        <p className="text-xs text-text-muted leading-relaxed">
          {att.reason ||
            `No compatible saved ${isPca ? 'PCA' : '2D t-SNE'} experiment found for this dataset. Save one in Module ${
              isPca ? '04 (PCA Analysis)' : '05 (t-SNE Analysis)'
            } to visualize projections here without recomputation.`}
        </p>
      </div>
    )
  }

  const modes: ('category' | 'cluster')[] =
    colorMode === 'both' ? ['category', 'cluster'] : [colorMode]

  return (
    <div className={`grid gap-5 ${modes.length === 2 ? 'lg:grid-cols-2' : 'grid-cols-1'}`}>
      {modes.map((m) => (
        <ScatterProjectionCard
          key={`${space}-${m}`}
          space={space}
          colorBy={m}
          result={result}
          rows={rows}
          selectedSampleId={selectedSampleId}
          onSelectSample={onSelectSample}
        />
      ))}
    </div>
  )
}

function ScatterProjectionCard({
  space, colorBy, result, rows, selectedSampleId, onSelectSample,
}: {
  space:            'pca' | 'tsne'
  colorBy:          'category' | 'cluster'
  result:           EvaluationResult
  rows:             EvaluationSampleRow[]
  selectedSampleId: string | null
  onSelectSample:   (sid: string) => void
}) {
  const isPca = space === 'pca'
  const hasCategories = result.category_labels.length > 0

  const xLabel = isPca
    ? `PC1 (${fmt((result.embeddings.pca.explained_variance_ratio[0] ?? 0) * 100, 1)}%)`
    : 't-SNE 1'
  const yLabel = isPca
    ? `PC2 (${fmt((result.embeddings.pca.explained_variance_ratio[1] ?? 0) * 100, 1)}%)`
    : 't-SNE 2'

  const { data, layout } = useMemo(() => {
    const getCoords = (r: EvaluationSampleRow): [number, number] | null => {
      if (isPca && r.pc1 !== null && r.pc2 !== null) return [r.pc1, r.pc2]
      if (!isPca && r.tsne1 !== null && r.tsne2 !== null) return [r.tsne1, r.tsne2]
      return null
    }
    const validRows = rows.filter((r) => getCoords(r) !== null)
    const hasSel = !!selectedSampleId
    const traces: any[] = []

    if (colorBy === 'category') {
      if (hasCategories) {
        const categories = [...new Set(validRows.map((r) => r.category ?? '(missing)'))].sort()
        categories.forEach((cat, idx) => {
          const subset = validRows.filter((r) => (r.category ?? '(missing)') === cat)
          traces.push({
            type: 'scatter' as const,
            mode: 'markers' as const,
            name: cat,
            x: subset.map((r) => getCoords(r)![0]),
            y: subset.map((r) => getCoords(r)![1]),
            text: subset.map((r) => r.sampleId),
            customdata: subset.map((r) => r.sampleId),
            hovertext: subset.map(
              (r) =>
                `<b>${r.sampleId}</b><br>` +
                `${xLabel}: ${getCoords(r)![0].toFixed(4)}<br>` +
                `${yLabel}: ${getCoords(r)![1].toFixed(4)}<br>` +
                `Category: ${cat}<br>` +
                `Cluster: ${r.clusterLabel}`
            ),
            hoverinfo: 'text',
            marker: {
              color: categoryColor(cat, idx),
              size: hasSel ? 8 : 9,
              opacity: hasSel ? 0.35 : 0.88,
              line: { color: '#1C2A22', width: 0.5 },
            },
          })
        })
      } else {
        traces.push({
          type: 'scatter' as const,
          mode: 'markers' as const,
          name: 'Samples (no category)',
          x: validRows.map((r) => getCoords(r)![0]),
          y: validRows.map((r) => getCoords(r)![1]),
          text: validRows.map((r) => r.sampleId),
          customdata: validRows.map((r) => r.sampleId),
          hovertext: validRows.map(
            (r) =>
              `<b>${r.sampleId}</b><br>` +
              `${xLabel}: ${getCoords(r)![0].toFixed(4)}<br>` +
              `${yLabel}: ${getCoords(r)![1].toFixed(4)}<br>` +
              `Category: N/A<br>` +
              `Cluster: ${r.clusterLabel}`
          ),
          hoverinfo: 'text',
          marker: {
            color: '#4A5E50',
            size: hasSel ? 8 : 9,
            opacity: hasSel ? 0.35 : 0.85,
            line: { color: '#1C2A22', width: 0.5 },
          },
        })
      }
    } else {
      const clusterIds = [...new Set(validRows.map((r) => r.clusterId))].sort((a, b) =>
        a === -1 ? 1 : b === -1 ? -1 : a - b
      )
      clusterIds.forEach((cid) => {
        const subset = validRows.filter((r) => r.clusterId === cid)
        const isNoise = cid === -1
        const label = isNoise ? 'Noise (-1)' : `Cluster ${cid}`
        traces.push({
          type: 'scatter' as const,
          mode: 'markers' as const,
          name: label,
          x: subset.map((r) => getCoords(r)![0]),
          y: subset.map((r) => getCoords(r)![1]),
          text: subset.map((r) => r.sampleId),
          customdata: subset.map((r) => r.sampleId),
          hovertext: subset.map(
            (r) =>
              `<b>${r.sampleId}</b><br>` +
              `${xLabel}: ${getCoords(r)![0].toFixed(4)}<br>` +
              `${yLabel}: ${getCoords(r)![1].toFixed(4)}<br>` +
              `Cluster: ${label}<br>` +
              `Category: ${r.category ?? 'N/A'}`
          ),
          hoverinfo: 'text',
          marker: {
            color: clusterColor(cid),
            symbol: isNoise ? 'x' : 'circle',
            size: isNoise ? 9 : (hasSel ? 8 : 9),
            opacity: hasSel ? 0.35 : (isNoise ? 0.95 : 0.88),
            line: { color: '#1C2A22', width: isNoise ? 0.8 : 0.5 },
          },
        })
      })
    }

    if (selectedSampleId) {
      const target = validRows.find((r) => r.sampleId === selectedSampleId)
      const pt = target ? getCoords(target) : null
      if (target && pt) {
        traces.push({
          type: 'scatter' as const,
          mode: 'markers+text' as const,
          name: `Selected: ${target.sampleId}`,
          x: [pt[0]],
          y: [pt[1]],
          text: [target.sampleId],
          textposition: 'top center',
          textfont: { size: 11, color: '#1C2A22', family: 'JetBrains Mono, monospace' },
          customdata: [target.sampleId],
          marker: {
            color: '#F59E0B',
            size: 14,
            opacity: 1,
            line: { color: '#1C2A22', width: 2.5 },
          },
          hoverinfo: 'skip',
        })
      }
    }

    const baseLayout: object = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'Inter, system-ui, sans-serif', size: 11, color: '#4A5E50' },
      margin: { t: 10, r: 16, b: 50, l: 56 },
      showlegend: true,
      legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(255,255,255,0.88)', bordercolor: '#D2DCDB', borderwidth: 1, font: { size: 10 } },
      xaxis: { title: { text: xLabel, font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
      yaxis: { title: { text: yLabel, font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
    }

    return { data: traces, layout: baseLayout }
  }, [rows, isPca, colorBy, hasCategories, selectedSampleId, xLabel, yLabel])

  const handleClick = (pt: PlotlyPointClick) => {
    if (typeof pt.customdata === 'string' && pt.customdata) {
      onSelectSample(pt.customdata)
    }
  }

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-4 py-3 border-b border-surface-border flex items-center justify-between gap-2">
        <div>
          <h4 className="font-serif text-sm text-text-primary">
            {isPca ? 'PCA' : 't-SNE'} — {colorBy === 'category' ? 'Known Botanical Category' : 'Discovered Cluster'}
          </h4>
          <p className="text-[11px] text-text-muted mt-0.5">
            {isPca
              ? `Saved PCA (${result.embeddings.pca.experiment_name || result.embeddings.pca.experiment_id?.slice(0, 8)})`
              : `Saved t-SNE (p=${result.embeddings.tsne.perplexity}, seed=${result.embeddings.tsne.random_state})`}
          </p>
        </div>
        {colorBy === 'category' && !hasCategories && (
          <span className="text-[10px] text-amber-800 bg-amber-50 border border-amber-200 px-2 py-0.5 rounded-sm">
            No category column
          </span>
        )}
      </div>
      <div className="p-3">
        <PlotlyChart
          data={data}
          layout={layout}
          style={{ width: '100%', height: 320 }}
          onPointClick={handleClick}
        />
      </div>
    </div>
  )
}

function SelectedSampleStrip({
  record, categoryColumn, onClear,
}: {
  record:         EvaluationSampleRow | null
  categoryColumn: string | null
  onClear:        () => void
}) {
  if (!record) {
    return (
      <div className="px-5 py-2.5 border-b border-surface-border bg-surface-overlay/25 text-xs text-text-muted">
        Click any scatter point to highlight and inspect that sample&apos;s category, cluster assignment, and projection coordinates.
      </div>
    )
  }

  return (
    <div className="px-5 py-3 border-b border-forest-900/20 bg-forest-900/[0.04] flex flex-wrap items-center justify-between gap-4 text-xs">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Sample ID</p>
          <p className="font-mono font-semibold text-forest-900">{record.sampleId}</p>
        </div>
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">{categoryColumn || 'Botanical Category'}</p>
          <p className="font-mono text-text-primary">{record.category ?? 'N/A'}</p>
        </div>
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Discovered Cluster</p>
          <p className="font-mono text-text-primary">{record.clusterLabel}</p>
        </div>
        {record.pc1 !== null && record.pc2 !== null && (
          <div>
            <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">PCA Coordinates</p>
            <p className="font-mono text-text-primary">({record.pc1.toFixed(4)}, {record.pc2.toFixed(4)})</p>
          </div>
        )}
        {record.tsne1 !== null && record.tsne2 !== null && (
          <div>
            <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">t-SNE Coordinates</p>
            <p className="font-mono text-text-primary">({record.tsne1.toFixed(4)}, {record.tsne2.toFixed(4)})</p>
          </div>
        )}
      </div>
      <button
        type="button"
        onClick={onClear}
        className="px-3 py-1 text-xs border border-forest-900/30 bg-brand-white text-forest-900 rounded-sm hover:bg-forest-900/[0.06]"
      >
        Clear Selection
      </button>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   F. Post-Hoc Cluster–Category Agreement & Contingency Matrix
───────────────────────────────────────────────────────────────── */
function ContingencySection({ result }: { result: EvaluationResult }) {
  const c = result.contingency_analysis

  if (!c.available) {
    return (
      <div className="border border-surface-border bg-brand-white p-6">
        <div className="flex items-center justify-between gap-2 mb-2 flex-wrap">
          <h2 className="font-serif text-base text-text-primary">Post-Hoc Cluster–Category Agreement</h2>
          <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                           bg-surface-overlay text-text-muted border border-surface-border">
            Skipped — No Categories
          </span>
        </div>
        <p className="text-xs text-text-secondary leading-relaxed">
          {c.note || 'No botanical category column is assigned on this dataset, so contingency table and ARI/NMI/V-Measure agreement measures are not applicable.'}
        </p>
      </div>
    )
  }

  const rowTotals = c.matrix.map((row) => row.reduce((acc, v) => acc + v, 0))
  const colTotals = c.category_names.map((_, colIdx) =>
    c.matrix.reduce((acc, row) => acc + (row[colIdx] ?? 0), 0)
  )
  const grandTotal = rowTotals.reduce((a, b) => a + b, 0)

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-serif text-base text-text-primary">Cluster–Category Contingency &amp; Agreement</h2>
          <p className="text-xs text-text-muted mt-0.5">
            Post-hoc descriptive comparison only — not supervised classification accuracy.
          </p>
        </div>
        <span className="px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm
                         bg-amber-100/80 text-amber-900 border border-amber-300/70">
          Post-Hoc Descriptive Agreement
        </span>
      </div>

      {/* Agreement indices strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-surface-border border-b border-surface-border">
        <StatCell label="Adjusted Rand Index (ARI)" value={fmt(c.adjusted_rand_index)} highlight />
        <StatCell label="Normalized Mutual Info (NMI)" value={fmt(c.normalized_mutual_info)} />
        <StatCell label="V-Measure" value={fmt(c.v_measure)} />
        <StatCell label="Homogeneity" value={fmt(c.homogeneity)} />
        <StatCell label="Completeness" value={fmt(c.completeness)} />
      </div>

      {/* Contingency matrix table */}
      <div className="p-5 overflow-x-auto">
        <table className="w-full text-xs border-collapse">
          <thead>
            <tr className="border-b border-surface-border bg-surface-overlay/40">
              <th className="px-4 py-2.5 text-left font-medium text-text-muted">Cluster \ Category</th>
              {c.category_names.map((cat) => (
                <th key={cat} className="px-4 py-2.5 text-right font-medium text-text-primary">{cat}</th>
              ))}
              <th className="px-4 py-2.5 text-right font-medium text-text-muted">Row Total</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-surface-border">
            {c.cluster_names.map((cname, rIdx) => {
              const rTotal = rowTotals[rIdx] || 1
              return (
                <tr key={cname} className="hover:bg-surface-overlay/30">
                  <td className="px-4 py-2.5 font-medium text-text-primary">
                    {cname === 'Noise (-1)'
                      ? <span className="px-1.5 py-0.5 bg-slate-100 border border-slate-300 text-slate-700 rounded-sm font-mono text-[11px]">{cname}</span>
                      : cname}
                  </td>
                  {c.category_names.map((cat, cIdx) => {
                    const count = c.matrix[rIdx]?.[cIdx] ?? 0
                    const pct = ((count / rTotal) * 100).toFixed(0)
                    return (
                      <td key={cat} className="px-4 py-2.5 text-right font-mono text-text-primary">
                        {count}
                        <span className="text-[10px] text-text-muted ml-1">({pct}%)</span>
                      </td>
                    )
                  })}
                  <td className="px-4 py-2.5 text-right font-mono font-medium text-text-muted">{rowTotals[rIdx]}</td>
                </tr>
              )
            })}
            <tr className="border-t-2 border-surface-border bg-surface-overlay/30 font-medium">
              <td className="px-4 py-2.5 text-text-muted">Column Total</td>
              {colTotals.map((t, i) => (
                <td key={i} className="px-4 py-2.5 text-right font-mono text-text-primary">{t}</td>
              ))}
              <td className="px-4 py-2.5 text-right font-mono text-text-primary">{grandTotal}</td>
            </tr>
          </tbody>
        </table>
        {c.note && (
          <p className="text-[11px] text-text-muted mt-3 leading-relaxed">{c.note}</p>
        )}
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Saved Evaluations History Panel
───────────────────────────────────────────────────────────────── */
function SavedEvaluationsPanel({
  experiments, totalCount, filter, onFilterChange,
  loading, deletingId, activeId, onLoad, onDelete,
}: {
  experiments:    EvaluationExperimentSummary[]
  totalCount:     number
  filter:         'all' | ClusteringAlgorithm
  onFilterChange: (f: 'all' | ClusteringAlgorithm) => void
  loading:        boolean
  deletingId:     string | null
  activeId:       string | null
  onLoad:         (id: string) => void
  onDelete:       (id: string) => void
}) {
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between gap-2">
        <h2 className="font-serif text-base text-text-primary">Saved Evaluations</h2>
        {!loading && <span className="text-xs text-text-muted font-mono">{totalCount}</span>}
      </div>

      {totalCount > 0 && (
        <div className="px-4 py-2.5 border-b border-surface-border bg-surface-overlay/25 flex flex-wrap gap-1.5">
          {(['all', 'kmeans', 'agglomerative', 'dbscan'] as const).map((f) => (
            <SmallModeBtn key={f} active={filter === f} onClick={() => onFilterChange(f)}>
              {f === 'all' ? 'All' : algoLabel(f)}
            </SmallModeBtn>
          ))}
        </div>
      )}

      {loading && (
        <div className="p-6 flex justify-center">
          <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
        </div>
      )}

      {!loading && experiments.length === 0 && (
        <div className="p-6 text-center">
          <p className="text-xs text-text-muted">No saved evaluation experiments yet.</p>
          <p className="text-xs text-text-muted mt-1">
            Run an evaluation and click Save Evaluation to restore it later without recomputation.
          </p>
        </div>
      )}

      {!loading && experiments.length > 0 && (
        <ul className="divide-y divide-surface-border max-h-[380px] overflow-y-auto">
          {experiments.map((exp) => {
            const isActive = activeId === exp.id
            const isConfirm = confirmDeleteId === exp.id
            const isDeleting = deletingId === exp.id
            return (
              <li
                key={exp.id}
                onClick={() => { if (!isConfirm) onLoad(exp.id) }}
                className={[
                  'px-5 py-3.5 transition-colors duration-150',
                  !isConfirm ? 'cursor-pointer' : '',
                  isActive ? 'bg-sage-100/60' : 'hover:bg-surface-overlay/50',
                ].join(' ')}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <p className="text-xs font-medium text-text-primary truncate">
                        {exp.experiment_name || exp.source_filename}
                      </p>
                      <span className="px-1.5 py-0.5 text-[10px] font-mono bg-forest-900/[0.06] text-forest-900 rounded-sm shrink-0">
                        {algoLabel(exp.algorithm)}
                      </span>
                    </div>
                    <p className="text-[10px] text-text-muted mt-0.5 truncate">
                      {exp.source_filename} · {exp.input_type === 'raw_dataset' ? 'Raw' : 'Processed'}
                    </p>
                    <p className="text-[10px] text-text-muted mt-0.5 font-mono">
                      {exp.n_clusters_found} clusters
                      {exp.n_noise_samples > 0 ? ` · ${exp.n_noise_samples} noise` : ''} · {exp.n_samples} samples ·{' '}
                      {new Date(exp.created_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}
                    </p>
                  </div>

                  {!isConfirm && (
                    <button
                      type="button"
                      onClick={(e) => { e.stopPropagation(); setConfirmDeleteId(exp.id) }}
                      disabled={isDeleting}
                      className="shrink-0 text-text-muted hover:text-red-600 p-1 transition-colors"
                      aria-label={`Delete evaluation ${exp.experiment_name || exp.id}`}
                    >
                      {isDeleting
                        ? <SpinnerIcon className="w-3.5 h-3.5 animate-spin" />
                        : <TrashIcon className="w-3.5 h-3.5" />}
                    </button>
                  )}
                </div>

                {isConfirm && (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="mt-2.5 p-2.5 bg-red-50/80 border border-red-200 rounded-sm flex flex-col gap-2"
                  >
                    <p className="text-[11px] text-red-800 leading-snug">
                      Delete this evaluation record? Source datasets and PCA/t-SNE experiments remain untouched.
                    </p>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => { setConfirmDeleteId(null); onDelete(exp.id) }}
                        className="px-2.5 py-1 text-[11px] font-medium bg-red-600 text-white rounded-sm hover:bg-red-700"
                      >
                        Confirm Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="px-2.5 py-1 text-[11px] text-text-secondary border border-surface-border bg-brand-white rounded-sm"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Reusable Small UI Atoms & Inline SVG Icons
───────────────────────────────────────────────────────────────── */
function ProcessedConfigStrip({ detail }: { detail: ProcessedDatasetDetail }) {
  const config = (() => { try { return JSON.parse(detail.pipeline_config) } catch { return {} } })()
  const scaling    = config.scaling_method ?? 'none'
  const imputation = config.imputation_strategy ?? 'none'
  const outlier    = config.outlier_action ?? 'keep'
  return (
    <div className="px-3 py-2.5 bg-forest-900/[0.04] border border-forest-900/15 rounded-sm text-xs">
      <p className="text-[10px] font-medium text-forest-900 uppercase tracking-[0.1em] mb-1">Preprocessing Applied</p>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-text-secondary">
        <span><span className="text-text-muted">Scaling: </span><span className="font-mono">{scaling}</span></span>
        <span><span className="text-text-muted">Imputation: </span><span className="font-mono">{imputation}</span></span>
        {outlier !== 'keep' && (
          <span><span className="text-text-muted">Outliers: </span><span className="font-mono">{outlier}</span></span>
        )}
        <span><span className="text-text-muted">Samples: </span><span className="font-mono">{detail.row_count}</span></span>
      </div>
    </div>
  )
}

function MetricTile({ label, hint, value, available }: { label: string; hint: string; value: string; available: boolean }) {
  return (
    <div className="px-3 py-3 border border-surface-border bg-brand-white rounded-sm">
      <p className="text-[11px] font-medium text-text-primary leading-tight">{label}</p>
      <p className="text-[10px] text-text-muted mt-0.5">{hint}</p>
      <p className={`text-base font-mono font-semibold mt-2 ${available ? 'text-forest-900' : 'text-text-muted'}`}>
        {value}
      </p>
    </div>
  )
}

function StatCell({ label, value, highlight = false }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className="px-5 py-3.5">
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className={`text-sm font-medium font-mono ${highlight ? 'text-forest-900' : 'text-text-primary'}`}>{value}</p>
    </div>
  )
}

function TabBtn({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={[
        'px-4 py-2 text-xs font-medium rounded-sm border transition-colors duration-150',
        active
          ? 'bg-forest-900 text-brand-white border-forest-900'
          : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
      ].join(' ')}
    >
      {children}
    </button>
  )
}

function SmallModeBtn({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={[
        'px-2.5 py-1 text-[11px] font-medium rounded-sm border transition-colors',
        active
          ? 'bg-forest-900 text-brand-white border-forest-900'
          : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
      ].join(' ')}
    >
      {children}
    </button>
  )
}

function ProtocolItem({ text }: { text: string }) {
  return (
    <div className="flex items-start gap-2">
      <CheckIcon className="w-3.5 h-3.5 text-forest-900 shrink-0 mt-0.5" />
      <span>{text}</span>
    </div>
  )
}

function SpinnerIcon({ className = '' }: { className?: string }) {
  return (
    <svg className={className} xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" aria-hidden="true">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
    </svg>
  )
}

function WarnIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M8 2L14.5 13.5H1.5L8 2Z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
      <path d="M8 6.5v3M8 11v.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  )
}

function CheckIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M3.5 8.5L6.5 11.5L12.5 4.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function SaveIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="2" y="2" width="12" height="12" rx="1" stroke="currentColor" strokeWidth="1.3" />
      <path d="M5 2v4h6V2M8 9v4" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  )
}

function DownloadIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M8 2v8M5 7l3 3 3-3M2 13h12" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function TrashIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M3 4h10M6 4V2.5a.5.5 0 01.5-.5h3a.5.5 0 01.5.5V4M5 4l.5 9h5l.5-9"
        stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function HistoryIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M2.5 8a5.5 5.5 0 1 0 1.7-3.94M2.5 3v2.5H5"
        stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M8 5v3l2 1.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}
