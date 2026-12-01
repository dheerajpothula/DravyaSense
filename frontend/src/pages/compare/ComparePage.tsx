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
import {
  type CompareResult,
  type CompareSnapshotDetail,
  type CompareSnapshotSummary,
  ApiError as CompareApiError,
  deleteComparisonSnapshot,
  fetchAppVersion,
  getComparisonSnapshot,
  listComparisonSnapshots,
  runComparison,
  saveComparisonSnapshot,
} from '../../api/compare'
import PlotlyChart, { type PlotlyPointClick } from '../../components/PlotlyChart'
import {
  type AlignedSampleRecord,
  buildCombinedCsv,
  buildComparisonMetadataJson,
  validateAndAlignSamples,
} from '../../utils/compareExport'

/* ─────────────────────────────────────────────────────────────────
   Helpers
───────────────────────────────────────────────────────────────── */
function fmt(n: number | null | undefined, decimals = 2): string {
  if (n === null || n === undefined || Number.isNaN(n) || !Number.isFinite(n)) return '—'
  return n.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

function prettyDatasetName(filename: string): string {
  return filename
    .replace(/\.csv$/i, '')
    .replace(/_electronic_tongue/i, ' E-tongue')
    .replace(/_electronic_nose/i,   ' E-nose')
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
    default:         return method ?? 'Unknown'
  }
}

function downloadTextFile(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

/* ─────────────────────────────────────────────────────────────────
   Colour palette — matches PCA and t-SNE pages exactly
───────────────────────────────────────────────────────────────── */
const CATEGORY_COLORS: Record<string, string> = {
  JYHP: '#2D4A3E',
  AYHP: '#C25E3A',
}
const FALLBACK_COLORS = ['#32493F', '#8A9E90', '#C25E3A', '#5A8A7A', '#D2DCDB', '#1C2A22']
function colorFor(label: string, idx: number): string {
  return CATEGORY_COLORS[label] ?? FALLBACK_COLORS[idx % FALLBACK_COLORS.length]
}

/* ─────────────────────────────────────────────────────────────────
   Constants
───────────────────────────────────────────────────────────────── */
const MEASUREMENT_LABELS: Record<string, string> = {
  electronic_tongue: 'Electronic Tongue',
  electronic_nose:   'Electronic Nose',
  chemical_analysis: 'Chemical Analysis',
}

const DEFAULT_TSNE_PERPLEXITY   = 30
const DEFAULT_TSNE_MAX_ITER     = 1000
const DEFAULT_TSNE_RANDOM_STATE = 42
const DEFAULT_TSNE_METRIC       = 'euclidean'
const DEFAULT_TSNE_INIT         = 'pca' as const
const UUID_RE                   = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/* ─────────────────────────────────────────────────────────────────
   Types
───────────────────────────────────────────────────────────────── */
type Phase     = 'idle' | 'configuring' | 'running' | 'results' | 'error'
type InputType = 'raw_dataset' | 'processed_dataset'

interface RestoredSnapshotConfig {
  inputType:         InputType
  processedId:       string | null
  features:          string[]
  pcaNComponents:    number
  tsnePerplexity:    number
  tsneLearningRate:  number
  tsneMaxIter:       number
  tsneRandomState:   number
  tsneMetric:        string
  tsneInit:          'pca' | 'random'
}

/* ─────────────────────────────────────────────────────────────────
   ComparePage — main component
───────────────────────────────────────────────────────────────── */
export default function ComparePage() {
  // ── Dataset list ────────────────────────────────────────────────
  const [datasets,     setDatasets]     = useState<DatasetSummary[]>([])
  const [listLoading,  setListLoading]  = useState(true)
  const [appVersion,   setAppVersion]   = useState<string | null>(null)

  // ── Input selection ─────────────────────────────────────────────
  const [inputType,           setInputType]           = useState<InputType>('processed_dataset')
  const [selectedRawId,       setSelectedRawId]       = useState<string | null>(null)
  const [processedList,       setProcessedList]       = useState<ProcessedDatasetSummary[]>([])
  const [selectedProcessedId, setSelectedProcessedId] = useState<string | null>(null)
  const [processedDetail,     setProcessedDetail]     = useState<ProcessedDatasetDetail | null>(null)
  const [detail,              setDetail]              = useState<DatasetDetail | null>(null)

  // ── Feature selection ───────────────────────────────────────────
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([])

  // ── PCA config ──────────────────────────────────────────────────
  const [pcaNComponents, setPcaNComponents] = useState(2)

  // ── t-SNE config ────────────────────────────────────────────────
  const [tsnePerplexity,   setTsnePerplexity]   = useState(DEFAULT_TSNE_PERPLEXITY)
  const [tsneLrMode,       setTsneLrMode]       = useState<'auto' | 'manual'>('auto')
  const [tsneLearningRate, setTsneLearningRate] = useState(200)
  const [tsneMaxIter,      setTsneMaxIter]      = useState(DEFAULT_TSNE_MAX_ITER)
  const [tsneRandomState,  setTsneRandomState]  = useState(DEFAULT_TSNE_RANDOM_STATE)
  const [tsneMetric,       setTsneMetric]       = useState(DEFAULT_TSNE_METRIC)
  const [tsneInit,         setTsneInit]         = useState<'pca' | 'random'>(DEFAULT_TSNE_INIT)

  // ── Results / phase / sync / export ─────────────────────────────
  const [result,           setResult]           = useState<CompareResult | null>(null)
  const [running,          setRunning]          = useState(false)
  const [error,            setError]            = useState<string | null>(null)
  const [phase,            setPhase]            = useState<Phase>('idle')
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [exportError,      setExportError]      = useState<string | null>(null)

  // ── Snapshot persistence & history ──────────────────────────────
  const [snapshots,          setSnapshots]          = useState<CompareSnapshotSummary[]>([])
  const [snapshotsLoading,   setSnapshotsLoading]   = useState(false)
  const [snapshotName,       setSnapshotName]       = useState('')
  const [savingSnapshot,     setSavingSnapshot]     = useState(false)
  const [saveError,          setSaveError]          = useState<string | null>(null)
  const [saveConfirmedMsg,   setSaveConfirmedMsg]   = useState<string | null>(null)
  const [loadedSnapshot,     setLoadedSnapshot]     = useState<CompareSnapshotDetail | null>(null)
  const [deletingSnapshotId, setDeletingSnapshotId] = useState<string | null>(null)

  // ── Refs ────────────────────────────────────────────────────────
  const resultsSectionRef   = useRef<HTMLDivElement>(null)
  const pendingScrollRef    = useRef(false)
  const restoredConfigRef   = useRef<RestoredSnapshotConfig | null>(null)
  const [searchParams]      = useSearchParams()
  const deepLinkHandledRef  = useRef<string | null>(null)

  useEffect(() => {
    if (!pendingScrollRef.current) return
    pendingScrollRef.current = false
    resultsSectionRef.current?.scrollIntoView({ behavior: 'instant', block: 'start' })
  })

  /* ── Derived values ──────────────────────────────────────────── */
  const sensorColumns = useMemo(() => {
    if (!detail) return []
    const roles: Record<string, string> = JSON.parse(detail.column_roles || '{}')
    return Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c)
  }, [detail])

  const categoryColumns = useMemo(() => {
    if (!detail) return []
    const roles: Record<string, string> = JSON.parse(detail.column_roles || '{}')
    return Object.entries(roles).filter(([, r]) => r === 'category').map(([c]) => c)
  }, [detail])

  const columnUnits = useMemo((): Record<string, string> => {
    if (!detail?.column_units) return {}
    try { return JSON.parse(detail.column_units) } catch { return {} }
  }, [detail])

  const activeProcessed = useMemo(
    () => processedList.find((p) => p.id === selectedProcessedId) ?? null,
    [processedList, selectedProcessedId]
  )

  const actualSampleCount = useMemo(() => {
    if (inputType === 'processed_dataset') {
      return processedDetail?.row_count ?? activeProcessed?.row_count ?? null
    }
    return detail?.row_count ?? null
  }, [inputType, processedDetail, activeProcessed, detail])

  const maxPerplexity = useMemo(() => {
    if (actualSampleCount === null) return 59
    return Math.max(1, actualSampleCount - 1)
  }, [actualSampleCount])

  const maxPcaComponents = useMemo(() => {
    if (actualSampleCount === null || selectedFeatures.length === 0) return 0
    return Math.min(actualSampleCount, selectedFeatures.length)
  }, [actualSampleCount, selectedFeatures.length])

  const hasValidInput = inputType === 'raw_dataset'
    ? !!selectedRawId && !!detail
    : !!selectedProcessedId && processedList.some((p) => p.id === selectedProcessedId)

  const sampleCountValid = actualSampleCount !== null && actualSampleCount >= 2
  const featuresValid    = selectedFeatures.length >= 2
  const pcaBoundsValid   =
    sampleCountValid &&
    featuresValid &&
    maxPcaComponents >= 2 &&
    Number.isInteger(pcaNComponents) &&
    pcaNComponents >= 2 &&
    pcaNComponents <= maxPcaComponents
  const perplexityValid  =
    sampleCountValid &&
    Number.isFinite(tsnePerplexity) &&
    tsnePerplexity >= 1 &&
    tsnePerplexity < (actualSampleCount as number)
  const lrValid          =
    tsneLrMode === 'auto' || (Number.isFinite(tsneLearningRate) && tsneLearningRate > 0)
  const maxIterValid     =
    Number.isInteger(tsneMaxIter) && tsneMaxIter >= 250 && tsneMaxIter <= 2000
  const seedValid        =
    Number.isInteger(tsneRandomState) && tsneRandomState >= 0

  const canRun =
    hasValidInput &&
    sampleCountValid &&
    featuresValid &&
    pcaBoundsValid &&
    perplexityValid &&
    lrValid &&
    maxIterValid &&
    seedValid &&
    !running

  // ── Sample alignment check by unique sample_id (never array index)
  const alignment = useMemo(() => {
    if (!result) return null
    return validateAndAlignSamples(result.pca, result.tsne)
  }, [result])

  const selectedRecord: AlignedSampleRecord | null = useMemo(() => {
    if (!alignment || !alignment.ok || !selectedSampleId) return null
    return alignment.byId.get(selectedSampleId) ?? null
  }, [alignment, selectedSampleId])

  /* ── Load dataset list, snapshots, and app version on mount ──── */
  const refreshSnapshots = useCallback(async () => {
    setSnapshotsLoading(true)
    try {
      const list = await listComparisonSnapshots()
      setSnapshots(list)
    } catch { /* silent */ } finally {
      setSnapshotsLoading(false)
    }
  }, [])

  useEffect(() => {
    const hasDeepLink = !!new URLSearchParams(window.location.search).get('snapshot')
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

    refreshSnapshots()
    fetchAppVersion().then((v) => setAppVersion(v))
  }, [refreshSnapshots])

  /* ── Load detail for raw selection ───────────────────────────── */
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
        const restored = restoredConfigRef.current
        if (restored && restored.inputType === 'raw_dataset') {
          restoredConfigRef.current = null
          setSelectedFeatures(restored.features)
          setPcaNComponents(restored.pcaNComponents)
          setTsnePerplexity(restored.tsnePerplexity)
          setTsneLrMode('manual')
          setTsneLearningRate(restored.tsneLearningRate)
          setTsneMaxIter(restored.tsneMaxIter)
          setTsneRandomState(restored.tsneRandomState)
          setTsneMetric(restored.tsneMetric)
          setTsneInit(restored.tsneInit)
          return
        }
        const roles: Record<string, string> = JSON.parse(d.column_roles || '{}')
        const sensors = Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c)
        setSelectedFeatures(sensors)
        const maxP = Math.max(1, d.row_count - 1)
        setTsnePerplexity((p) =>
          Number.isFinite(p) ? Math.max(1, Math.min(p, maxP)) : Math.min(DEFAULT_TSNE_PERPLEXITY, maxP)
        )
        setPcaNComponents(2)
        setPhase('configuring')
      })
      .catch(() => { if (!cancelled) setPhase('error') })
    return () => { cancelled = true }
  }, [selectedRawId, inputType])

  /* ── Load processed datasets ─────────────────────────────────── */
  useEffect(() => {
    if (inputType !== 'processed_dataset' || !selectedRawId) return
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
        const roles: Record<string, string> = JSON.parse(d.column_roles || '{}')
        const sensors = Object.entries(roles).filter(([, r]) => r === 'sensor').map(([c]) => c)

        const restored = restoredConfigRef.current
        if (restored && restored.inputType === 'processed_dataset' && list.length > 0) {
          const target = (restored.processedId
            ? list.find((p) => p.id === restored.processedId)
            : undefined) ?? list[0]
          setSelectedProcessedId(target.id)
          return
        }

        if (list.length > 0) {
          setSelectedProcessedId(list[0].id)
          const procFeats: string[] = (() => {
            try { return JSON.parse(list[0].selected_features) } catch { return sensors }
          })()
          setSelectedFeatures(procFeats)
          const maxP = Math.max(1, list[0].row_count - 1)
          setTsnePerplexity((p) =>
            Number.isFinite(p) ? Math.max(1, Math.min(p, maxP)) : Math.min(DEFAULT_TSNE_PERPLEXITY, maxP)
          )
          setPcaNComponents(2)
          setPhase('configuring')
        } else {
          restoredConfigRef.current = null
          setSelectedFeatures(sensors)
          setPhase('idle')
        }
      })
      .catch(() => { if (!cancelled) setPhase('error') })
    return () => { cancelled = true }
  }, [inputType, selectedRawId])

  /* ── Update features when processed selection changes ────────── */
  useEffect(() => {
    if (inputType !== 'processed_dataset' || !selectedProcessedId || processedList.length === 0) return
    const proc = processedList.find((p) => p.id === selectedProcessedId)
    if (!proc) return
    let cancelled = false

    const restored = restoredConfigRef.current
    if (restored && restored.inputType === 'processed_dataset' && restored.processedId === selectedProcessedId) {
      restoredConfigRef.current = null
      setSelectedFeatures(restored.features)
      setPcaNComponents(restored.pcaNComponents)
      setTsnePerplexity(restored.tsnePerplexity)
      setTsneLrMode('manual')
      setTsneLearningRate(restored.tsneLearningRate)
      setTsneMaxIter(restored.tsneMaxIter)
      setTsneRandomState(restored.tsneRandomState)
      setTsneMetric(restored.tsneMetric)
      setTsneInit(restored.tsneInit)
      getProcessedDetail(selectedProcessedId)
        .then((d) => { if (!cancelled) setProcessedDetail(d) })
        .catch(() => { if (!cancelled) setProcessedDetail(null) })
      return () => { cancelled = true }
    }

    const feats: string[] = (() => {
      try { return JSON.parse(proc.selected_features) } catch { return [] }
    })()
    setSelectedFeatures(feats)
    setTsnePerplexity((p) => {
      const maxP = Math.max(1, proc.row_count - 1)
      return Number.isFinite(p) ? Math.max(1, Math.min(p, maxP)) : Math.min(DEFAULT_TSNE_PERPLEXITY, maxP)
    })
    getProcessedDetail(selectedProcessedId)
      .then((d) => {
        if (cancelled) return
        setProcessedDetail(d)
        const maxP = Math.max(1, d.row_count - 1)
        setTsnePerplexity((p) =>
          Number.isFinite(p) ? Math.max(1, Math.min(p, maxP)) : Math.min(DEFAULT_TSNE_PERPLEXITY, maxP)
        )
      })
      .catch(() => { if (!cancelled) setProcessedDetail(null) })
    return () => { cancelled = true }
  }, [selectedProcessedId, processedList, inputType])

  /* ── Clamp PCA components when selected features / samples change */
  useEffect(() => {
    if (restoredConfigRef.current) return
    if (maxPcaComponents >= 2) {
      setPcaNComponents((n) => (Number.isFinite(n) ? Math.max(2, Math.min(n, maxPcaComponents)) : 2))
    }
  }, [maxPcaComponents])

  /* ── Run comparison (transient) ──────────────────────────────── */
  const handleRun = useCallback(async () => {
    if (!canRun) return
    const inputId = inputType === 'raw_dataset' ? selectedRawId : selectedProcessedId
    if (!inputId) return
    setRunning(true)
    setError(null)
    setExportError(null)
    setSaveError(null)
    setSaveConfirmedMsg(null)
    setLoadedSnapshot(null)
    setSelectedSampleId(null)
    setPhase('running')

    try {
      const r = await runComparison({
        input_type:              inputType,
        input_id:                inputId,
        feature_columns:         selectedFeatures.length > 0 ? selectedFeatures : null,
        pca_n_components:        pcaNComponents,
        tsne_perplexity:         tsnePerplexity,
        tsne_learning_rate:      tsneLrMode === 'auto' ? 'auto' : tsneLearningRate,
        tsne_max_iter:           tsneMaxIter,
        tsne_random_state:       tsneRandomState,
        tsne_metric:             tsneMetric,
        tsne_init:               tsneInit,
        tsne_early_exaggeration: 12.0,
      })
      setResult(r)
      pendingScrollRef.current = true
      setPhase('results')
    } catch (err) {
      const msg = err instanceof CompareApiError ? err.message : 'Comparison failed.'
      setError(msg)
      setPhase('error')
    } finally {
      setRunning(false)
    }
  }, [
    canRun, inputType, selectedRawId, selectedProcessedId, selectedFeatures,
    pcaNComponents, tsnePerplexity, tsneLrMode, tsneLearningRate,
    tsneMaxIter, tsneRandomState, tsneMetric, tsneInit,
  ])

  /* ── Save comparison snapshot ────────────────────────────────── */
  const handleSaveSnapshot = useCallback(async () => {
    if (!result) return
    const trimmedName = snapshotName.trim()
    if (!trimmedName) {
      setSaveError('Enter a comparison name before saving.')
      return
    }
    if (!alignment || !alignment.ok) {
      setSaveError(alignment && !alignment.ok ? alignment.error : 'Cannot save: invalid sample alignment.')
      return
    }

    setSavingSnapshot(true)
    setSaveError(null)
    setSaveConfirmedMsg(null)
    try {
      const saved = await saveComparisonSnapshot({
        snapshot_name:           trimmedName,
        input_type:              result.pca.input_type,
        input_id:                result.pca.input_id,
        feature_columns:         result.pca.feature_columns,
        pca_experiment_id:       result.pca.experiment_id ?? null,
        tsne_experiment_id:      result.tsne.experiment_id ?? null,
        pca_n_components:        result.pca.n_components,
        tsne_n_components:       result.tsne.n_components,
        tsne_perplexity:         result.tsne.perplexity,
        tsne_learning_rate:      result.tsne.learning_rate,
        tsne_early_exaggeration: result.tsne.early_exaggeration,
        tsne_max_iter:           result.tsne.max_iter,
        tsne_random_state:       result.tsne.random_state,
        tsne_metric:             result.tsne.metric,
        tsne_init:               result.tsne.init === 'random' ? 'random' : 'pca',
      })
      setLoadedSnapshot(saved)
      setResult({ pca: saved.pca, tsne: saved.tsne })
      setSaveConfirmedMsg(`Saved comparison snapshot "${saved.snapshot_name ?? saved.id}".`)
      await refreshSnapshots()
    } catch (err) {
      const msg = err instanceof CompareApiError ? err.message : 'Failed to save comparison snapshot.'
      setSaveError(msg)
    } finally {
      setSavingSnapshot(false)
    }
  }, [result, snapshotName, alignment, refreshSnapshots])

  /* ── Open saved comparison snapshot (NO recomputation) ───────── */
  const handleOpenSnapshot = useCallback(async (id: string) => {
    setRunning(true)
    setError(null)
    setExportError(null)
    setSaveError(null)
    setSaveConfirmedMsg(null)
    setSelectedSampleId(null)

    try {
      const snap = await getComparisonSnapshot(id)
      setLoadedSnapshot(snap)
      setResult({ pca: snap.pca, tsne: snap.tsne })
      setSnapshotName(snap.snapshot_name ?? '')
      pendingScrollRef.current = true
      setPhase('results')

      // Restore original comparison configuration into controls without rerunning
      restoredConfigRef.current = {
        inputType:        snap.input_type,
        processedId:      snap.input_type === 'processed_dataset' ? snap.input_id : null,
        features:         snap.feature_columns,
        pcaNComponents:   snap.pca.n_components,
        tsnePerplexity:   snap.tsne.perplexity,
        tsneLearningRate: snap.tsne.learning_rate,
        tsneMaxIter:      snap.tsne.max_iter,
        tsneRandomState:  snap.tsne.random_state,
        tsneMetric:       snap.tsne.metric,
        tsneInit:         snap.tsne.init === 'random' ? 'random' : 'pca',
      }
      setInputType(snap.input_type)
      if (snap.input_type === 'raw_dataset') {
        setSelectedRawId(snap.input_id)
      } else if (snap.source_dataset_id) {
        setSelectedRawId(snap.source_dataset_id)
      }
    } catch (err) {
      const msg = err instanceof CompareApiError ? err.message : 'Could not reopen comparison snapshot.'
      setError(msg)
      setPhase('error')
    } finally {
      setRunning(false)
    }
  }, [])

  /* ── Deep-link reopen via ?snapshot=<uuid> (NO recalculation) ── */
  const deepLinkSnapId = searchParams.get('snapshot')
  useEffect(() => {
    if (!deepLinkSnapId || deepLinkHandledRef.current === deepLinkSnapId) return
    deepLinkHandledRef.current = deepLinkSnapId
    if (!UUID_RE.test(deepLinkSnapId)) {
      setError(`Invalid comparison snapshot identifier "${deepLinkSnapId}" in URL.`)
      setPhase('error')
      return
    }
    handleOpenSnapshot(deepLinkSnapId)
  }, [deepLinkSnapId, handleOpenSnapshot])

  /* ── Delete comparison snapshot (keeps PCA/t-SNE experiments) ── */
  const handleDeleteSnapshot = useCallback(async (id: string) => {
    setDeletingSnapshotId(id)
    try {
      await deleteComparisonSnapshot(id)
      if (loadedSnapshot?.id === id) {
        setLoadedSnapshot(null)
        setSaveConfirmedMsg(null)
      }
      await refreshSnapshots()
    } catch (err) {
      const msg = err instanceof CompareApiError ? err.message : 'Could not delete snapshot.'
      setError(msg)
    } finally {
      setDeletingSnapshotId(null)
    }
  }, [loadedSnapshot, refreshSnapshots])

  /* ── Exports ─────────────────────────────────────────────────── */
  const handleExportCsv = useCallback(() => {
    if (!result) return
    setExportError(null)
    try {
      const csv = buildCombinedCsv(result.pca, result.tsne)
      const base = result.pca.source_filename.replace(/\.[^.]+$/, '')
      downloadTextFile(`comparison_${base}_coordinates.csv`, csv, 'text/csv;charset=utf-8;')
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Combined CSV export failed.')
    }
  }, [result])

  const handleExportMetadataJson = useCallback(() => {
    if (!result) return
    setExportError(null)
    if (!alignment || !alignment.ok) {
      setExportError(alignment && !alignment.ok ? alignment.error : 'Cannot export metadata: alignment check failed.')
      return
    }
    const parsedProcCfg: Record<string, unknown> | null = (() => {
      if (loadedSnapshot?.preprocessing_config) return loadedSnapshot.preprocessing_config
      if (result.pca.input_type === 'processed_dataset' && processedDetail?.pipeline_config) {
        try { return JSON.parse(processedDetail.pipeline_config) as Record<string, unknown> } catch { return null }
      }
      return null
    })()

    const datasetId =
      loadedSnapshot?.source_dataset_id ??
      (result.pca.input_type === 'raw_dataset'
        ? result.pca.input_id
        : processedDetail?.source_dataset_id ?? selectedRawId)

    const payload = buildComparisonMetadataJson({
      pca:                 result.pca,
      tsne:                result.tsne,
      alignedSampleCount:  alignment.records.length,
      datasetId:           datasetId ?? null,
      preprocessingConfig: parsedProcCfg,
      snapshotId:          loadedSnapshot?.id ?? null,
      comparisonName:      loadedSnapshot?.snapshot_name ?? (snapshotName.trim() || null),
      appVersion,
    })

    const base = result.pca.source_filename.replace(/\.[^.]+$/, '')
    downloadTextFile(
      `comparison_${base}_metadata.json`,
      JSON.stringify(payload, null, 2),
      'application/json;charset=utf-8;',
    )
  }, [result, alignment, loadedSnapshot, processedDetail, selectedRawId, snapshotName, appVersion])

  const toggleFeature = (col: string) =>
    setSelectedFeatures((prev) => prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col])
  const toggleAll = () =>
    setSelectedFeatures(selectedFeatures.length === sensorColumns.length ? [] : [...sensorColumns])

  const handleReconfigure = () => {
    setResult(null)
    setLoadedSnapshot(null)
    setSelectedSampleId(null)
    setExportError(null)
    setSaveError(null)
    setSaveConfirmedMsg(null)
    setPhase('configuring')
  }

  /* ── Render ──────────────────────────────────────────────────── */
  return (
    <div className="flex flex-col gap-8">

      {/* Page header */}
      <div className="pb-6 border-b border-surface-border">
        <p className="eyebrow mb-3">
          <span className="w-5 h-px bg-text-muted inline-block" />
          Module 06
        </p>
        <h1 className="font-serif text-display-sm text-text-primary mb-2 leading-tight">
          PCA vs t-SNE Comparison
        </h1>
        <p className="text-text-secondary text-sm leading-relaxed max-w-xl">
          Side-by-side projection of the same feature matrix using both algorithms.
          Both runs use identical samples, features and preprocessing — ensuring
          any visual differences reflect algorithmic properties, not data inconsistencies.
        </p>
      </div>

      {listLoading && (
        <div className="border border-surface-border bg-brand-white p-8 flex items-center justify-center gap-3">
          <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
          <p className="text-sm text-text-secondary">Loading datasets…</p>
        </div>
      )}

      {running && !result && (
        <div className="border border-surface-border bg-brand-white p-6 flex items-center gap-3">
          <SpinnerIcon className="w-4 h-4 animate-spin text-forest-900" />
          <p className="text-sm text-text-secondary">Loading saved comparison snapshot…</p>
        </div>
      )}

      {!listLoading && datasets.length > 0 && (
        <div className="grid lg:grid-cols-5 gap-6">

          {/* Left: config (3/5) */}
          <div className="lg:col-span-3 flex flex-col gap-5">
            <InputSelector
              inputType={inputType}
              onInputType={(t) => {
                restoredConfigRef.current = null
                setInputType(t)
                setResult(null)
                setLoadedSnapshot(null)
                setSelectedSampleId(null)
                setError(null)
                setPhase(t === 'raw_dataset' && detail ? 'configuring' : 'idle')
              }}
              datasets={datasets}
              selectedRawId={selectedRawId}
              onSelectRaw={(id) => {
                restoredConfigRef.current = null
                setResult(null)
                setLoadedSnapshot(null)
                setSelectedSampleId(null)
                setSelectedRawId(id)
              }}
              processedList={processedList}
              selectedProcessedId={selectedProcessedId}
              onSelectProcessed={(id) => {
                restoredConfigRef.current = null
                setResult(null)
                setLoadedSnapshot(null)
                setSelectedSampleId(null)
                setSelectedProcessedId(id)
              }}
            />

            {phase !== 'results' && detail && (inputType === 'raw_dataset' || hasValidInput) && (
              <ConfigPanel
                sensorColumns={sensorColumns}
                selectedFeatures={selectedFeatures}
                columnUnits={columnUnits}
                categoryColumns={categoryColumns}
                inputType={inputType}
                processedDetail={processedDetail}
                actualSampleCount={actualSampleCount}
                pcaNComponents={pcaNComponents}
                maxPcaComponents={maxPcaComponents}
                pcaBoundsValid={pcaBoundsValid}
                tsnePerplexity={tsnePerplexity}
                maxPerplexity={maxPerplexity}
                perplexityValid={perplexityValid}
                tsneLrMode={tsneLrMode}
                tsneLearningRate={tsneLearningRate}
                lrValid={lrValid}
                tsneMaxIter={tsneMaxIter}
                maxIterValid={maxIterValid}
                tsneRandomState={tsneRandomState}
                seedValid={seedValid}
                tsneMetric={tsneMetric}
                tsneInit={tsneInit}
                canRun={canRun}
                running={running}
                onToggleFeature={toggleFeature}
                onToggleAll={toggleAll}
                onPcaNComponents={setPcaNComponents}
                onTsnePerplexity={setTsnePerplexity}
                onTsneLrMode={setTsneLrMode}
                onTsneLearningRate={setTsneLearningRate}
                onTsneMaxIter={setTsneMaxIter}
                onTsneRandomState={setTsneRandomState}
                onTsneMetric={setTsneMetric}
                onTsneInit={setTsneInit}
                onRun={handleRun}
              />
            )}

            {error && (
              <div className="flex items-start gap-2 px-4 py-3 bg-red-50 border border-red-200 rounded-sm">
                <WarnIcon className="w-4 h-4 text-red-500 shrink-0 mt-0.5" />
                <p className="text-sm text-red-700">{error}</p>
              </div>
            )}
          </div>

          {/* Right: algorithm summary + saved comparison snapshots (2/5) */}
          <div className="lg:col-span-2 flex flex-col gap-5">
            <AlgorithmSummaryPanel
              phase={phase}
              result={result}
              onReconfigure={handleReconfigure}
            />
            <SavedSnapshotsPanel
              snapshots={snapshots}
              loading={snapshotsLoading}
              deletingId={deletingSnapshotId}
              activeSnapshotId={loadedSnapshot?.id ?? null}
              onOpen={handleOpenSnapshot}
              onDelete={handleDeleteSnapshot}
            />
          </div>
        </div>
      )}

      {phase === 'results' && result && (
        <div ref={resultsSectionRef}>
          <ComparisonResults
            result={result}
            alignment={alignment}
            selectedSampleId={selectedSampleId}
            selectedRecord={selectedRecord}
            loadedSnapshot={loadedSnapshot}
            snapshotName={snapshotName}
            savingSnapshot={savingSnapshot}
            saveError={saveError}
            saveConfirmedMsg={saveConfirmedMsg}
            exportError={exportError}
            onSnapshotNameChange={setSnapshotName}
            onSaveSnapshot={handleSaveSnapshot}
            onSelectSample={setSelectedSampleId}
            onClearSample={() => setSelectedSampleId(null)}
            onExportCsv={handleExportCsv}
            onExportJson={handleExportMetadataJson}
            onReconfigure={handleReconfigure}
          />
        </div>
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   InputSelector
───────────────────────────────────────────────────────────────── */
function InputSelector({
  inputType, onInputType,
  datasets, selectedRawId, onSelectRaw,
  processedList, selectedProcessedId, onSelectProcessed,
}: {
  inputType:             InputType
  onInputType:           (t: InputType) => void
  datasets:              DatasetSummary[]
  selectedRawId:         string | null
  onSelectRaw:           (id: string) => void
  processedList:         ProcessedDatasetSummary[]
  selectedProcessedId:   string | null
  onSelectProcessed:     (id: string) => void
}) {
  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border">
        <h2 className="font-serif text-base text-text-primary">Select Input Data</h2>
      </div>
      <div className="p-5 flex flex-col gap-4">
        <div className="flex gap-2">
          <TabBtn active={inputType === 'processed_dataset'} onClick={() => onInputType('processed_dataset')}>
            Processed Dataset
          </TabBtn>
          <TabBtn active={inputType === 'raw_dataset'} onClick={() => onInputType('raw_dataset')}>
            Raw Dataset
          </TabBtn>
        </div>

        {inputType === 'raw_dataset' && (
          <>
            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                Dataset
              </label>
              <select
                value={selectedRawId ?? ''}
                onChange={(e) => onSelectRaw(e.target.value)}
                className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                           rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 cursor-pointer"
              >
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.original_filename} — {ds.row_count} rows · {ds.sensor_column_count} variables
                    {ds.measurement_type ? ` · ${MEASUREMENT_LABELS[ds.measurement_type] ?? ds.measurement_type}` : ''}
                  </option>
                ))}
              </select>
            </div>
            <div className="px-3 py-2 bg-amber-50/60 border border-amber-200/60 rounded-sm text-xs text-amber-800">
              <span className="font-medium">Note: </span>
              Raw datasets are not scaled. For scientifically comparable projections
              use a preprocessed (scaled) dataset so both algorithms receive the same
              normalised feature space.
            </div>
          </>
        )}

        {inputType === 'processed_dataset' && (
          <>
            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                Source Dataset
              </label>
              <select
                value={selectedRawId ?? ''}
                onChange={(e) => onSelectRaw(e.target.value)}
                className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                           rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 cursor-pointer"
              >
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.original_filename} — {ds.row_count} rows · {ds.sensor_column_count} variables
                    {ds.measurement_type ? ` · ${MEASUREMENT_LABELS[ds.measurement_type] ?? ds.measurement_type}` : ''}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">
                Processed Version
              </label>
              <select
                value={selectedProcessedId ?? ''}
                onChange={(e) => onSelectProcessed(e.target.value)}
                disabled={processedList.length === 0}
                className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                           rounded-sm px-3 py-2 focus:outline-none focus:border-forest-900/40 cursor-pointer
                           disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {processedList.length === 0 ? (
                  <option value="">No processed datasets available — run Preprocessing Studio first</option>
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

            {processedList.length === 0 && (
              <p className="text-xs text-amber-700">
                Process this dataset in Preprocessing Studio to create a scaled input, or select another source dataset above.
              </p>
            )}
          </>
        )}
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   ConfigPanel
───────────────────────────────────────────────────────────────── */
function ConfigPanel({
  sensorColumns, selectedFeatures, columnUnits, categoryColumns,
  inputType, processedDetail, actualSampleCount,
  pcaNComponents, maxPcaComponents, pcaBoundsValid,
  tsnePerplexity, maxPerplexity, perplexityValid,
  tsneLrMode, tsneLearningRate, lrValid,
  tsneMaxIter, maxIterValid,
  tsneRandomState, seedValid,
  tsneMetric, tsneInit,
  canRun, running,
  onToggleFeature, onToggleAll,
  onPcaNComponents,
  onTsnePerplexity, onTsneLrMode, onTsneLearningRate,
  onTsneMaxIter, onTsneRandomState, onTsneMetric, onTsneInit,
  onRun,
}: {
  sensorColumns:     string[]
  selectedFeatures:  string[]
  columnUnits:       Record<string, string>
  categoryColumns:   string[]
  inputType:         InputType
  processedDetail:   ProcessedDatasetDetail | null
  actualSampleCount: number | null
  pcaNComponents:    number
  maxPcaComponents:  number
  pcaBoundsValid:    boolean
  tsnePerplexity:    number
  maxPerplexity:     number
  perplexityValid:   boolean
  tsneLrMode:        'auto' | 'manual'
  tsneLearningRate:  number
  lrValid:           boolean
  tsneMaxIter:       number
  maxIterValid:      boolean
  tsneRandomState:   number
  seedValid:         boolean
  tsneMetric:        string
  tsneInit:          'pca' | 'random'
  canRun:            boolean
  running:           boolean
  onToggleFeature:   (col: string) => void
  onToggleAll:       () => void
  onPcaNComponents:  (n: number) => void
  onTsnePerplexity:  (v: number) => void
  onTsneLrMode:      (m: 'auto' | 'manual') => void
  onTsneLearningRate:(v: number) => void
  onTsneMaxIter:     (v: number) => void
  onTsneRandomState: (v: number) => void
  onTsneMetric:      (v: string) => void
  onTsneInit:        (v: 'pca' | 'random') => void
  onRun:             () => void
}) {
  const allSelected   = selectedFeatures.length === sensorColumns.length
  const sampleLabel   = actualSampleCount ?? '—'
  const sliderMaxPca  = Math.max(2, maxPcaComponents)

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border">
        <h3 className="font-serif text-base text-text-primary">Comparison Configuration</h3>
      </div>
      <div className="p-5 flex flex-col gap-6">

        {inputType === 'raw_dataset' && (
          <div className="px-3 py-2 bg-surface-overlay/40 border border-surface-border rounded-sm text-xs text-text-secondary">
            <span className="text-text-muted">Note: </span>
            Raw dataset — PCA centres features; t-SNE is distance-sensitive and
            unscaled variables with large ranges will dominate the embedding.
          </div>
        )}
        {inputType === 'processed_dataset' && processedDetail && (
          <ProcessedConfigStrip detail={processedDetail} />
        )}

        {/* Shared feature selection */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <p className="text-xs font-medium text-text-muted uppercase tracking-[0.1em]">
              Shared Measurement Variables ({selectedFeatures.length}/{sensorColumns.length})
            </p>
            <button onClick={onToggleAll}
              className="text-xs text-text-muted hover:text-text-primary underline underline-offset-2">
              {allSelected ? 'Deselect all' : 'Select all'}
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            {sensorColumns.map((col) => {
              const checked = selectedFeatures.includes(col)
              const unit    = columnUnits[col]
              return (
                <button key={col} onClick={() => onToggleFeature(col)}
                  className={[
                    'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm border',
                    'text-xs font-mono transition-colors duration-150',
                    checked
                      ? 'bg-forest-900 text-brand-white border-forest-900'
                      : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
                  ].join(' ')}>
                  {col}
                  {unit && (
                    <span className={`text-[9px] ${checked ? 'text-brand-white/70' : 'text-text-muted'}`}>{unit}</span>
                  )}
                </button>
              )
            })}
          </div>
          {categoryColumns.length > 0 && (
            <p className="text-xs text-text-muted mt-2">
              Category column(s) ({categoryColumns.join(', ')}) colour the scatter plots
              but are never entered into either algorithm's feature matrix.
            </p>
          )}
          {selectedFeatures.length < 2 && (
            <p className="text-xs text-red-700 mt-1.5">
              Select at least 2 measurement variables to run PCA and t-SNE.
            </p>
          )}
          {actualSampleCount !== null && actualSampleCount < 2 && (
            <p className="text-xs text-red-700 mt-1.5">
              At least 2 samples are required for comparison (current input has {actualSampleCount}).
            </p>
          )}
        </div>

        <div className="border-t border-surface-border" />

        {/* PCA config */}
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-2">
            <AlgoTag algo="PCA" />
            <p className="text-xs font-medium text-text-primary">Principal Components</p>
          </div>
          <div>
            <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-2">
              Number of Components
              <span className="normal-case font-normal ml-1">
                (2–{maxPcaComponents >= 2 ? maxPcaComponents : '—'}, min of {sampleLabel} samples and {selectedFeatures.length} selected variables)
              </span>
            </label>
            <div className="flex items-center gap-3">
              <input type="range" min={2} max={sliderMaxPca} step={1}
                disabled={maxPcaComponents < 2}
                value={Math.max(2, Math.min(Number.isFinite(pcaNComponents) ? pcaNComponents : 2, sliderMaxPca))}
                onChange={(e) => onPcaNComponents(parseInt(e.target.value, 10))}
                className="flex-1 accent-forest-900 disabled:opacity-40" />
              <input type="number" min={2} max={sliderMaxPca} step={1}
                disabled={maxPcaComponents < 2}
                value={Number.isNaN(pcaNComponents) ? '' : pcaNComponents}
                onChange={(e) => {
                  const raw = e.target.value.trim()
                  onPcaNComponents(raw === '' ? Number.NaN : Number(raw))
                }}
                className={[
                  'w-16 text-sm border rounded-sm px-2 py-1.5 bg-brand-white text-text-primary text-center font-mono focus:outline-none',
                  pcaBoundsValid || maxPcaComponents < 2
                    ? 'border-surface-border focus:border-forest-900/40'
                    : 'border-red-400 focus:border-red-500',
                ].join(' ')} />
              <span className="text-xs text-text-muted">max {maxPcaComponents}</span>
            </div>
            {maxPcaComponents >= 2 && !pcaBoundsValid && (
              <p className="text-xs text-red-700 mt-1.5">
                PCA components must be an integer between 2 and {maxPcaComponents}.
              </p>
            )}
            <p className="text-[11px] text-text-muted mt-1">
              Comparison scatter uses PC1 vs PC2. Additional components are computed but not shown here.
            </p>
          </div>
        </div>

        <div className="border-t border-surface-border" />

        {/* t-SNE config */}
        <div className="flex flex-col gap-4">
          <div className="flex items-center gap-2">
            <AlgoTag algo="t-SNE" />
            <p className="text-xs font-medium text-text-primary">Embedding Hyperparameters</p>
          </div>

          <div>
            <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-2">
              Perplexity <span className="normal-case font-normal ml-1">(must be &lt; {sampleLabel} samples)</span>
            </label>
            <div className="flex items-center gap-3">
              <input type="range" min={1} max={maxPerplexity} step={1}
                disabled={actualSampleCount !== null && actualSampleCount < 2}
                value={Math.max(1, Math.min(Number.isFinite(tsnePerplexity) ? tsnePerplexity : 1, maxPerplexity))}
                onChange={(e) => onTsnePerplexity(parseInt(e.target.value, 10))}
                className="flex-1 accent-forest-900 disabled:opacity-40" />
              <input type="number" min={1} max={maxPerplexity} step={1}
                disabled={actualSampleCount !== null && actualSampleCount < 2}
                value={Number.isNaN(tsnePerplexity) ? '' : tsnePerplexity}
                onChange={(e) => {
                  const raw = e.target.value.trim()
                  onTsnePerplexity(raw === '' ? Number.NaN : Number(raw))
                }}
                className={[
                  'w-16 text-sm border rounded-sm px-2 py-1.5 bg-brand-white text-text-primary text-center font-mono focus:outline-none',
                  perplexityValid
                    ? 'border-surface-border focus:border-forest-900/40'
                    : 'border-red-400 focus:border-red-500',
                ].join(' ')} />
              <span className="text-xs text-text-muted">max {maxPerplexity}</span>
            </div>
            {!perplexityValid && actualSampleCount !== null && actualSampleCount >= 2 && (
              <p className="text-xs text-red-700 mt-1.5">
                Perplexity must be between 1 and {maxPerplexity} (strictly less than {actualSampleCount} samples).
              </p>
            )}
            <p className="text-[11px] text-text-muted mt-1">Typical range: 5–50. Controls effective neighbourhood size.</p>
          </div>

          <div>
            <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-2">Learning Rate</label>
            <div className="flex gap-2 mb-2">
              <TabBtn active={tsneLrMode === 'auto'}   onClick={() => onTsneLrMode('auto')}>Auto</TabBtn>
              <TabBtn active={tsneLrMode === 'manual'} onClick={() => onTsneLrMode('manual')}>Manual</TabBtn>
            </div>
            {tsneLrMode === 'auto' ? (
              <p className="text-xs text-text-muted">Resolved as max(n_samples / 48, 50). Reported in results.</p>
            ) : (
              <>
                <input type="number" min={1} max={10000} step={10}
                  value={Number.isNaN(tsneLearningRate) ? '' : tsneLearningRate}
                  onChange={(e) => {
                    const raw = e.target.value.trim()
                    onTsneLearningRate(raw === '' ? Number.NaN : Number(raw))
                  }}
                  className={[
                    'w-28 text-sm border rounded-sm px-3 py-1.5 bg-brand-white text-text-primary text-center font-mono focus:outline-none',
                    lrValid
                      ? 'border-surface-border focus:border-forest-900/40'
                      : 'border-red-400 focus:border-red-500',
                  ].join(' ')} />
                {!lrValid && (
                  <p className="text-xs text-red-700 mt-1.5">Learning rate must be a positive number.</p>
                )}
              </>
            )}
          </div>

          <div>
            <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-2">Max Iterations</label>
            <div className="flex items-center gap-3">
              <input type="range" min={250} max={2000} step={50}
                value={Math.max(250, Math.min(Number.isFinite(tsneMaxIter) ? tsneMaxIter : 1000, 2000))}
                onChange={(e) => onTsneMaxIter(parseInt(e.target.value, 10))}
                className="flex-1 accent-forest-900" />
              <input type="number" min={250} max={2000} step={50}
                value={Number.isNaN(tsneMaxIter) ? '' : tsneMaxIter}
                onChange={(e) => {
                  const raw = e.target.value.trim()
                  onTsneMaxIter(raw === '' ? Number.NaN : Number(raw))
                }}
                className={[
                  'w-20 text-sm border rounded-sm px-2 py-1.5 bg-brand-white text-text-primary text-center font-mono focus:outline-none',
                  maxIterValid
                    ? 'border-surface-border focus:border-forest-900/40'
                    : 'border-red-400 focus:border-red-500',
                ].join(' ')} />
            </div>
            {!maxIterValid && (
              <p className="text-xs text-red-700 mt-1.5">Max iterations must be an integer between 250 and 2000.</p>
            )}
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">Random Seed</label>
              <input type="number" min={0} step={1}
                value={Number.isNaN(tsneRandomState) ? '' : tsneRandomState}
                onChange={(e) => {
                  const raw = e.target.value.trim()
                  onTsneRandomState(raw === '' ? Number.NaN : Number(raw))
                }}
                className={[
                  'w-full text-sm border rounded-sm px-2 py-1.5 bg-brand-white text-text-primary text-center font-mono focus:outline-none',
                  seedValid
                    ? 'border-surface-border focus:border-forest-900/40'
                    : 'border-red-400 focus:border-red-500',
                ].join(' ')} />
              {!seedValid && (
                <p className="text-[11px] text-red-700 mt-1">Seed must be &ge; 0.</p>
              )}
            </div>
            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">Metric</label>
              <select value={tsneMetric} onChange={(e) => onTsneMetric(e.target.value)}
                className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                           rounded-sm px-2 py-1.5 focus:outline-none focus:border-forest-900/40 cursor-pointer">
                <option value="euclidean">Euclidean</option>
                <option value="cosine">Cosine</option>
                <option value="manhattan">Manhattan</option>
                <option value="correlation">Correlation</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-text-muted uppercase tracking-[0.1em] block mb-1.5">Init</label>
              <select value={tsneInit} onChange={(e) => onTsneInit(e.target.value as 'pca' | 'random')}
                className="w-full text-sm border border-surface-border bg-brand-white text-text-primary
                           rounded-sm px-2 py-1.5 focus:outline-none focus:border-forest-900/40 cursor-pointer">
                <option value="pca">PCA</option>
                <option value="random">Random</option>
              </select>
            </div>
          </div>
        </div>

        <div className="pt-2 border-t border-surface-border">
          <button onClick={onRun} disabled={!canRun}
            className="inline-flex items-center gap-2 px-6 py-2.5 text-sm font-medium
                       bg-forest-900 text-brand-white rounded-sm hover:bg-forest-800
                       transition-colors duration-150 disabled:opacity-40 disabled:cursor-not-allowed">
            {running
              ? <><SpinnerIcon className="w-4 h-4 animate-spin" />Running both algorithms…</>
              : <><CompareIcon className="w-4 h-4" />Run Comparison</>
            }
          </button>
          {!running && !canRun && (
            <p className="text-xs text-red-700 mt-2">
              Resolve the highlighted configuration constraints before running.
            </p>
          )}
          {running && (
            <p className="text-xs text-text-muted mt-2">
              PCA and t-SNE are running in parallel on identical inputs.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   ProcessedConfigStrip
───────────────────────────────────────────────────────────────── */
function ProcessedConfigStrip({ detail }: { detail: ProcessedDatasetDetail }) {
  const config     = (() => { try { return JSON.parse(detail.pipeline_config) } catch { return {} } })()
  const transforms: string[] = (() => { try { return JSON.parse(detail.transformations_applied) } catch { return [] } })()
  const scaling    = config.scaling_method       ?? 'none'
  const imputation = config.imputation_strategy  ?? 'none'
  const outlier    = config.outlier_action       ?? 'keep'
  const parts: { label: string; value: string }[] = [
    { label: 'Scaling',    value: scaling },
    { label: 'Imputation', value: imputation },
  ]
  if (outlier !== 'keep') parts.push({ label: 'Outliers', value: `${outlier} (IQR×${config.iqr_multiplier ?? 1.5})` })
  parts.push({ label: 'Samples',  value: String(detail.row_count) })
  parts.push({ label: 'Features', value: String(detail.sensor_column_count) })
  return (
    <div className="px-3 py-2.5 bg-forest-900/[0.04] border border-forest-900/15 rounded-sm">
      <p className="text-[10px] font-medium text-forest-900 uppercase tracking-[0.1em] mb-1.5">Preprocessing Applied</p>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {parts.map((p) => (
          <span key={p.label} className="text-text-secondary">
            <span className="text-text-muted">{p.label}: </span>
            <span className="font-mono">{p.value}</span>
          </span>
        ))}
        <span className="text-text-muted">
          Created: {new Date(detail.created_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}
        </span>
      </div>
      {transforms.length > 0 && (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {transforms.map((t, i) => (
            <span key={i} className="text-[10px] text-text-muted">{i + 1}. {t}</span>
          ))}
        </div>
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   AlgorithmSummaryPanel
───────────────────────────────────────────────────────────────── */
function AlgorithmSummaryPanel({
  phase, result, onReconfigure,
}: {
  phase:         Phase
  result:        CompareResult | null
  onReconfigure: () => void
}) {
  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border">
        <h2 className="font-serif text-base text-text-primary">Algorithm Properties</h2>
      </div>
      <div className="p-5 flex flex-col gap-5 text-xs text-text-secondary leading-relaxed">

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2 mb-0.5">
            <AlgoTag algo="PCA" />
            <span className="font-medium text-text-primary">Principal Component Analysis</span>
          </div>
          <PropertyRow kind="positive" text="Linear — preserves global variance structure" />
          <PropertyRow kind="positive" text="Axes have direction and magnitude; PC1 = maximum variance" />
          <PropertyRow kind="positive" text="Deterministic — identical runs always produce the same result" />
          <PropertyRow kind="positive" text="Inter-cluster distances are interpretable" />
          {result && (
            <div className="mt-1 px-3 py-2 bg-surface-overlay/50 border border-surface-border rounded-sm">
              <p className="text-text-muted mb-0.5">Last run</p>
              <p className="font-mono text-text-primary">
                PC1 {fmt(result.pca.explained_variance_ratio[0] * 100)}%
                {result.pca.explained_variance_ratio[1] !== undefined &&
                  <> · PC2 {fmt(result.pca.explained_variance_ratio[1] * 100)}%</>}
              </p>
              <p className="text-text-muted">
                Cumulative (PC1+PC2):{' '}
                {fmt(result.pca.cumulative_variance_ratio[Math.min(1, result.pca.cumulative_variance_ratio.length - 1)] * 100)}%
              </p>
            </div>
          )}
        </div>

        <div className="border-t border-surface-border" />

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2 mb-0.5">
            <AlgoTag algo="t-SNE" />
            <span className="font-medium text-text-primary">t-SNE Embedding</span>
          </div>
          <PropertyRow kind="positive" text="Non-linear — reveals local neighbourhood clusters" />
          <PropertyRow kind="caveat"   text="Axes have no intrinsic meaning; orientation is arbitrary" />
          <PropertyRow kind="caveat"   text="Stochastic — perplexity and seed affect the layout" />
          <PropertyRow kind="caveat"   text="Inter-cluster distances are not directly interpretable" />
          {result && (
            <div className="mt-1 px-3 py-2 bg-surface-overlay/50 border border-surface-border rounded-sm">
              <p className="text-text-muted mb-0.5">Last run</p>
              <p className="font-mono text-text-primary">
                perplexity {result.tsne.perplexity} · lr {fmt(result.tsne.learning_rate, 0)}
              </p>
              <p className="text-text-muted">
                {result.tsne.max_iter} iterations · seed {result.tsne.random_state} · init {result.tsne.init}
              </p>
            </div>
          )}
        </div>

        {result && (
          <>
            <div className="border-t border-surface-border" />
            <button onClick={onReconfigure}
              className="text-xs text-text-muted hover:text-text-primary underline underline-offset-2
                         transition-colors duration-150 self-start">
              Reconfigure
            </button>
          </>
        )}

        {phase === 'running' && (
          <div className="flex items-center gap-2 text-text-muted">
            <SpinnerIcon className="w-4 h-4 animate-spin" />
            <span>Running both algorithms in parallel…</span>
          </div>
        )}
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   SavedSnapshotsPanel — comparison history + explicit delete confirm
───────────────────────────────────────────────────────────────── */
function SavedSnapshotsPanel({
  snapshots, loading, deletingId, activeSnapshotId, onOpen, onDelete,
}: {
  snapshots:        CompareSnapshotSummary[]
  loading:          boolean
  deletingId:       string | null
  activeSnapshotId: string | null
  onOpen:           (id: string) => void
  onDelete:         (id: string) => void
}) {
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border flex items-center justify-between">
        <h2 className="font-serif text-base text-text-primary">Saved Comparisons</h2>
        {!loading && <span className="text-xs text-text-muted font-mono">{snapshots.length}</span>}
      </div>

      {loading && (
        <div className="p-6 flex justify-center">
          <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
        </div>
      )}

      {!loading && snapshots.length === 0 && (
        <div className="p-6 text-center">
          <p className="text-xs text-text-muted">No saved comparison snapshots yet.</p>
          <p className="text-xs text-text-muted mt-1">
            Run a comparison and click Save Comparison to reopen it later without rerunning.
          </p>
        </div>
      )}

      {!loading && snapshots.length > 0 && (
        <ul className="divide-y divide-surface-border max-h-[380px] overflow-y-auto">
          {snapshots.map((snap) => {
            const isActive  = activeSnapshotId === snap.id
            const isConfirm = confirmDeleteId === snap.id
            const isDeleting = deletingId === snap.id
            return (
              <li
                key={snap.id}
                onClick={() => { if (!isConfirm) onOpen(snap.id) }}
                className={[
                  'px-5 py-3.5 transition-colors duration-150',
                  !isConfirm ? 'cursor-pointer group' : '',
                  isActive ? 'bg-sage-100/60' : 'hover:bg-surface-overlay/50',
                ].join(' ')}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-medium text-text-primary truncate">
                      {snap.snapshot_name || snap.source_filename}
                    </p>
                    <p className="text-[10px] text-text-muted mt-0.5 truncate">
                      {snap.source_filename} · {snap.input_type === 'raw_dataset' ? 'Raw' : 'Processed'}
                    </p>
                    <p className="text-[10px] text-text-muted mt-0.5">
                      {snap.n_samples} samples · {snap.n_features} vars · p={snap.tsne_perplexity} ·{' '}
                      {new Date(snap.created_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}
                    </p>
                  </div>
                  {!isConfirm && (
                    <button
                      type="button"
                      onClick={(e) => { e.stopPropagation(); setConfirmDeleteId(snap.id) }}
                      disabled={isDeleting}
                      className="shrink-0 text-text-muted hover:text-red-600 p-1 transition-colors duration-150"
                      aria-label={`Delete snapshot ${snap.snapshot_name || snap.id}`}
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
                      Delete this snapshot? Underlying PCA/t-SNE experiments and datasets will remain intact.
                    </p>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => { setConfirmDeleteId(null); onDelete(snap.id) }}
                        className="px-2.5 py-1 text-[11px] font-medium bg-red-600 text-white rounded-sm
                                   hover:bg-red-700 disabled:opacity-50"
                      >
                        Confirm Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="px-2.5 py-1 text-[11px] text-text-secondary border border-surface-border
                                   bg-brand-white rounded-sm hover:text-text-primary"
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
   ComparisonResults
───────────────────────────────────────────────────────────────── */
function ComparisonResults({
  result, alignment, selectedSampleId, selectedRecord,
  loadedSnapshot, snapshotName, savingSnapshot, saveError, saveConfirmedMsg, exportError,
  onSnapshotNameChange, onSaveSnapshot,
  onSelectSample, onClearSample,
  onExportCsv, onExportJson, onReconfigure,
}: {
  result:               CompareResult
  alignment:            ReturnType<typeof validateAndAlignSamples> | null
  selectedSampleId:     string | null
  selectedRecord:       AlignedSampleRecord | null
  loadedSnapshot:       CompareSnapshotDetail | null
  snapshotName:         string
  savingSnapshot:       boolean
  saveError:            string | null
  saveConfirmedMsg:     string | null
  exportError:          string | null
  onSnapshotNameChange: (v: string) => void
  onSaveSnapshot:       () => void
  onSelectSample:       (sampleId: string) => void
  onClearSample:        () => void
  onExportCsv:          () => void
  onExportJson:         () => void
  onReconfigure:        () => void
}) {
  const { pca, tsne } = result
  const syncEnabled = !!(alignment && alignment.ok)

  const handlePointClick = (sampleId: string) => {
    if (!syncEnabled) return
    onSelectSample(selectedSampleId === sampleId ? '' : sampleId)
  }

  return (
    <div className="flex flex-col gap-6">

      {/* Loaded snapshot banner */}
      {loadedSnapshot && (
        <div className="flex items-start gap-2.5 px-4 py-3 bg-forest-900/[0.06] border border-forest-900/20 rounded-sm">
          <HistoryIcon className="w-4 h-4 text-forest-900 shrink-0 mt-0.5" />
          <div className="flex flex-col min-w-0 text-xs">
            <span className="font-medium text-forest-900">
              Loaded Comparison Snapshot{loadedSnapshot.snapshot_name ? `: ${loadedSnapshot.snapshot_name}` : ''}
            </span>
            <span className="text-[11px] text-text-muted mt-0.5 font-mono break-all">
              Snapshot {loadedSnapshot.id} · PCA {loadedSnapshot.pca_experiment_id} · t-SNE {loadedSnapshot.tsne_experiment_id} ·{' '}
              {new Date(loadedSnapshot.created_at).toLocaleString()}
            </span>
          </div>
        </div>
      )}

      {/* Metadata banner */}
      <div className="border border-surface-border bg-brand-white">
        <div className="px-6 py-5 border-b border-surface-border flex items-start justify-between gap-4 flex-wrap">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <h2 className="font-serif text-base text-text-primary">Comparison Results</h2>
              {loadedSnapshot && (
                <span className="inline-flex items-center px-2 py-0.5 text-[10px] font-medium tracking-wide uppercase
                                 rounded-sm border bg-forest-900/[0.07] text-forest-900 border-forest-900/20">
                  Saved Snapshot
                </span>
              )}
            </div>
            <p className="text-xs text-text-muted">
              {pca.source_filename} · {pca.n_samples} samples · {pca.n_features} variables · sklearn {pca.sklearn_version}
            </p>
            {pca.preprocessing_summary && (
              <p className="text-xs text-text-secondary mt-0.5">{pca.preprocessing_summary}</p>
            )}
          </div>
          <button onClick={onReconfigure}
            className="text-xs text-text-muted hover:text-text-primary underline underline-offset-2
                       transition-colors duration-150">
            Reconfigure
          </button>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 divide-x divide-surface-border">
          <StatCell label="Samples"          value={String(pca.n_samples)} />
          <StatCell label="Variables"        value={String(pca.n_features)} />
          <StatCell label="PCA PC1"          value={fmt(pca.explained_variance_ratio[0] * 100) + '%'} highlight />
          <StatCell label="t-SNE Perplexity" value={String(tsne.perplexity)} />
        </div>
      </div>

      {/* Alignment error banner if integrity check fails */}
      {alignment && !alignment.ok && (
        <div className="flex items-start gap-2.5 px-4 py-3 bg-red-50 border border-red-200 rounded-sm">
          <WarnIcon className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
          <div className="text-xs text-red-800 leading-relaxed">
            <p className="font-medium">Sample alignment error — synchronized highlighting and combined export disabled</p>
            <p className="mt-0.5">{alignment.error}</p>
          </div>
        </div>
      )}

      {/* Save snapshot + Combined export bar */}
      <div className="border border-surface-border bg-brand-white px-5 py-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-4">
          {/* Save snapshot form */}
          <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
            <input
              type="text"
              value={snapshotName}
              onChange={(e) => onSnapshotNameChange(e.target.value)}
              placeholder="Comparison snapshot name (e.g. Magnolia E-Tongue StandardScaler)"
              className="flex-1 min-w-[220px] text-xs border border-surface-border rounded-sm px-3 py-2
                         bg-brand-white text-text-primary placeholder:text-text-muted
                         focus:outline-none focus:border-forest-900/40"
            />
            <button
              type="button"
              onClick={onSaveSnapshot}
              disabled={savingSnapshot || !syncEnabled || !snapshotName.trim()}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium
                         bg-forest-900 text-brand-white rounded-sm hover:bg-forest-800
                         transition-colors duration-150 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {savingSnapshot
                ? <><SpinnerIcon className="w-3.5 h-3.5 animate-spin" />Saving…</>
                : <><SaveIcon className="w-3.5 h-3.5" />Save Comparison</>}
            </button>
          </div>

          {/* Combined exports */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onExportCsv}
              disabled={!syncEnabled}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium
                         border border-surface-border rounded-sm text-text-secondary
                         hover:text-text-primary hover:border-forest-900/30 transition-colors duration-150
                         disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <DownloadIcon className="w-3.5 h-3.5" />
              Export Combined CSV
            </button>
            <button
              type="button"
              onClick={onExportJson}
              disabled={!syncEnabled}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium
                         border border-surface-border rounded-sm text-text-secondary
                         hover:text-text-primary hover:border-forest-900/30 transition-colors duration-150
                         disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <DownloadIcon className="w-3.5 h-3.5" />
              Export Metadata JSON
            </button>
          </div>
        </div>

        {saveConfirmedMsg && (
          <p className="text-xs text-forest-900 font-medium">{saveConfirmedMsg}</p>
        )}
        {saveError && (
          <p className="text-xs text-red-700">{saveError}</p>
        )}
        {exportError && (
          <p className="text-xs text-red-700">{exportError}</p>
        )}
      </div>

      {/* Selected sample inspection bar (Synchronized Highlighting) */}
      <SelectedSamplePanel
        syncEnabled={syncEnabled}
        selectedRecord={selectedRecord}
        pca={pca}
        onClear={onClearSample}
      />

      {/* Scientific interpretation */}
      <div className="flex items-start gap-2.5 px-4 py-3 bg-amber-50 border border-amber-200/60 rounded-sm">
        <InfoIcon className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
        <div className="text-xs text-amber-800 leading-relaxed flex flex-col gap-1">
          <p>
            <span className="font-medium">PCA: </span>
            axes represent directions of maximum variance. Distances between points and clusters
            are geometrically meaningful. PC1 explains {fmt(pca.explained_variance_ratio[0] * 100)}% of total variance.
          </p>
          <p>
            <span className="font-medium">t-SNE: </span>
            preserves <span className="font-medium">local neighbourhood structure</span> only.
            Points close together were close in the original {pca.n_features}-dimensional feature space.
            Distances <span className="font-medium">between clusters are not interpretable</span> and
            the axis orientation is arbitrary.
          </p>
          <p>
            Visual category separation in either plot is{' '}
            <span className="font-medium">not evidence of statistical significance</span>.
            Both projections used identical samples and features.
          </p>
        </div>
      </div>

      {/* Side-by-side scatter */}
      <div className="grid lg:grid-cols-2 gap-6">
        <PCAScatterPanel
          pca={pca}
          syncEnabled={syncEnabled}
          selectedRecord={selectedRecord}
          onPointClick={handlePointClick}
        />
        <TSNEScatterPanel
          tsne={tsne}
          syncEnabled={syncEnabled}
          selectedRecord={selectedRecord}
          onPointClick={handlePointClick}
        />
      </div>

      {/* Warnings */}
      {(pca.warnings.length > 0 || tsne.warnings.length > 0) && (
        <div className="flex flex-col gap-2">
          {[
            ...pca.warnings.map((w) => `PCA: ${w}`),
            ...tsne.warnings.map((w) => `t-SNE: ${w}`),
          ].map((w, i) => (
            <div key={i} className="flex items-start gap-2 px-4 py-3 bg-amber-50 border border-amber-200 rounded-sm">
              <WarnIcon className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
              <p className="text-sm text-amber-800">{w}</p>
            </div>
          ))}
        </div>
      )}

      {/* Parameter table */}
      <ParameterTable pca={pca} tsne={tsne} />
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   SelectedSamplePanel
───────────────────────────────────────────────────────────────── */
function SelectedSamplePanel({
  syncEnabled, selectedRecord, pca, onClear,
}: {
  syncEnabled:    boolean
  selectedRecord: AlignedSampleRecord | null
  pca:            CompareResult['pca']
  onClear:        () => void
}) {
  if (!syncEnabled) return null

  if (!selectedRecord) {
    return (
      <div className="px-5 py-3 border border-surface-border bg-brand-white flex items-center justify-between gap-4">
        <p className="text-xs text-text-muted">
          Click any sample point in either the PCA or t-SNE plot to highlight and inspect the same <span className="font-mono">sample_id</span> across both views.
        </p>
      </div>
    )
  }

  return (
    <div className="border border-forest-900/30 bg-forest-900/[0.04] px-5 py-4 flex flex-wrap items-center justify-between gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs">
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">Selected Sample</p>
          <p className="font-mono text-sm font-semibold text-forest-900">{selectedRecord.sampleId}</p>
        </div>
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">
            {pca.category_column || 'Origin / Category'}
          </p>
          <p className="font-mono text-sm text-text-primary">{selectedRecord.origin || '—'}</p>
        </div>
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">PCA Coordinates</p>
          <p className="font-mono text-text-primary">
            PC1: {fmt(selectedRecord.pc1, 4)} · PC2: {fmt(selectedRecord.pc2, 4)}
            {selectedRecord.pcaScores.slice(2).map((v, idx) => ` · PC${idx + 3}: ${fmt(v, 4)}`).join('')}
          </p>
        </div>
        <div>
          <p className="text-[10px] uppercase tracking-[0.1em] text-text-muted">t-SNE Coordinates</p>
          <p className="font-mono text-text-primary">
            t-SNE 1: {fmt(selectedRecord.tsne1, 4)} · t-SNE 2: {fmt(selectedRecord.tsne2, 4)}
          </p>
        </div>
      </div>

      <button
        type="button"
        onClick={onClear}
        className="px-3 py-1.5 text-xs font-medium border border-forest-900/30 bg-brand-white text-forest-900
                   rounded-sm hover:bg-forest-900/[0.06] transition-colors duration-150"
      >
        Clear Selection
      </button>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   PCAScatterPanel
───────────────────────────────────────────────────────────────── */
function PCAScatterPanel({
  pca, syncEnabled, selectedRecord, onPointClick,
}: {
  pca:            CompareResult['pca']
  syncEnabled:    boolean
  selectedRecord: AlignedSampleRecord | null
  onPointClick:   (sampleId: string) => void
}) {
  const hasCategory  = pca.category_labels.length > 0
  const uniqueLabels = useMemo(
    () => (hasCategory ? [...new Set(pca.category_labels)].sort() : []),
    [hasCategory, pca.category_labels]
  )
  const hasSelection = !!(syncEnabled && selectedRecord)

  const { data, layout } = useMemo(() => {
    const xPct = fmt(pca.explained_variance_ratio[0] * 100)
    const yPct = pca.explained_variance_ratio[1] !== undefined
      ? fmt(pca.explained_variance_ratio[1] * 100) : '—'
    const baseLayout: object = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor:  'rgba(0,0,0,0)',
      font: { family: 'Inter, system-ui, sans-serif', size: 11, color: '#4A5E50' },
      margin: { t: 10, r: 16, b: 54, l: 60 },
      showlegend: hasCategory || hasSelection,
      legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(255,255,255,0.85)', bordercolor: '#D2DCDB', borderwidth: 1, font: { size: 10 } },
      xaxis: { title: { text: `PC1 (${xPct}%)`, font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
      yaxis: { title: { text: `PC2 (${yPct}%)`, font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
    }

    const traces: any[] = hasCategory && uniqueLabels.length > 0
      ? uniqueLabels.map((label, idx) => {
          const color = colorFor(label, idx)
          const mask  = pca.category_labels.map((l) => l === label)
          const sids  = pca.sample_ids.filter((_, i) => mask[i])
          return {
            type: 'scatter' as const, mode: 'markers' as const,
            name: label,
            x: pca.scores.filter((_, i) => mask[i]).map((r) => r[0]),
            y: pca.scores.filter((_, i) => mask[i]).map((r) => r[1]),
            text: sids,
            customdata: sids,
            marker: {
              color,
              size: hasSelection ? 8 : 9,
              opacity: hasSelection ? 0.35 : 0.85,
              line: { color: '#1C2A22', width: 0.5 },
            },
            hovertemplate: '<b>%{text}</b><br>PC1: %{x:.4f}<br>PC2: %{y:.4f}<br>Origin: ' + label + '<extra></extra>',
          }
        })
      : [{
          type: 'scatter' as const, mode: 'markers' as const, name: 'Samples',
          x: pca.scores.map((r) => r[0]),
          y: pca.scores.map((r) => r[1]),
          text: pca.sample_ids,
          customdata: pca.sample_ids,
          marker: {
            color: '#32493F',
            size: hasSelection ? 8 : 9,
            opacity: hasSelection ? 0.35 : 0.85,
            line: { color: '#1C2A22', width: 0.5 },
          },
          hovertemplate: '<b>%{text}</b><br>PC1: %{x:.4f}<br>PC2: %{y:.4f}<extra></extra>',
        }]

    if (selectedRecord && syncEnabled) {
      const catIdx = uniqueLabels.indexOf(selectedRecord.origin)
      const fill   = selectedRecord.origin && catIdx >= 0 ? colorFor(selectedRecord.origin, catIdx) : '#32493F'
      traces.push({
        type: 'scatter' as const,
        mode: 'markers+text' as const,
        name: `Selected: ${selectedRecord.sampleId}`,
        x: [selectedRecord.pc1],
        y: [selectedRecord.pc2],
        text: [selectedRecord.sampleId],
        textposition: 'top center',
        textfont: { size: 11, color: '#1C2A22', family: 'JetBrains Mono, monospace' },
        customdata: [selectedRecord.sampleId],
        marker: {
          color: fill,
          size: 15,
          opacity: 1,
          line: { color: '#D97706', width: 3 },
        },
        hovertemplate:
          `<b>${selectedRecord.sampleId}</b> (Selected)<br>` +
          'PC1: %{x:.4f}<br>PC2: %{y:.4f}' +
          (selectedRecord.origin ? `<br>Origin: ${selectedRecord.origin}` : '') +
          '<extra></extra>',
      })
    }

    return { data: traces, layout: baseLayout }
  }, [pca, hasCategory, uniqueLabels, hasSelection, selectedRecord, syncEnabled])

  const handleClick = (pt: PlotlyPointClick) => {
    if (typeof pt.customdata === 'string' && pt.customdata) {
      onPointClick(pt.customdata)
    }
  }

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border flex items-center gap-2">
        <AlgoTag algo="PCA" />
        <div>
          <h3 className="font-serif text-sm text-text-primary">PC1 vs PC2</h3>
          <p className="text-[11px] text-text-muted mt-0.5">
            Cumulative variance (PC1+PC2):{' '}
            {fmt(pca.cumulative_variance_ratio[Math.min(1, pca.cumulative_variance_ratio.length - 1)] * 100)}%
          </p>
        </div>
      </div>
      <div className="p-4">
        <PlotlyChart
          data={data}
          layout={layout}
          style={{ width: '100%', height: 340 }}
          onPointClick={syncEnabled ? handleClick : undefined}
        />
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   TSNEScatterPanel
───────────────────────────────────────────────────────────────── */
function TSNEScatterPanel({
  tsne, syncEnabled, selectedRecord, onPointClick,
}: {
  tsne:           CompareResult['tsne']
  syncEnabled:    boolean
  selectedRecord: AlignedSampleRecord | null
  onPointClick:   (sampleId: string) => void
}) {
  const hasCategory  = tsne.category_labels.length > 0
  const uniqueLabels = useMemo(
    () => (hasCategory ? [...new Set(tsne.category_labels)].sort() : []),
    [hasCategory, tsne.category_labels]
  )
  const hasSelection = !!(syncEnabled && selectedRecord)

  const { data, layout } = useMemo(() => {
    const baseLayout: object = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor:  'rgba(0,0,0,0)',
      font: { family: 'Inter, system-ui, sans-serif', size: 11, color: '#4A5E50' },
      margin: { t: 10, r: 16, b: 54, l: 60 },
      showlegend: hasCategory || hasSelection,
      legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(255,255,255,0.85)', bordercolor: '#D2DCDB', borderwidth: 1, font: { size: 10 } },
      xaxis: { title: { text: 't-SNE 1', font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
      yaxis: { title: { text: 't-SNE 2', font: { size: 11, color: '#1C2A22' } }, gridcolor: '#D2DCDB', zerolinecolor: '#D2DCDB', linecolor: '#D2DCDB' },
    }

    const traces: any[] = hasCategory && uniqueLabels.length > 0
      ? uniqueLabels.map((label, idx) => {
          const color = colorFor(label, idx)
          const mask  = tsne.category_labels.map((l) => l === label)
          const sids  = tsne.sample_ids.filter((_, i) => mask[i])
          return {
            type: 'scatter' as const, mode: 'markers' as const,
            name: label,
            x: tsne.embedding.filter((_, i) => mask[i]).map((r) => r[0]),
            y: tsne.embedding.filter((_, i) => mask[i]).map((r) => r[1]),
            text: sids,
            customdata: sids,
            marker: {
              color,
              size: hasSelection ? 8 : 9,
              opacity: hasSelection ? 0.35 : 0.85,
              line: { color: '#1C2A22', width: 0.5 },
            },
            hovertemplate: '<b>%{text}</b><br>t-SNE 1: %{x:.4f}<br>t-SNE 2: %{y:.4f}<br>Origin: ' + label + '<extra></extra>',
          }
        })
      : [{
          type: 'scatter' as const, mode: 'markers' as const, name: 'Samples',
          x: tsne.embedding.map((r) => r[0]),
          y: tsne.embedding.map((r) => r[1]),
          text: tsne.sample_ids,
          customdata: tsne.sample_ids,
          marker: {
            color: '#32493F',
            size: hasSelection ? 8 : 9,
            opacity: hasSelection ? 0.35 : 0.85,
            line: { color: '#1C2A22', width: 0.5 },
          },
          hovertemplate: '<b>%{text}</b><br>t-SNE 1: %{x:.4f}<br>t-SNE 2: %{y:.4f}<extra></extra>',
        }]

    if (selectedRecord && syncEnabled) {
      const catIdx = uniqueLabels.indexOf(selectedRecord.origin)
      const fill   = selectedRecord.origin && catIdx >= 0 ? colorFor(selectedRecord.origin, catIdx) : '#32493F'
      traces.push({
        type: 'scatter' as const,
        mode: 'markers+text' as const,
        name: `Selected: ${selectedRecord.sampleId}`,
        x: [selectedRecord.tsne1],
        y: [selectedRecord.tsne2],
        text: [selectedRecord.sampleId],
        textposition: 'top center',
        textfont: { size: 11, color: '#1C2A22', family: 'JetBrains Mono, monospace' },
        customdata: [selectedRecord.sampleId],
        marker: {
          color: fill,
          size: 15,
          opacity: 1,
          line: { color: '#D97706', width: 3 },
        },
        hovertemplate:
          `<b>${selectedRecord.sampleId}</b> (Selected)<br>` +
          't-SNE 1: %{x:.4f}<br>t-SNE 2: %{y:.4f}' +
          (selectedRecord.origin ? `<br>Origin: ${selectedRecord.origin}` : '') +
          '<extra></extra>',
      })
    }

    return { data: traces, layout: baseLayout }
  }, [tsne, hasCategory, uniqueLabels, hasSelection, selectedRecord, syncEnabled])

  const handleClick = (pt: PlotlyPointClick) => {
    if (typeof pt.customdata === 'string' && pt.customdata) {
      onPointClick(pt.customdata)
    }
  }

  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border flex items-center gap-2">
        <AlgoTag algo="t-SNE" />
        <div>
          <h3 className="font-serif text-sm text-text-primary">t-SNE 1 vs t-SNE 2</h3>
          <p className="text-[11px] text-text-muted mt-0.5">
            perplexity {tsne.perplexity} · lr {fmt(tsne.learning_rate, 0)} · {tsne.max_iter} iter · seed {tsne.random_state}
          </p>
        </div>
      </div>
      <div className="p-4">
        <PlotlyChart
          data={data}
          layout={layout}
          style={{ width: '100%', height: 340 }}
          onPointClick={syncEnabled ? handleClick : undefined}
        />
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   ParameterTable
───────────────────────────────────────────────────────────────── */
function ParameterTable({ pca, tsne }: { pca: CompareResult['pca']; tsne: CompareResult['tsne'] }) {
  const rows: { label: string; pca: string; tsne: string }[] = [
    { label: 'Input',            pca: pca.source_filename,                  tsne: tsne.source_filename },
    { label: 'Preprocessing',    pca: pca.preprocessing_summary ?? 'Raw',   tsne: tsne.preprocessing_summary ?? 'Raw' },
    { label: 'Samples',          pca: String(pca.n_samples),                tsne: String(tsne.n_samples) },
    { label: 'Features',         pca: String(pca.n_features),               tsne: String(tsne.n_features) },
    { label: 'Components / Dim', pca: String(pca.n_components),             tsne: String(tsne.n_components) },
    { label: 'sklearn version',  pca: pca.sklearn_version,                  tsne: tsne.sklearn_version },
  ]
  return (
    <div className="border border-surface-border bg-brand-white">
      <div className="px-5 py-4 border-b border-surface-border">
        <h3 className="font-serif text-sm text-text-primary">Run Parameters</h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-surface-border bg-surface-overlay/40">
              <th className="px-5 py-2.5 text-left font-medium text-text-muted">Parameter</th>
              <th className="px-5 py-2.5 text-left font-medium text-text-muted">
                <span className="inline-flex items-center gap-1.5"><AlgoTag algo="PCA" />PCA</span>
              </th>
              <th className="px-5 py-2.5 text-left font-medium text-text-muted">
                <span className="inline-flex items-center gap-1.5"><AlgoTag algo="t-SNE" />t-SNE</span>
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-surface-border">
            {rows.map((row) => (
              <tr key={row.label} className="hover:bg-surface-overlay/30">
                <td className="px-5 py-2.5 text-text-muted">{row.label}</td>
                <td className="px-5 py-2.5 font-mono text-text-primary">{row.pca}</td>
                <td className="px-5 py-2.5 font-mono text-text-primary">{row.tsne}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Small reusable atoms
───────────────────────────────────────────────────────────────── */
function TabBtn({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick}
      className={[
        'px-4 py-2 text-xs font-medium rounded-sm border transition-colors duration-150',
        active
          ? 'bg-forest-900 text-brand-white border-forest-900'
          : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
      ].join(' ')}>
      {children}
    </button>
  )
}

function StatCell({ label, value, highlight = false }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className="px-6 py-4">
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className={`text-sm font-medium font-mono ${highlight ? 'text-forest-900' : 'text-text-primary'}`}>{value}</p>
    </div>
  )
}

function AlgoTag({ algo }: { algo: 'PCA' | 't-SNE' }) {
  const isPca = algo === 'PCA'
  return (
    <span className={[
      'inline-flex items-center px-1.5 py-0.5 rounded-sm text-[10px] font-medium tracking-wide',
      isPca
        ? 'bg-forest-900/10 text-forest-900 border border-forest-900/20'
        : 'bg-[#C25E3A]/10 text-[#8B3D1E] border border-[#C25E3A]/25',
    ].join(' ')}>
      {algo}
    </span>
  )
}

function PropertyRow({ kind, text }: { kind: 'positive' | 'caveat'; text: string }) {
  return (
    <div className="flex items-start gap-1.5">
      {kind === 'positive'
        ? <CheckIcon className="w-3.5 h-3.5 text-forest-900 shrink-0 mt-0.5" />
        : <InfoIcon className="w-3.5 h-3.5 text-text-muted shrink-0 mt-0.5" />}
      <span className="text-text-secondary">{text}</span>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Icons
───────────────────────────────────────────────────────────────── */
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

function InfoIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.3" />
      <path d="M8 7v4M8 5.5v.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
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

function CompareIcon({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="none" className={className} xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <circle cx="4.5" cy="8" r="2.5" stroke="currentColor" strokeWidth="1.3" />
      <circle cx="11.5" cy="8" r="2.5" stroke="currentColor" strokeWidth="1.3" />
      <path d="M7 8h2" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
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
