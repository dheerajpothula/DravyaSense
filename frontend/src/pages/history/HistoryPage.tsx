import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { type DatasetSummary, listDatasets } from '../../api/datasets'
import type { PcaResult } from '../../api/pca'
import type { TsneResult } from '../../api/tsne'
import type { EvaluationResult } from '../../api/evaluation'
import {
  type DependentSnapshotConflictItem,
  type ExperimentType,
  type HistorySortBy,
  type InputType,
  type SortOrder,
  type UnifiedHistoryDetail,
  type UnifiedHistoryItem,
  type UnifiedHistoryListResponse,
  ApiError as HistoryApiError,
  HistoryConflictError,
  deleteHistoryExperiment,
  getHistoryDetail,
  listHistoryExperiments,
} from '../../api/history'
import { buildCombinedCsv } from '../../utils/compareExport'
import { buildEvaluationCsv } from '../../utils/evaluationExport'

/* ─────────────────────────────────────────────────────────────────
   Safe download helper (deferred URL revocation prevents interrupted downloads)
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

function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return ''
  const s = String(value)
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`
  }
  return s
}

/* ─────────────────────────────────────────────────────────────────
   Formatting & styling helpers
───────────────────────────────────────────────────────────────── */
function fmt(n: unknown, decimals = 4): string {
  if (typeof n !== 'number' || Number.isNaN(n) || !Number.isFinite(n)) return 'N/A'
  return n.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

function formatUtcTimestamp(iso: string): string {
  const normalized = iso.endsWith('Z') || iso.includes('+') ? iso : `${iso}Z`
  const dt = new Date(normalized)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    timeZone: 'UTC',
  }) + ' UTC'
}

const TYPE_META: Record<ExperimentType, { label: string; badgeClass: string }> = {
  pca:        { label: 'PCA',        badgeClass: 'bg-forest-900/[0.08] text-forest-900 border-forest-900/20' },
  tsne:       { label: 't-SNE',      badgeClass: 'bg-[#C25E3A]/10 text-[#8B3D1E] border-[#C25E3A]/25' },
  comparison: { label: 'Comparison', badgeClass: 'bg-sky-50 text-sky-900 border-sky-200' },
  evaluation: { label: 'Evaluation', badgeClass: 'bg-amber-50 text-amber-900 border-amber-200' },
}

const ALL_TYPES: ExperimentType[] = ['pca', 'tsne', 'comparison', 'evaluation']

function buildReopenUrl(item: {
  experiment_type: ExperimentType
  raw_id:          string
  origin_route:    string
}): string {
  const param = item.experiment_type === 'comparison' ? 'snapshot' : 'experiment'
  return `${item.origin_route}?${param}=${encodeURIComponent(item.raw_id)}`
}

function metricHighlightText(item: UnifiedHistoryItem): string {
  const m = item.summary_metrics
  switch (item.experiment_type) {
    case 'pca':
      return m.pc1_explained_pct !== null && m.pc1_explained_pct !== undefined
        ? `PC1 ${fmt(m.pc1_explained_pct, 1)}% · Cum ${fmt(m.cumulative_variance_pct, 1)}%`
        : `${item.n_features} vars`
    case 'tsne':
      return `p=${m.perplexity ?? '—'} · lr=${fmt(m.learning_rate, 0)} · seed=${m.random_state ?? '—'}`
    case 'comparison':
      return `PC1 ${fmt(m.pca_pc1_explained_pct, 1)}% · p=${m.tsne_perplexity ?? '—'}`
    case 'evaluation': {
      const parts = [`${m.n_clusters_found ?? '—'} clusters`]
      if (typeof m.n_noise_samples === 'number' && m.n_noise_samples > 0) {
        parts.push(`${m.n_noise_samples} noise`)
      }
      if (typeof m.silhouette_score === 'number') {
        parts.push(`Sil ${fmt(m.silhouette_score, 3)}`)
      }
      if (typeof m.adjusted_rand_index === 'number') {
        parts.push(`ARI ${fmt(m.adjusted_rand_index, 3)}`)
      }
      return parts.join(' · ')
    }
  }
}

/* ─────────────────────────────────────────────────────────────────
   HistoryPage
───────────────────────────────────────────────────────────────── */
export default function HistoryPage() {
  const navigate = useNavigate()

  // ── Filter & pagination state ────────────────────────────────
  const [searchInput, setSearchInput]     = useState('')
  const [searchQuery, setSearchQuery]     = useState('')
  const [selectedTypes, setSelectedTypes] = useState<ExperimentType[]>([])
  const [sourceDatasetId, setSourceDatasetId] = useState('')
  const [inputType, setInputType]         = useState<InputType | ''>('')
  const [dateFrom, setDateFrom]           = useState('')
  const [dateTo, setDateTo]               = useState('')
  const [sortBy, setSortBy]               = useState<HistorySortBy>('created_at')
  const [sortOrder, setSortOrder]         = useState<SortOrder>('desc')
  const [page, setPage]                   = useState(1)
  const [pageSize, setPageSize]           = useState(20)

  // ── Datasets for filter dropdown ─────────────────────────────
  const [datasets, setDatasets] = useState<DatasetSummary[]>([])

  // ── List data & UI states ────────────────────────────────────
  const [listData, setListData]   = useState<UnifiedHistoryListResponse | null>(null)
  const [loading, setLoading]     = useState(true)
  const [listError, setListError] = useState<string | null>(null)

  // ── Detail modal / drawer state ──────────────────────────────
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null)
  const [detailData, setDetailData]           = useState<UnifiedHistoryDetail | null>(null)
  const [detailLoading, setDetailLoading]     = useState(false)
  const [detailError, setDetailError]         = useState<string | null>(null)

  // ── Deletion & conflict handling state ───────────────────────
  const [deleteTarget, setDeleteTarget]         = useState<UnifiedHistoryItem | null>(null)
  const [deleting, setDeleting]                 = useState(false)
  const [deleteError, setDeleteError]           = useState<string | null>(null)
  const [deleteConflict, setDeleteConflict]     = useState<{
    message:            string
    historyId:          string
    dependentsCount:    number
    dependentSnapshots: DependentSnapshotConflictItem[]
  } | null>(null)
  const [deleteSuccessMsg, setDeleteSuccessMsg] = useState<string | null>(null)

  const listAbortRef   = useRef<AbortController | null>(null)
  const detailAbortRef = useRef<AbortController | null>(null)

  /* ── Debounce search input ──────────────────────────────────── */
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSearchQuery(searchInput)
      setPage(1)
    }, 200)
    return () => window.clearTimeout(timer)
  }, [searchInput])

  /* ── Load raw datasets for Source Dataset filter ────────────── */
  useEffect(() => {
    listDatasets()
      .then((list) => setDatasets(list))
      .catch(() => { /* optional filter catalog */ })
  }, [])

  /* ── Fetch unified history (aborting stale in-flight requests) ─ */
  const fetchHistory = useCallback(async () => {
    listAbortRef.current?.abort()
    const controller = new AbortController()
    listAbortRef.current = controller

    setLoading(true)
    setListError(null)
    try {
      const res = await listHistoryExperiments({
        search:            searchQuery || undefined,
        experiment_type:   selectedTypes.length > 0 ? selectedTypes : undefined,
        source_dataset_id: sourceDatasetId || undefined,
        input_type:        inputType || undefined,
        date_from:         dateFrom || undefined,
        date_to:           dateTo || undefined,
        sort_by:           sortBy,
        sort_order:        sortOrder,
        page,
        page_size:         pageSize,
        signal:            controller.signal,
      })
      if (!controller.signal.aborted) {
        setListData(res)
      }
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') return
      setListError(err instanceof HistoryApiError ? err.message : 'Failed to load experiment history.')
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false)
      }
    }
  }, [
    searchQuery, selectedTypes, sourceDatasetId, inputType,
    dateFrom, dateTo, sortBy, sortOrder, page, pageSize,
  ])

  useEffect(() => {
    fetchHistory()
    return () => { listAbortRef.current?.abort() }
  }, [fetchHistory])

  /* ── Inspect full stored detail ─────────────────────────────── */
  const handleInspect = useCallback(async (historyId: string) => {
    detailAbortRef.current?.abort()
    const controller = new AbortController()
    detailAbortRef.current = controller

    setActiveHistoryId(historyId)
    setDetailData(null)
    setDetailError(null)
    setDetailLoading(true)

    try {
      const detail = await getHistoryDetail(historyId, controller.signal)
      if (!controller.signal.aborted) {
        setDetailData(detail)
      }
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') return
      setDetailError(err instanceof HistoryApiError ? err.message : 'Failed to load experiment details.')
    } finally {
      if (!controller.signal.aborted) {
        setDetailLoading(false)
      }
    }
  }, [])

  const closeDetailModal = () => {
    detailAbortRef.current?.abort()
    setActiveHistoryId(null)
    setDetailData(null)
    setDetailError(null)
    setDetailLoading(false)
  }

  /* ── Delete workflow with HTTP 409 snapshot conflict guard ──── */
  const openDeleteDialog = (item: UnifiedHistoryItem) => {
    setDeleteTarget(item)
    setDeleteError(null)
    setDeleteConflict(null)
  }

  const closeDeleteDialog = () => {
    if (deleting) return
    setDeleteTarget(null)
    setDeleteError(null)
    setDeleteConflict(null)
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return
    setDeleting(true)
    setDeleteError(null)
    setDeleteConflict(null)
    setDeleteSuccessMsg(null)

    try {
      const resp = await deleteHistoryExperiment(deleteTarget.history_id)
      const deletedHid = resp.deleted_history_id
      setDeleteTarget(null)
      setDeleteSuccessMsg(resp.message)
      if (activeHistoryId === deletedHid) {
        closeDetailModal()
      }
      await fetchHistory()
    } catch (err) {
      if (err instanceof HistoryConflictError) {
        setDeleteConflict({
          message:            err.message,
          historyId:          err.historyId,
          dependentsCount:    err.dependentsCount,
          dependentSnapshots: err.dependentSnapshots,
        })
      } else {
        setDeleteError(err instanceof HistoryApiError ? err.message : 'Failed to delete experiment.')
      }
    } finally {
      setDeleting(false)
    }
  }

  /* ── Filter helpers ─────────────────────────────────────────── */
  const toggleTypeFilter = (t: ExperimentType) => {
    setSelectedTypes((prev) =>
      prev.includes(t) ? prev.filter((x) => x !== t) : [...prev, t]
    )
    setPage(1)
  }

  const clearAllFilters = () => {
    setSearchInput('')
    setSearchQuery('')
    setSelectedTypes([])
    setSourceDatasetId('')
    setInputType('')
    setDateFrom('')
    setDateTo('')
    setSortBy('created_at')
    setSortOrder('desc')
    setPage(1)
  }

  const hasActiveFilters = useMemo(
    () => Boolean(
      searchQuery ||
      selectedTypes.length > 0 ||
      sourceDatasetId ||
      inputType ||
      dateFrom ||
      dateTo
    ),
    [searchQuery, selectedTypes, sourceDatasetId, inputType, dateFrom, dateTo]
  )

  /* ── Export filtered history list ───────────────────────────── */
  const exportHistoryListCsv = () => {
    if (!listData || listData.items.length === 0) return
    const headers = [
      'history_id', 'experiment_type', 'source_module', 'display_name',
      'dataset_name', 'input_type', 'dataset_id', 'n_samples', 'n_features',
      'algorithm_or_method', 'status', 'dependents_count', 'sklearn_version', 'created_at',
    ]
    const rows = listData.items.map((it) => [
      it.history_id,
      it.experiment_type,
      it.source_module,
      it.display_name,
      it.dataset_name,
      it.input_type,
      it.dataset_id,
      it.n_samples,
      it.n_features,
      it.algorithm_or_method,
      it.status,
      it.dependents_count,
      it.sklearn_version,
      it.created_at,
    ].map(escapeCsvCell).join(','))
    downloadTextFile(
      `dravyasense_history_page${listData.page}.csv`,
      [headers.join(','), ...rows].join('\n'),
      'text/csv;charset=utf-8;',
    )
  }

  const exportHistoryListJson = () => {
    if (!listData) return
    downloadTextFile(
      `dravyasense_history_page${listData.page}.json`,
      JSON.stringify(listData, null, 2),
      'application/json;charset=utf-8;',
    )
  }

  /* ── Export individual stored experiment detail ─────────────── */
  const exportDetailCsv = (detail: UnifiedHistoryDetail) => {
    if (!detail.result) return
    const stem = detail.metadata.dataset_name.replace(/\.csv$/i, '')

    if (detail.experiment_type === 'evaluation') {
      const evalRes = detail.result as unknown as EvaluationResult
      downloadTextFile(`${stem}_evaluation_${detail.raw_id.slice(0, 8)}.csv`, buildEvaluationCsv(evalRes), 'text/csv;charset=utf-8;')
      return
    }
    if (detail.experiment_type === 'comparison') {
      const snap = detail.result as { pca?: PcaResult; tsne?: TsneResult }
      if (snap.pca && snap.tsne) {
        downloadTextFile(`comparison_${stem}_${detail.raw_id.slice(0, 8)}.csv`, buildCombinedCsv(snap.pca, snap.tsne), 'text/csv;charset=utf-8;')
      }
      return
    }
    if (detail.experiment_type === 'pca') {
      const pca = detail.result as unknown as PcaResult
      const hdr = ['sample_id', 'category', ...Array.from({ length: pca.n_components }, (_, i) => `PC${i + 1}`)]
      const rows = pca.sample_ids.map((sid, i) => [
        sid,
        pca.category_labels[i] ?? '',
        ...pca.scores[i].map((v) => v.toFixed(8)),
      ].map(escapeCsvCell).join(','))
      downloadTextFile(`pca_scores_${stem}_${detail.raw_id.slice(0, 8)}.csv`, [hdr.join(','), ...rows].join('\n'), 'text/csv;charset=utf-8;')
      return
    }
    if (detail.experiment_type === 'tsne') {
      const tsne = detail.result as unknown as TsneResult
      const hdr = ['sample_id', 'category', ...Array.from({ length: tsne.n_components }, (_, i) => `tsne_${i + 1}`)]
      const rows = tsne.sample_ids.map((sid, i) => [
        sid,
        tsne.category_labels[i] ?? '',
        ...tsne.embedding[i].map((v) => v.toFixed(8)),
      ].map(escapeCsvCell).join(','))
      downloadTextFile(`tsne_embedding_${stem}_${detail.raw_id.slice(0, 8)}.csv`, [hdr.join(','), ...rows].join('\n'), 'text/csv;charset=utf-8;')
    }
  }

  const exportDetailJson = (detail: UnifiedHistoryDetail) => {
    const stem = detail.metadata.dataset_name.replace(/\.csv$/i, '')
    downloadTextFile(
      `${detail.experiment_type}_${stem}_${detail.raw_id.slice(0, 8)}.json`,
      JSON.stringify(detail, null, 2),
      'application/json;charset=utf-8;',
    )
  }

  const counts = listData?.counts_by_type ?? { pca: 0, tsne: 0, comparison: 0, evaluation: 0 }

  return (
    <div className="flex flex-col gap-8">

      {/* ── Page Header ─────────────────────────────────────────── */}
      <div className="pb-6 border-b border-surface-border flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow mb-3">
            <span className="w-5 h-px bg-text-muted inline-block" />
            Module 08
          </p>
          <h1 className="font-serif text-display-sm text-text-primary mb-2 leading-tight">
            Unified Experiment History
          </h1>
          <p className="text-text-secondary text-sm leading-relaxed max-w-2xl">
            Browse, search, inspect, export, safely delete, and reopen saved PCA embeddings,
            t-SNE runs, Comparison snapshots, and Category Separation evaluations from a unified ledger
            without recalculating stored results.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={fetchHistory}
            disabled={loading}
            className="px-3.5 py-2 text-xs font-medium border border-surface-border bg-brand-white text-text-primary
                       rounded-sm hover:border-forest-900/40 transition-colors disabled:opacity-50"
          >
            {loading ? 'Refreshing…' : 'Refresh'}
          </button>
          <button
            type="button"
            onClick={exportHistoryListCsv}
            disabled={!listData || listData.items.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-surface-border
                       bg-brand-white text-text-primary rounded-sm hover:border-forest-900/40 transition-colors disabled:opacity-40"
          >
            <DownloadIcon className="w-3.5 h-3.5" />
            Export Page CSV
          </button>
          <button
            type="button"
            onClick={exportHistoryListJson}
            disabled={!listData || listData.items.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border border-surface-border
                       bg-brand-white text-text-primary rounded-sm hover:border-forest-900/40 transition-colors disabled:opacity-40"
          >
            <DownloadIcon className="w-3.5 h-3.5" />
            Export Page JSON
          </button>
        </div>
      </div>

      {/* ── A. Summary Strip ────────────────────────────────────── */}
      <div className="border border-surface-border bg-brand-white grid grid-cols-2 sm:grid-cols-5 divide-y sm:divide-y-0 sm:divide-x divide-surface-border">
        <SummaryStat label="Matching Total" value={listData ? String(listData.total) : '—'} highlight />
        <SummaryStat label="PCA Experiments" value={listData ? String(counts.pca) : '—'} />
        <SummaryStat label="t-SNE Embeddings" value={listData ? String(counts.tsne) : '—'} />
        <SummaryStat label="Comparison Snapshots" value={listData ? String(counts.comparison) : '—'} />
        <SummaryStat label="Category Evaluations" value={listData ? String(counts.evaluation) : '—'} />
      </div>

      {deleteSuccessMsg && (
        <div className="px-4 py-3 bg-forest-900/[0.06] border border-forest-900/20 rounded-sm flex items-center justify-between gap-3">
          <p className="text-xs text-forest-900 font-medium">{deleteSuccessMsg}</p>
          <button
            type="button"
            onClick={() => setDeleteSuccessMsg(null)}
            className="text-xs text-forest-900 underline underline-offset-2"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* ── C. Search & Filters ─────────────────────────────────── */}
      <div className="border border-surface-border bg-brand-white p-5 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs font-medium uppercase tracking-[0.1em] text-text-muted">
            Search, Filter &amp; Sort
          </p>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={clearAllFilters}
              className="text-xs text-text-muted hover:text-text-primary underline underline-offset-2"
            >
              Reset all filters
            </button>
          )}
        </div>

        {/* Row 1: Search + Type multi-select */}
        <div className="grid lg:grid-cols-12 gap-4 items-end">
          <div className="lg:col-span-5">
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1.5">
              Search (name, dataset, method, or ID)
            </label>
            <input
              aria-label="Search history"
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="e.g. Magnolia, E-Nose, K-Means, perplexity…"
              className="w-full text-sm border border-surface-border rounded-sm px-3 py-2 bg-brand-white
                         text-text-primary placeholder:text-text-muted focus:outline-none focus:border-forest-900/40"
            />
          </div>

          <div className="lg:col-span-7">
            <p className="text-[11px] uppercase tracking-[0.1em] text-text-muted mb-1.5">
              Experiment Types (multi-select)
            </p>
            <div className="flex flex-wrap gap-2">
              <FilterPill
                active={selectedTypes.length === 0}
                onClick={() => { setSelectedTypes([]); setPage(1) }}
              >
                All Types
              </FilterPill>
              {ALL_TYPES.map((t) => (
                <FilterPill
                  key={t}
                  active={selectedTypes.includes(t)}
                  onClick={() => toggleTypeFilter(t)}
                >
                  {TYPE_META[t].label}
                </FilterPill>
              ))}
            </div>
          </div>
        </div>

        {/* Row 2: Dataset, Input Type, Date From, Date To, Sort */}
        <div className="grid sm:grid-cols-2 lg:grid-cols-6 gap-3 pt-1">
          <div className="lg:col-span-2">
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1">
              Source Dataset
            </label>
            <select
              aria-label="Source Dataset Filter"
              value={sourceDatasetId}
              onChange={(e) => { setSourceDatasetId(e.target.value); setPage(1) }}
              className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-2 bg-brand-white"
            >
              <option value="">All Datasets</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.original_filename} ({d.row_count} rows)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1">
              Input Type
            </label>
            <select
              aria-label="Input Type Filter"
              value={inputType}
              onChange={(e) => { setInputType(e.target.value as InputType | ''); setPage(1) }}
              className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-2 bg-brand-white"
            >
              <option value="">All Inputs</option>
              <option value="processed_dataset">Processed Dataset</option>
              <option value="raw_dataset">Raw Dataset</option>
            </select>
          </div>

          <div>
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1">
              Date From (UTC)
            </label>
            <input
              aria-label="Date From"
              type="date"
              value={dateFrom}
              onChange={(e) => { setDateFrom(e.target.value); setPage(1) }}
              className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-1.5 bg-brand-white font-mono"
            />
          </div>

          <div>
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1">
              Date To (UTC)
            </label>
            <input
              aria-label="Date To"
              type="date"
              value={dateTo}
              onChange={(e) => { setDateTo(e.target.value); setPage(1) }}
              className="w-full text-xs border border-surface-border rounded-sm px-2.5 py-1.5 bg-brand-white font-mono"
            />
          </div>

          <div>
            <label className="text-[11px] uppercase tracking-[0.1em] text-text-muted block mb-1">
              Sort Order
            </label>
            <div className="flex gap-1.5">
              <select
                aria-label="Sort By"
                value={sortBy}
                onChange={(e) => { setSortBy(e.target.value as HistorySortBy); setPage(1) }}
                className="flex-1 min-w-0 text-xs border border-surface-border rounded-sm px-2 py-2 bg-brand-white"
              >
                <option value="created_at">Created Date</option>
                <option value="name">Experiment Name</option>
                <option value="dataset">Dataset</option>
                <option value="experiment_type">Type</option>
              </select>
              <button
                type="button"
                aria-label="Toggle Sort Order"
                onClick={() => { setSortOrder((o) => (o === 'desc' ? 'asc' : 'desc')); setPage(1) }}
                className="px-2.5 py-2 text-xs font-mono border border-surface-border rounded-sm bg-brand-white
                           hover:border-forest-900/40 shrink-0"
                title={sortOrder === 'desc' ? 'Descending' : 'Ascending'}
              >
                {sortOrder === 'desc' ? 'DESC' : 'ASC'}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* ── Error Banner ────────────────────────────────────────── */}
      {listError && (
        <div className="flex items-start gap-2.5 px-4 py-3 bg-red-50 border border-red-200 rounded-sm">
          <WarnIcon className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
          <p className="text-xs text-red-700">{listError}</p>
        </div>
      )}

      {/* ── B. Unified Experiment History Table ─────────────────── */}
      <div className="border border-surface-border bg-brand-white">
        <div className="px-5 py-4 border-b border-surface-border flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-serif text-base text-text-primary">Experiments &amp; Snapshots</h2>
            {listData?.timezone_note && (
              <p className="text-[11px] text-text-muted mt-0.5">{listData.timezone_note}</p>
            )}
          </div>
          {listData && (
            <span className="text-xs text-text-muted font-mono">
              Showing {listData.items.length} of {listData.total}
            </span>
          )}
        </div>

        {loading && (
          <div className="p-10 flex items-center justify-center gap-3">
            <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
            <p className="text-sm text-text-secondary">Loading unified experiment history…</p>
          </div>
        )}

        {!loading && listData && listData.items.length === 0 && (
          <div className="p-10 text-center">
            <p className="text-sm font-medium text-text-primary mb-1">No matching experiments found</p>
            <p className="text-xs text-text-muted">
              {hasActiveFilters
                ? 'Try clearing or loosening your search, type, dataset, or date filters.'
                : 'Save experiments in Modules 04–07 to see them aggregated here.'}
            </p>
          </div>
        )}

        {!loading && listData && listData.items.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-surface-border bg-surface-overlay/40 text-left">
                  <th className="px-4 py-3 font-medium text-text-muted">Experiment</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Type</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Dataset</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Module</th>
                  <th className="px-4 py-3 font-medium text-text-muted text-right">Samples</th>
                  <th className="px-4 py-3 font-medium text-text-muted text-right">Features</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Method &amp; Summary</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Created (UTC)</th>
                  <th className="px-4 py-3 font-medium text-text-muted">Status</th>
                  <th className="px-4 py-3 font-medium text-text-muted text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {listData.items.map((item) => {
                  const meta = TYPE_META[item.experiment_type]
                  const isBroken = item.status === 'broken_reference'
                  return (
                    <tr key={item.history_id} className="hover:bg-surface-overlay/25 align-top">
                      <td className="px-4 py-3 min-w-[180px]">
                        <p className="font-medium text-text-primary">{item.display_name}</p>
                        <p className="font-mono text-[10px] text-text-muted mt-0.5">{item.history_id}</p>
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap">
                        <span className={`inline-flex px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm border ${meta.badgeClass}`}>
                          {meta.label}
                        </span>
                      </td>

                      <td className="px-4 py-3 min-w-[170px]">
                        <p className="text-text-primary font-mono text-[11px]">{item.dataset_name}</p>
                        <p className="text-[10px] text-text-muted mt-0.5">
                          {item.input_type === 'raw_dataset' ? 'Raw' : 'Processed'}
                          {!item.dataset_available && (
                            <span className="ml-1.5 text-amber-700 font-medium">(source deleted)</span>
                          )}
                        </p>
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap text-text-secondary">
                        {item.source_module}
                      </td>

                      <td className="px-4 py-3 text-right font-mono text-text-primary whitespace-nowrap">
                        {item.n_samples}
                      </td>

                      <td className="px-4 py-3 text-right font-mono text-text-primary whitespace-nowrap">
                        {item.n_features}
                      </td>

                      <td className="px-4 py-3 min-w-[190px]">
                        <p className="text-text-primary font-medium">{item.algorithm_or_method}</p>
                        <p className="text-[11px] font-mono text-text-muted mt-0.5">{metricHighlightText(item)}</p>
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap font-mono text-[11px] text-text-secondary">
                        {formatUtcTimestamp(item.created_at)}
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap">
                        <div className="flex flex-col gap-1 items-start">
                          <StatusBadge status={item.status} />
                          {item.dependents_count > 0 && (
                            <span className="text-[10px] font-mono text-text-muted">
                              {item.dependents_count} linked snapshot{item.dependents_count === 1 ? '' : 's'}
                            </span>
                          )}
                        </div>
                      </td>

                      <td className="px-4 py-3 whitespace-nowrap text-right">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => handleInspect(item.history_id)}
                            className="px-2.5 py-1 text-[11px] font-medium border border-surface-border bg-brand-white
                                       text-text-primary rounded-sm hover:border-forest-900/40"
                          >
                            Details
                          </button>
                          <button
                            type="button"
                            disabled={isBroken}
                            onClick={() => navigate(buildReopenUrl(item))}
                            title={isBroken ? 'Cannot reopen: referenced experiment is missing' : `Open in ${item.source_module}`}
                            className="px-2.5 py-1 text-[11px] font-medium bg-forest-900 text-brand-white rounded-sm
                                       hover:bg-forest-800 disabled:opacity-40 disabled:cursor-not-allowed"
                          >
                            Open
                          </button>
                          <button
                            type="button"
                            onClick={() => openDeleteDialog(item)}
                            className="p-1.5 text-text-muted hover:text-red-600 transition-colors"
                            aria-label={`Delete ${item.history_id}`}
                          >
                            <TrashIcon className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination bar */}
        {listData && listData.total > 0 && (
          <div className="px-5 py-3.5 border-t border-surface-border bg-surface-overlay/25 flex flex-wrap items-center justify-between gap-4 text-xs">
            <div className="flex items-center gap-2">
              <span className="text-text-muted">Rows per page:</span>
              <select
                aria-label="Page Size"
                value={pageSize}
                onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1) }}
                className="border border-surface-border rounded-sm px-2 py-1 bg-brand-white font-mono"
              >
                <option value={10}>10</option>
                <option value={20}>20</option>
                <option value={50}>50</option>
              </select>
            </div>

            <div className="flex items-center gap-3">
              <span className="font-mono text-text-secondary">
                Page {listData.page} of {listData.total_pages}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={listData.page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-3 py-1 border border-surface-border rounded-sm bg-brand-white hover:border-forest-900/40 disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={listData.page >= listData.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  className="px-3 py-1 border border-surface-border rounded-sm bg-brand-white hover:border-forest-900/40 disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* ── D. Detail Inspector Modal ───────────────────────────── */}
      {activeHistoryId && (
        <DetailModal
          historyId={activeHistoryId}
          detail={detailData}
          loading={detailLoading}
          error={detailError}
          onClose={closeDetailModal}
          onInspectDependency={handleInspect}
          onReopen={(d) => navigate(buildReopenUrl(d))}
          onExportCsv={exportDetailCsv}
          onExportJson={exportDetailJson}
        />
      )}

      {/* ── Dependency-Aware Delete Confirmation Modal ──────────── */}
      {deleteTarget && (
        <DeleteConfirmModal
          target={deleteTarget}
          deleting={deleting}
          error={deleteError}
          conflict={deleteConflict}
          onCancel={closeDeleteDialog}
          onConfirm={handleConfirmDelete}
          onInspectSnapshot={(snapHid) => {
            closeDeleteDialog()
            handleInspect(snapHid)
          }}
        />
      )}
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   D. Detail Modal Component
───────────────────────────────────────────────────────────────── */
function DetailModal({
  historyId, detail, loading, error,
  onClose, onInspectDependency, onReopen, onExportCsv, onExportJson,
}: {
  historyId:           string
  detail:              UnifiedHistoryDetail | null
  loading:             boolean
  error:               string | null
  onClose:             () => void
  onInspectDependency: (hid: string) => void
  onReopen:            (detail: UnifiedHistoryDetail) => void
  onExportCsv:         (detail: UnifiedHistoryDetail) => void
  onExportJson:        (detail: UnifiedHistoryDetail) => void
}) {
  const isBroken = detail?.dependency_status === 'broken_reference'

  return (
    <div className="fixed inset-0 z-50 bg-forest-900/40 flex items-center justify-center p-4" role="dialog" aria-modal="true">
      <div className="bg-brand-white border border-surface-border w-full max-w-3xl max-h-[88vh] flex flex-col shadow-xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-surface-border flex items-start justify-between gap-4">
          <div>
            <p className="font-mono text-[11px] text-text-muted">{historyId}</p>
            <h3 className="font-serif text-lg text-text-primary mt-0.5">
              {detail ? detail.metadata.display_name : 'Loading Experiment Details…'}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="px-2.5 py-1 text-xs border border-surface-border rounded-sm hover:bg-surface-overlay"
          >
            Close
          </button>
        </div>

        {/* Body */}
        <div className="p-6 overflow-y-auto flex-1 flex flex-col gap-5 text-xs">
          {loading && (
            <div className="py-10 flex items-center justify-center gap-3">
              <SpinnerIcon className="w-5 h-5 animate-spin text-text-muted" />
              <span className="text-text-secondary">Fetching stored record…</span>
            </div>
          )}

          {error && (
            <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-sm text-red-700">
              {error}
            </div>
          )}

          {detail && (
            <>
              {isBroken && (
                <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-sm text-red-800 leading-relaxed">
                  <p className="font-medium">Broken Dependency Reference</p>
                  <p className="mt-0.5">{detail.broken_reason || 'One or more referenced upstream experiments are missing.'}</p>
                  <p className="mt-1 text-[11px]">Reopening this snapshot is disabled to prevent fabricated coordinates or partial displays.</p>
                </div>
              )}

              {/* Provenance */}
              <SectionCard title="Dataset Provenance">
                <KeyValueGrid
                  entries={[
                    ['Source Module', detail.source_module],
                    ['Dataset', String(detail.dataset_provenance.source_filename ?? detail.metadata.dataset_name)],
                    ['Input Type', String(detail.dataset_provenance.input_type ?? detail.metadata.input_type)],
                    ['Samples × Features', `${detail.metadata.n_samples} × ${detail.metadata.n_features}`],
                    ['Preprocessing', String(detail.dataset_provenance.preprocessing_summary ?? 'Raw unscaled')],
                    ['Created (UTC)', formatUtcTimestamp(detail.metadata.created_at)],
                    ['sklearn Version', detail.metadata.sklearn_version],
                  ]}
                />
              </SectionCard>

              {/* Parameters */}
              <SectionCard title="Stored Parameters">
                <KeyValueGrid
                  entries={Object.entries(detail.parameters).map(([k, v]) => [
                    k,
                    Array.isArray(v)
                      ? v.join(', ')
                      : typeof v === 'object' && v !== null
                        ? JSON.stringify(v)
                        : String(v ?? 'N/A'),
                  ])}
                />
              </SectionCard>

              {/* Type-specific stored Metrics */}
              <TypeSpecificMetricsSection detail={detail} />

              {/* Dependencies & Dependents */}
              {(detail.dependencies.length > 0 || detail.dependent_snapshots.length > 0) && (
                <SectionCard title="Experiment Links & Dependencies">
                  {detail.dependencies.length > 0 && (
                    <div className="mb-3">
                      <p className="text-[11px] uppercase tracking-[0.1em] text-text-muted mb-1.5">
                        Referenced Experiments ({detail.dependency_status})
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {detail.dependencies.map((dep) => (
                          <button
                            key={dep.history_id}
                            type="button"
                            disabled={!dep.available}
                            onClick={() => onInspectDependency(dep.history_id)}
                            className={[
                              'px-2.5 py-1 rounded-sm border text-[11px] font-mono',
                              dep.available
                                ? 'border-surface-border bg-brand-white hover:border-forest-900/40 text-forest-900'
                                : 'border-red-200 bg-red-50 text-red-700 cursor-not-allowed',
                            ].join(' ')}
                          >
                            {dep.history_id} {dep.name ? `(${dep.name})` : ''} {!dep.available ? '· MISSING' : ''}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {detail.dependent_snapshots.length > 0 && (
                    <div>
                      <p className="text-[11px] uppercase tracking-[0.1em] text-text-muted mb-1.5">
                        Dependent Comparison Snapshots ({detail.dependents_count})
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {detail.dependent_snapshots.map((snap) => (
                          <button
                            key={snap.history_id}
                            type="button"
                            onClick={() => onInspectDependency(snap.history_id)}
                            className="px-2.5 py-1 rounded-sm border border-surface-border bg-brand-white hover:border-forest-900/40 text-[11px] font-mono text-forest-900"
                          >
                            {snap.history_id} {snap.name ? `(${snap.name})` : ''}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </SectionCard>
              )}

              {/* Warnings */}
              {detail.warnings.length > 0 && (
                <div className="flex flex-col gap-1.5">
                  {detail.warnings.map((w, i) => (
                    <div key={i} className="px-3.5 py-2.5 bg-amber-50 border border-amber-200 rounded-sm text-amber-800">
                      {w}
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>

        {/* Footer actions */}
        {detail && (
          <div className="px-6 py-4 border-t border-surface-border bg-surface-overlay/25 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={!detail.result}
                onClick={() => onExportCsv(detail)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-surface-border
                           bg-brand-white rounded-sm hover:border-forest-900/40 disabled:opacity-40"
              >
                <DownloadIcon className="w-3.5 h-3.5" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={() => onExportJson(detail)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-surface-border
                           bg-brand-white rounded-sm hover:border-forest-900/40"
              >
                <DownloadIcon className="w-3.5 h-3.5" />
                Export JSON
              </button>
            </div>

            <button
              type="button"
              disabled={isBroken}
              onClick={() => onReopen(detail)}
              className="px-4 py-2 text-xs font-medium bg-forest-900 text-brand-white rounded-sm
                         hover:bg-forest-800 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              Open in {detail.source_module}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

function TypeSpecificMetricsSection({ detail }: { detail: UnifiedHistoryDetail }) {
  const m = detail.metrics

  if (detail.experiment_type === 'pca') {
    const evr = Array.isArray(m.explained_variance_ratio) ? (m.explained_variance_ratio as number[]) : []
    const cvr = Array.isArray(m.cumulative_variance_ratio) ? (m.cumulative_variance_ratio as number[]) : []
    return (
      <SectionCard title="PCA Explained Variance">
        <div className="flex flex-wrap gap-2">
          {evr.map((val, idx) => (
            <div key={idx} className="px-3 py-2 border border-surface-border rounded-sm bg-brand-white font-mono">
              <span className="text-text-muted">PC{idx + 1}: </span>
              <span className="text-forest-900 font-semibold">{fmt(val * 100, 2)}%</span>
              {cvr[idx] !== undefined && (
                <span className="text-text-muted ml-1.5">(cum {fmt(cvr[idx] * 100, 2)}%)</span>
              )}
            </div>
          ))}
        </div>
      </SectionCard>
    )
  }

  if (detail.experiment_type === 'tsne') {
    return (
      <SectionCard title="t-SNE Embedding Metadata">
        <KeyValueGrid
          entries={[
            ['Embedding Shape', `${detail.metadata.n_samples} × ${String(detail.parameters.n_components ?? '—')}`],
            ['Perplexity', String(detail.parameters.perplexity ?? 'N/A')],
            ['Resolved Learning Rate', String(detail.parameters.learning_rate ?? 'N/A')],
            ['Seed (random_state)', String(detail.parameters.random_state ?? 'N/A')],
          ]}
        />
      </SectionCard>
    )
  }

  if (detail.experiment_type === 'comparison') {
    const evr = Array.isArray(m.pca_explained_variance_ratio) ? (m.pca_explained_variance_ratio as number[]) : []
    return (
      <SectionCard title="Comparison Summary">
        <KeyValueGrid
          entries={[
            ['PCA PC1 Variance', evr[0] !== undefined ? `${fmt(evr[0] * 100, 2)}%` : 'N/A'],
            ['PCA PC2 Variance', evr[1] !== undefined ? `${fmt(evr[1] * 100, 2)}%` : 'N/A'],
            ['t-SNE Perplexity', String(detail.parameters.tsne_perplexity ?? 'N/A')],
            ['t-SNE Seed', String(detail.parameters.tsne_random_state ?? 'N/A')],
          ]}
        />
      </SectionCard>
    )
  }

  // Evaluation
  const internal = (m.internal_metrics ?? {}) as Record<string, unknown>
  const catEval  = (m.category_evaluation ?? {}) as Record<string, unknown>
  const cont     = (m.contingency_analysis ?? {}) as Record<string, unknown>

  return (
    <div className="flex flex-col gap-4">
      <SectionCard title="Unsupervised Cluster Validity (Original Sensor Space)">
        <KeyValueGrid
          entries={[
            ['Clusters Found', String(m.n_clusters_found ?? 'N/A')],
            ['Noise Samples (-1)', `${String(m.n_noise_samples ?? 0)} (${fmt(m.noise_percentage, 1)}%)`],
            ['Silhouette Score', fmt(internal.silhouette_score, 4)],
            ['Davies–Bouldin Index', fmt(internal.davies_bouldin_index, 4)],
            ['Calinski–Harabasz Index', fmt(internal.calinski_harabasz_index, 2)],
          ]}
        />
      </SectionCard>

      <SectionCard title="Label-Assisted Category Separation & Post-Hoc Agreement">
        {catEval.available ? (
          <KeyValueGrid
            entries={[
              ['Category Silhouette (label-assisted)', fmt(catEval.silhouette_score, 4)],
              ['Category DBI (label-assisted)', fmt(catEval.davies_bouldin_index, 4)],
              ['Adjusted Rand Index (post-hoc)', fmt(cont.adjusted_rand_index, 4)],
              ['Normalized Mutual Info (post-hoc)', fmt(cont.normalized_mutual_info, 4)],
              ['V-Measure (post-hoc)', fmt(cont.v_measure, 4)],
            ]}
          />
        ) : (
          <p className="text-text-muted">No botanical category column assigned on this dataset.</p>
        )}
      </SectionCard>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Dependency-Aware Delete Confirmation Modal
───────────────────────────────────────────────────────────────── */
function DeleteConfirmModal({
  target, deleting, error, conflict, onCancel, onConfirm, onInspectSnapshot,
}: {
  target:            UnifiedHistoryItem
  deleting:          boolean
  error:             string | null
  conflict:          {
    message:            string
    historyId:          string
    dependentsCount:    number
    dependentSnapshots: DependentSnapshotConflictItem[]
  } | null
  onCancel:          () => void
  onConfirm:         () => void
  onInspectSnapshot: (hid: string) => void
}) {
  return (
    <div className="fixed inset-0 z-50 bg-forest-900/40 flex items-center justify-center p-4" role="dialog" aria-modal="true">
      <div className="bg-brand-white border border-surface-border w-full max-w-lg p-6 flex flex-col gap-4 shadow-xl">
        <div>
          <p className="font-mono text-[11px] text-text-muted">{target.history_id}</p>
          <h3 className="font-serif text-lg text-text-primary mt-0.5">Delete Experiment?</h3>
        </div>

        <p className="text-xs text-text-secondary leading-relaxed">
          You are about to delete <span className="font-medium text-text-primary">{target.display_name}</span> ({TYPE_META[target.experiment_type].label}).
          Raw datasets, processed datasets, and uploaded CSV files are never deleted.
        </p>

        {target.dependents_count > 0 && !conflict && (
          <div className="px-3.5 py-2.5 bg-amber-50 border border-amber-200 rounded-sm text-xs text-amber-800">
            This experiment is referenced by {target.dependents_count} comparison snapshot(s).
            Deletion will be blocked unless those comparison snapshots are deleted first.
          </div>
        )}

        {conflict && (
          <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-sm text-xs text-red-800 flex flex-col gap-2">
            <p className="font-medium">Deletion Blocked — Referenced by Comparison Snapshot(s)</p>
            <p className="leading-relaxed">{conflict.message}</p>
            <div className="flex flex-col gap-1.5 pt-1">
              {conflict.dependentSnapshots.map((s) => (
                <div key={s.history_id} className="flex items-center justify-between gap-2 px-2.5 py-1.5 bg-white border border-red-200 rounded-sm">
                  <div className="min-w-0">
                    <p className="font-medium text-text-primary truncate">{s.snapshot_name || s.id}</p>
                    <p className="font-mono text-[10px] text-text-muted">{s.history_id}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onInspectSnapshot(s.history_id)}
                    className="px-2 py-1 text-[11px] font-medium border border-surface-border rounded-sm hover:border-forest-900/40 shrink-0"
                  >
                    Inspect Snapshot
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {error && (
          <div className="px-3.5 py-2.5 bg-red-50 border border-red-200 rounded-sm text-xs text-red-700">
            {error}
          </div>
        )}

        <div className="flex items-center justify-end gap-2 pt-2 border-t border-surface-border">
          <button
            type="button"
            disabled={deleting}
            onClick={onCancel}
            className="px-4 py-2 text-xs border border-surface-border rounded-sm bg-brand-white hover:border-forest-900/40"
          >
            {conflict ? 'Close' : 'Cancel'}
          </button>
          {!conflict && (
            <button
              type="button"
              disabled={deleting}
              onClick={onConfirm}
              className="px-4 py-2 text-xs font-medium bg-red-600 text-white rounded-sm hover:bg-red-700 disabled:opacity-50"
            >
              {deleting ? 'Deleting…' : 'Confirm Delete'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

/* ─────────────────────────────────────────────────────────────────
   Small Reusable Atoms
───────────────────────────────────────────────────────────────── */
function SummaryStat({ label, value, highlight = false }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className="px-5 py-4">
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className={`text-lg font-mono font-semibold ${highlight ? 'text-forest-900' : 'text-text-primary'}`}>{value}</p>
    </div>
  )
}

function FilterPill({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={[
        'px-3 py-1.5 text-xs font-medium rounded-sm border transition-colors',
        active
          ? 'bg-forest-900 text-brand-white border-forest-900'
          : 'bg-brand-white text-text-secondary border-surface-border hover:border-forest-900/30',
      ].join(' ')}
    >
      {children}
    </button>
  )
}

function StatusBadge({ status }: { status: UnifiedHistoryItem['status'] }) {
  const cfg = {
    complete:         { label: 'Complete',         cls: 'bg-forest-900/[0.07] text-forest-900 border-forest-900/20' },
    warning:          { label: 'Has Warnings',     cls: 'bg-amber-50 text-amber-800 border-amber-200' },
    broken_reference: { label: 'Broken Reference', cls: 'bg-red-50 text-red-700 border-red-200' },
  }[status]
  return (
    <span className={`inline-flex px-2 py-0.5 text-[10px] font-medium uppercase tracking-wide rounded-sm border ${cfg.cls}`}>
      {cfg.label}
    </span>
  )
}

function SectionCard({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="border border-surface-border bg-surface-overlay/20 p-4 rounded-sm">
      <h4 className="font-serif text-sm text-text-primary mb-2.5">{title}</h4>
      {children}
    </div>
  )
}

function KeyValueGrid({ entries }: { entries: [string, string][] }) {
  return (
    <div className="grid sm:grid-cols-2 gap-x-6 gap-y-2">
      {entries.map(([k, v]) => (
        <div key={k} className="flex flex-col">
          <span className="text-[10px] uppercase tracking-[0.08em] text-text-muted">{k}</span>
          <span className="font-mono text-xs text-text-primary break-words">{v}</span>
        </div>
      ))}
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
