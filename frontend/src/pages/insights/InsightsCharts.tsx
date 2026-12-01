import { useMemo } from 'react'
import PlotlyChart from '../../components/PlotlyChart'
import type { CorrelationDiagnostics } from '../../api/insights'
import type { PcaResult } from '../../api/pca'
import type { TsneResult } from '../../api/tsne'
import type { ContingencyAgreementResult } from '../../api/evaluation'
import {
  formatMetric,
  prepareTsneVisualizationData,
  rankPcaLoadingsPerComponent,
} from '../../utils/researchInsights'

const BASE_FONT = {
  family: 'Inter, system-ui, sans-serif',
  size:   11,
  color:  '#4A5E50',
}

const GRID_STYLE = {
  gridcolor:     '#D2DCDB',
  linecolor:     '#D2DCDB',
  zerolinecolor: '#D2DCDB',
  tickcolor:     '#D2DCDB',
}

const CATEGORY_COLORS: Record<string, string> = {
  JYHP: '#2D4A3E',
  AYHP: '#C25E3A',
}
const CATEGORY_FALLBACK = ['#32493F', '#8A9E90', '#C25E3A', '#5A8A7A', '#7E6551', '#1C2A22']

function catColor(label: string, idx: number): string {
  return CATEGORY_COLORS[label] ?? CATEGORY_FALLBACK[idx % CATEGORY_FALLBACK.length]
}

/* ─────────────────────────────────────────────────────────────────
   1. Pearson Sensor Correlation Heatmap
───────────────────────────────────────────────────────────────── */
export function CorrelationHeatmapChart({
  correlations,
}: {
  correlations: CorrelationDiagnostics
}) {
  const plotData = useMemo(() => {
    const cols = correlations.sensor_columns
    const text = correlations.matrix.map((row, i) =>
      row.map((val, j) => {
        const n = correlations.observation_counts[i]?.[j] ?? 0
        return val === null
          ? `${cols[i]} vs ${cols[j]}<br>r: Unavailable (n=${n})`
          : `${cols[i]} vs ${cols[j]}<br>r = ${formatMetric(val, 4)} (n=${n})`
      }),
    )

    return {
      data: [
        {
          type:         'heatmap',
          x:            cols,
          y:            cols,
          z:            correlations.matrix,
          text,
          hovertemplate: '%{text}<extra></extra>',
          zmin:         -1,
          zmax:         1,
          colorscale:   [
            [0.0, '#C25E3A'],
            [0.5, '#F5F7F5'],
            [1.0, '#1C2A22'],
          ],
          colorbar: {
            title:     { text: 'Pearson r', font: { size: 10, color: '#1C2A22' } },
            thickness: 12,
            len:       0.85,
          },
        },
      ],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor:  'rgba(0,0,0,0)',
        font:          BASE_FONT,
        margin:        { t: 18, r: 24, b: 84, l: 100 },
        xaxis:         { ...GRID_STYLE, tickangle: -35 },
        yaxis:         { ...GRID_STYLE, autorange: 'reversed' },
      },
    }
  }, [correlations])

  return (
    <PlotlyChart
      data={plotData.data}
      layout={plotData.layout}
      style={{ width: '100%', height: '360px' }}
    />
  )
}

/* ─────────────────────────────────────────────────────────────────
   2. PCA Explained & Cumulative Variance Scree Chart
───────────────────────────────────────────────────────────────── */
export function PcaVarianceChart({ pca }: { pca: PcaResult }) {
  const plotData = useMemo(() => {
    const labels = pca.explained_variance_ratio.map((_, i) => `PC${i + 1}`)
    const evrPct = pca.explained_variance_ratio.map((v) => v * 100)
    const cvrPct = pca.cumulative_variance_ratio.map((v) => v * 100)

    return {
      data: [
        {
          type:          'bar',
          name:          'Individual EVR (%)',
          x:             labels,
          y:             evrPct,
          marker:        { color: '#32493F' },
          hovertemplate: '%{x}: %{y:.2f}% variance<extra></extra>',
        },
        {
          type:          'scatter',
          mode:          'lines+markers',
          name:          'Cumulative EVR (%)',
          x:             labels,
          y:             cvrPct,
          line:          { color: '#C25E3A', width: 2 },
          marker:        { color: '#C25E3A', size: 6 },
          hovertemplate: '%{x} cumulative: %{y:.2f}%<extra></extra>',
        },
      ],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor:  'rgba(0,0,0,0)',
        font:          BASE_FONT,
        margin:        { t: 20, r: 20, b: 48, l: 54 },
        xaxis:         { ...GRID_STYLE, title: { text: 'Principal Component', font: { size: 11, color: '#1C2A22' } } },
        yaxis:         { ...GRID_STYLE, range: [0, 102], title: { text: 'Explained Variance (%)', font: { size: 11, color: '#1C2A22' } } },
        legend:        { orientation: 'h', y: 1.12, x: 0 },
      },
    }
  }, [pca])

  return (
    <PlotlyChart
      data={plotData.data}
      layout={plotData.layout}
      style={{ width: '100%', height: '290px' }}
    />
  )
}

/* ─────────────────────────────────────────────────────────────────
   3. PCA Component Loadings Horizontal Bar Chart
───────────────────────────────────────────────────────────────── */
export function PcaLoadingsBarChart({
  pca,
  componentIndex,
}: {
  pca:            PcaResult
  componentIndex: number
}) {
  const plotData = useMemo(() => {
    const comps = rankPcaLoadingsPerComponent(pca)
    const comp = comps[componentIndex] ?? comps[0]
    if (!comp) return null

    const ordered = [...comp.rankedLoadings].reverse()
    return {
      data: [
        {
          type:          'bar',
          orientation:   'h',
          x:             ordered.map((l) => l.loading),
          y:             ordered.map((l) => l.feature),
          marker: {
            color: ordered.map((l) => (l.loading >= 0 ? '#2D4A3E' : '#C25E3A')),
          },
          hovertemplate: '%{y}: %{x:.4f}<extra></extra>',
        },
      ],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor:  'rgba(0,0,0,0)',
        font:          BASE_FONT,
        margin:        { t: 16, r: 20, b: 44, l: 120 },
        xaxis:         { ...GRID_STYLE, zeroline: true, title: { text: `${comp.componentLabel} Loading Weight`, font: { size: 11, color: '#1C2A22' } } },
        yaxis:         { ...GRID_STYLE },
      },
    }
  }, [pca, componentIndex])

  if (!plotData) return null

  return (
    <PlotlyChart
      data={plotData.data}
      layout={plotData.layout}
      style={{ width: '100%', height: '290px' }}
    />
  )
}

/* ─────────────────────────────────────────────────────────────────
   4. Stored t-SNE Exploratory Embedding Scatter Chart
───────────────────────────────────────────────────────────────── */
export function TsneEmbeddingScatterChart({ tsne }: { tsne: TsneResult }) {
  const plotData = useMemo(() => {
    const prep = prepareTsneVisualizationData(tsne)
    if (!prep.alignmentValid || prep.points.length === 0) return null

    const grouped = new Map<string, typeof prep.points>()
    for (const pt of prep.points) {
      const key = pt.category ?? 'All Samples'
      const list = grouped.get(key) ?? []
      list.push(pt)
      grouped.set(key, list)
    }

    const is3D = tsne.n_components === 3
    const groups = Array.from(grouped.entries())

    const data = groups.map(([cat, pts], idx) => {
      const base = {
        name:   cat,
        type:   is3D ? 'scatter3d' : 'scatter',
        mode:   'markers',
        text:   pts.map((p) => `${p.sampleId}${p.category ? ` (${p.category})` : ''}`),
        x:      pts.map((p) => p.coordinates[0]),
        y:      pts.map((p) => p.coordinates[1]),
        marker: {
          size:    is3D ? 5 : 8,
          color:   cat === 'All Samples' ? '#2D4A3E' : catColor(cat, idx),
          opacity: 0.88,
          line:    { width: 1, color: '#FFFFFF' },
        },
        hovertemplate: is3D
          ? '%{text}<br>t-SNE1=%{x:.3f}, t-SNE2=%{y:.3f}, t-SNE3=%{z:.3f}<extra></extra>'
          : '%{text}<br>t-SNE1=%{x:.3f}, t-SNE2=%{y:.3f}<extra></extra>',
      }
      return is3D ? { ...base, z: pts.map((p) => p.coordinates[2]) } : base
    })

    return {
      data,
      layout: is3D
        ? {
            paper_bgcolor: 'rgba(0,0,0,0)',
            font:          BASE_FONT,
            margin:        { t: 16, r: 16, b: 16, l: 16 },
            scene: {
              xaxis: { title: 't-SNE 1', gridcolor: '#D2DCDB' },
              yaxis: { title: 't-SNE 2', gridcolor: '#D2DCDB' },
              zaxis: { title: 't-SNE 3', gridcolor: '#D2DCDB' },
            },
            legend: { orientation: 'h', y: 1.06, x: 0 },
          }
        : {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor:  'rgba(0,0,0,0)',
            font:          BASE_FONT,
            margin:        { t: 20, r: 20, b: 48, l: 54 },
            xaxis:         { ...GRID_STYLE, title: { text: 't-SNE Dimension 1 (arbitrary units)', font: { size: 11, color: '#1C2A22' } } },
            yaxis:         { ...GRID_STYLE, title: { text: 't-SNE Dimension 2 (arbitrary units)', font: { size: 11, color: '#1C2A22' } } },
            legend:        { orientation: 'h', y: 1.1, x: 0 },
          },
    }
  }, [tsne])

  if (!plotData) {
    return (
      <div className="p-6 text-xs text-red-700 border border-red-200 bg-red-50 rounded-sm">
        Unable to render t-SNE plot due to missing or unaligned sample coordinates.
      </div>
    )
  }

  return (
    <PlotlyChart
      data={plotData.data}
      layout={plotData.layout}
      style={{ width: '100%', height: '340px' }}
    />
  )
}

/* ─────────────────────────────────────────────────────────────────
   5. Post-Hoc Cluster-Category Contingency Heatmap
───────────────────────────────────────────────────────────────── */
export function ContingencyHeatmapChart({
  contingency,
}: {
  contingency: ContingencyAgreementResult
}) {
  const plotData = useMemo(() => {
    if (!contingency.available || contingency.matrix.length === 0) return null

    const text = contingency.matrix.map((row) => row.map((v) => String(v)))
    return {
      data: [
        {
          type:          'heatmap',
          x:             contingency.category_names,
          y:             contingency.cluster_names,
          z:             contingency.matrix,
          text,
          texttemplate:  '%{text}',
          hovertemplate: '%{y} vs %{x}: %{z} sample(s)<extra></extra>',
          colorscale:    [
            [0.0, '#F5F7F5'],
            [0.5, '#6F9383'],
            [1.0, '#1C2A22'],
          ],
          showscale: false,
        },
      ],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor:  'rgba(0,0,0,0)',
        font:          BASE_FONT,
        margin:        { t: 18, r: 20, b: 54, l: 100 },
        xaxis:         { ...GRID_STYLE, title: { text: 'Known Category Label (Post-Hoc)', font: { size: 11, color: '#1C2A22' } } },
        yaxis:         { ...GRID_STYLE, autorange: 'reversed', title: { text: 'Unsupervised Cluster', font: { size: 11, color: '#1C2A22' } } },
      },
    }
  }, [contingency])

  if (!plotData) return null

  return (
    <PlotlyChart
      data={plotData.data}
      layout={plotData.layout}
      style={{ width: '100%', height: '270px' }}
    />
  )
}
