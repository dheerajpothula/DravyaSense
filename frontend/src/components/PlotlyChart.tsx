import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

/**
 * Thin React wrapper around Plotly.js.
 *
 * Uses `Plotly.react` which both creates and updates the plot efficiently.
 * The plot is purged on unmount to free DOM and memory resources.
 *
 * data / layout / config should be memoised by the parent to avoid
 * unnecessary re-renders.
 */

export interface PlotlyPointClick {
  customdata?:  unknown
  text?:        string
  pointIndex?:  number
  curveNumber?: number
}

export interface PlotlyChartProps {
  data:          any[]
  layout:        any
  config?:       any
  style?:        React.CSSProperties
  className?:    string
  onPointClick?: (point: PlotlyPointClick) => void
}

export default function PlotlyChart({
  data, layout, config, style, className, onPointClick,
}: PlotlyChartProps) {
  const ref = useRef<HTMLDivElement>(null)
  const onPointClickRef = useRef(onPointClick)
  onPointClickRef.current = onPointClick

  useEffect(() => {
    const el = ref.current as (HTMLDivElement & {
      on?: (event: string, cb: (ev: any) => void) => void
      removeAllListeners?: (event: string) => void
    }) | null
    if (!el) return

    Plotly.react(
      el,
      data,
      layout,
      config ?? { displayModeBar: false, responsive: true },
    )

    const clickHandler = (ev: any) => {
      const pt = ev?.points?.[0]
      if (!pt || !onPointClickRef.current) return
      onPointClickRef.current({
        customdata:  pt.customdata,
        text:        typeof pt.text === 'string' ? pt.text : undefined,
        pointIndex:  typeof pt.pointIndex === 'number' ? pt.pointIndex : undefined,
        curveNumber: typeof pt.curveNumber === 'number' ? pt.curveNumber : undefined,
      })
    }

    el.removeAllListeners?.('plotly_click')
    el.on?.('plotly_click', clickHandler)

    return () => {
      el.removeAllListeners?.('plotly_click')
      Plotly.purge(el)
    }
  }, [data, layout, config])

  return <div ref={ref} className={className} style={style} />
}
