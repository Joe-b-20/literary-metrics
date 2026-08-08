import { Fragment, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import type { BookSummary, SimilarityMatrix } from '../lib/types'
import { useChartTheme } from '../lib/theme'

type Props = {
  matrix: SimilarityMatrix
  booksById: Record<string, BookSummary>
  maxLabels?: number
}

function parseRgb(cssColor: string): [number, number, number] {
  const hex = cssColor.trim()
  if (hex.startsWith('#') && (hex.length === 7 || hex.length === 4)) {
    const full =
      hex.length === 4
        ? `#${hex[1]}${hex[1]}${hex[2]}${hex[2]}${hex[3]}${hex[3]}`
        : hex
    return [
      parseInt(full.slice(1, 3), 16),
      parseInt(full.slice(3, 5), 16),
      parseInt(full.slice(5, 7), 16),
    ]
  }
  const m = hex.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i)
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])]
  return [26, 107, 99]
}

function lerpColor(a: [number, number, number], b: [number, number, number], t: number) {
  const u = Math.max(0, Math.min(1, t))
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * u)},${Math.round(a[1] + (b[1] - a[1]) * u)},${Math.round(a[2] + (b[2] - a[2]) * u)})`
}

export default function SimilarityHeatmap({ matrix, booksById, maxLabels = 24 }: Props) {
  const c = useChartTheme()
  const [hover, setHover] = useState<{ a: string; b: string; score: number | null } | null>(null)

  const low = useMemo(() => {
    const cs = getComputedStyle(document.documentElement)
    return parseRgb(cs.getPropertyValue('--chart-heatmap-low').trim() || '#e8ebf0')
  }, [c.theme])
  const mid = useMemo(() => {
    const cs = getComputedStyle(document.documentElement)
    return parseRgb(cs.getPropertyValue('--chart-heatmap-mid').trim() || '#6aa8a0')
  }, [c.theme])
  const high = useMemo(() => {
    const cs = getComputedStyle(document.documentElement)
    return parseRgb(cs.getPropertyValue('--chart-heatmap-high').trim() || c.accent)
  }, [c.theme, c.accent])

  const color = (v: number) => {
    const t = Math.max(0, Math.min(1, v))
    if (t < 0.5) return lerpColor(low, mid, t / 0.5)
    return lerpColor(mid, high, (t - 0.5) / 0.5)
  }

  const ramp = `linear-gradient(90deg, rgb(${low.join(',')}), rgb(${mid.join(',')}), rgb(${high.join(',')}))`

  const { ids, labels, cells, size } = useMemo(() => {
    const allIds = matrix.ids || []
    const allMatrix = matrix.matrix || []
    const allLabels = allIds.map((id) => {
      const b = booksById[id]
      const title = b?.title || id
      return title.length > 18 ? `${title.slice(0, 16)}…` : title
    })
    const step = allIds.length > maxLabels ? Math.ceil(allIds.length / maxLabels) : 1
    const keep = allIds.map((_, i) => i).filter((i) => i % step === 0)
    const ids = keep.map((i) => allIds[i])
    const labels = keep.map((i) => allLabels[i])
    const cells = keep.map((ri) =>
      keep.map((ci) => {
        const row = allMatrix[ri]
        const v = row?.[ci]
        // Distinguish unavailable/unsupported (null) from genuine low similarity (0).
        return typeof v === 'number' && Number.isFinite(v) ? v : null
      }),
    )
    return { ids, labels, cells, size: ids.length }
  }, [matrix, booksById, maxLabels])

  if (size < 2) {
    return (
      <div className="empty">
        Need at least two compared books to draw a similarity heatmap.
      </div>
    )
  }

  const cell = Math.max(14, Math.min(28, Math.floor(520 / Math.max(size, 1))))

  return (
    <div className="heatmap">
      <div className="heatmap__scroll">
        <div
          className="heatmap__grid"
          role="grid"
          aria-label="Book similarity heatmap"
          style={{
            gridTemplateColumns: `120px repeat(${size}, ${cell}px)`,
            gridTemplateRows: `90px repeat(${size}, ${cell}px)`,
          }}
        >
          <div className="heatmap__corner" />
          {labels.map((label, i) => (
            <div
              key={`c-${ids[i]}`}
              className="heatmap__col-label"
              title={booksById[ids[i]]?.title || ids[i]}
            >
              {label}
            </div>
          ))}
          {ids.map((rowId, ri) => (
            <Fragment key={`row-${rowId}`}>
              <div className="heatmap__row-label" title={booksById[rowId]?.title || rowId}>
                <Link to={`/book/${rowId}`}>{labels[ri]}</Link>
              </div>
              {ids.map((colId, ci) => {
                const score = cells[ri][ci]
                const unavailable = score === null
                const aTitle = booksById[rowId]?.title || rowId
                const bTitle = booksById[colId]?.title || colId
                const label = unavailable
                  ? `${aTitle} versus ${bTitle}: unavailable`
                  : `${aTitle} versus ${bTitle}: ${score!.toFixed(3)}`
                return (
                  <button
                    key={`${rowId}-${colId}`}
                    type="button"
                    className={`heatmap__cell${unavailable ? ' heatmap__cell--unavailable' : ''}`}
                    style={{
                      background: unavailable ? 'var(--chart-heatmap-unavailable, #c5c9d0)' : color(score!),
                      width: cell,
                      height: cell,
                    }}
                    aria-label={label}
                    title={label}
                    onMouseEnter={() => setHover({ a: rowId, b: colId, score })}
                    onFocus={() => setHover({ a: rowId, b: colId, score })}
                    onMouseLeave={() => setHover(null)}
                    onBlur={() => setHover(null)}
                  />
                )
              })}
            </Fragment>
          ))}
        </div>
      </div>
      <div className="heatmap__legend" aria-hidden>
        <span>Low</span>
        <div className="heatmap__ramp" style={{ background: ramp }} />
        <span>High</span>
        <span className="heatmap__unavailable-swatch" title="Unsupported or unavailable comparison" />
        <span>Unavailable</span>
      </div>
      {hover ? (
        <p className="heatmap__hover muted" aria-live="polite">
          <strong>{booksById[hover.a]?.title || hover.a}</strong>
          {' ↔ '}
          <strong>{booksById[hover.b]?.title || hover.b}</strong>
          {': '}
          {hover.score === null ? 'unavailable' : hover.score.toFixed(3)}
        </p>
      ) : (
        <p className="heatmap__hover muted">Hover or focus a cell to read the pair score.</p>
      )}
    </div>
  )
}
