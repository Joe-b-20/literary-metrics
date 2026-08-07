import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Legend,
  Tooltip,
} from 'recharts'
import { dimLabel, normalizeFingerprints } from '../lib/format'
import type { Fingerprint } from '../lib/types'
import { useChartTheme } from '../lib/theme'

type BookFp = {
  label: string
  fingerprint: Fingerprint
  color?: string
}

type Props = {
  books: BookFp[]
  dimensions: string[]
  reference?: { fingerprint: Fingerprint }[]
  height?: number
}

export default function FingerprintRadar({ books, dimensions, reference, height = 420 }: Props) {
  const c = useChartTheme()
  const dims = (dimensions || []).slice(0, 12)
  const colors = [c.accent, c.secondary, c.tertiary, c.danger]

  if (!books.length || !dims.length) {
    return <div className="empty">No fingerprint available.</div>
  }

  const basis = reference && reference.length ? reference : books
  const values = normalizeFingerprints(
    [
      ...basis.map((b) => ({ fingerprint: b.fingerprint || {} })),
      ...books.map((b) => ({ fingerprint: b.fingerprint || {} })),
    ],
    dims,
  ).slice(-books.length)

  const data = dims.map((dim, di) => {
    const row: Record<string, string | number> = { dim: dimLabel(dim), key: dim }
    books.forEach((_, bi) => {
      row[`book_${bi}`] = Math.round((values[bi]?.[di] ?? 0) * 1000) / 1000
    })
    return row
  })

  const tooltipStyle = {
    background: c.paper,
    border: `1px solid ${c.line}`,
    borderRadius: 4,
    color: c.ink,
    boxShadow: 'none',
  }

  return (
    <div className="chart-frame" style={{ height }} role="img" aria-label="Stylistic fingerprint radar chart">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={data} cx="50%" cy="50%" outerRadius="72%">
          <PolarGrid stroke={c.grid} />
          <PolarAngleAxis dataKey="dim" tick={{ fill: c.inkSoft, fontSize: 10 }} />
          <PolarRadiusAxis
            angle={30}
            domain={[0, 1]}
            tick={{ fill: c.muted, fontSize: 9 }}
            axisLine={false}
          />
          <Tooltip contentStyle={tooltipStyle} />
          {books.length > 1 ? (
            <Legend wrapperStyle={{ color: c.inkSoft, fontSize: 12 }} />
          ) : null}
          {books.map((b, i) => {
            const stroke = b.color || colors[i % colors.length]
            return (
              <Radar
                key={`${b.label}-${i}`}
                name={b.label}
                dataKey={`book_${i}`}
                stroke={stroke}
                fill={stroke}
                fillOpacity={0.18}
                strokeWidth={2}
                isAnimationActive={false}
              />
            )
          })}
        </RadarChart>
      </ResponsiveContainer>
    </div>
  )
}
