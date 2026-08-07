import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ArcBin, ChangePoint } from '../lib/types'
import { useChartTheme } from '../lib/theme'

const FONT = "Manrope, ui-sans-serif, system-ui, sans-serif"

type Props = {
  binned?: ArcBin[]
  changePoints?: ChangePoint[]
  height?: number
  arcs?: string[]
  arcLabels?: Record<string, string>
}

function buildRows(binned: ArcBin[], arcs: string[]) {
  const byPos = new Map<number, Record<string, number>>()
  for (const arc of arcs) {
    for (const pt of binned.filter((b) => b.arc === arc)) {
      const key = Math.round(pt.position_norm * 1000) / 1000
      const row = byPos.get(key) || { position: key }
      row[arc] = pt.value
      byPos.set(key, row)
    }
  }
  return [...byPos.values()].sort((a, b) => (a.position as number) - (b.position as number))
}

export default function ArcChart({
  binned = [],
  changePoints = [],
  height = 360,
  arcs = ['sentiment', 'emotion_intensity', 'pacing'],
  arcLabels = {},
}: Props) {
  const c = useChartTheme()
  const data = buildRows(binned, arcs)
  const markers = changePoints.filter((cp) => cp.position != null).slice(0, 8)
  const activeArcs = arcs.filter((arc) => data.some((row) => typeof row[arc] === 'number'))

  const arcColors: Record<string, string> = {
    sentiment: c.accent,
    emotion_intensity: c.secondary,
    pacing: c.tertiary,
    sentiment_book_0: c.accent,
    sentiment_book_1: c.secondary,
    sentiment_book_2: c.tertiary,
  }

  const tick = { fill: c.muted, fontSize: 11, fontFamily: FONT }
  const axisLabel = { fill: c.muted, fontSize: 11, fontFamily: FONT }
  const tooltipStyle = {
    background: c.paper,
    border: `1px solid ${c.line}`,
    borderRadius: 4,
    color: c.ink,
    fontFamily: FONT,
    fontSize: 12,
    boxShadow: 'none',
  }

  if (!data.length || !activeArcs.length) {
    return <div className="empty">No arc measurements available.</div>
  }

  return (
    <div className="chart-frame" style={{ height }} role="img" aria-label="Narrative arc chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 8, left: 0, bottom: 8 }}>
          <CartesianGrid stroke={c.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="position"
            type="number"
            domain={[0, 1]}
            tick={tick}
            tickFormatter={(v) => Number(v).toFixed(1)}
            stroke={c.grid}
            tickLine={false}
            axisLine={{ stroke: c.grid }}
            label={{ value: 'Book position', position: 'insideBottom', offset: -2, ...axisLabel }}
          />
          <YAxis tick={tick} width={36} stroke={c.grid} tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={tooltipStyle}
            labelStyle={{ color: c.muted, fontFamily: FONT }}
            itemStyle={{ color: c.ink, fontFamily: FONT }}
            labelFormatter={(v) => `Position ${Number(v).toFixed(2)}`}
          />
          <Legend
            wrapperStyle={{ color: c.muted, fontSize: 12, fontFamily: FONT, paddingTop: 8 }}
            formatter={(value) => arcLabels[value] || String(value).replace(/_/g, ' ')}
          />
          {activeArcs.map((arc) => (
            <Line
              key={arc}
              type="monotone"
              dataKey={arc}
              name={arc}
              stroke={arcColors[arc] || c.muted}
              strokeWidth={2.2}
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          ))}
          {markers.map((cp, i) => (
            <ReferenceDot
              key={i}
              x={cp.position as number}
              y={0}
              r={4}
              fill={c.danger}
              stroke={c.paper}
              strokeWidth={1.5}
              ifOverflow="extendDomain"
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
