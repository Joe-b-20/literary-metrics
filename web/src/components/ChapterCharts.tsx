import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useChartTheme } from '../lib/theme'

const FONT = "Manrope, ui-sans-serif, system-ui, sans-serif"
const EMOTION_KEYS = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral'] as const

type EmotionRow = Record<string, unknown>
type PacingRow = Record<string, unknown>

function chapterLabel(row: Record<string, unknown>, index: number) {
  const id = String(row.chapter_id || '')
  const m = id.match(/ch_(\d+)/)
  if (m) return `Ch ${Number(m[1]) + 1}`
  return `Ch ${index + 1}`
}

function chapterTickInterval(n: number) {
  if (n <= 8) return 0
  if (n <= 16) return 1
  if (n <= 28) return 2
  return Math.ceil(n / 10) - 1
}

export function EmotionsChapterChart({
  rows,
  height = 320,
}: {
  rows?: EmotionRow[] | null
  height?: number
}) {
  const c = useChartTheme()
  if (!rows?.length) return <div className="empty">No chapter emotion data.</div>
  const data = rows.map((r, i) => {
    const out: Record<string, string | number> = { chapter: chapterLabel(r, i) }
    for (const k of EMOTION_KEYS) {
      const v = r[k]
      out[k] = typeof v === 'number' ? v : 0
    }
    return out
  })
  const hasSeries = EMOTION_KEYS.some((k) => data.some((row) => Number(row[k]) > 0))
  if (!hasSeries) return <div className="empty">No chapter emotion data.</div>

  const emotionColors: Record<string, string> = {
    anger: c.danger,
    disgust: '#5c6b42',
    fear: c.tertiary,
    joy: c.secondary,
    sadness: '#2f6b7a',
    surprise: c.accent,
    neutral: c.muted,
  }
  const tick = { fill: c.muted, fontSize: 10, fontFamily: FONT }
  const tickY = { fill: c.muted, fontSize: 11, fontFamily: FONT }
  const tooltipStyle = {
    background: c.paper,
    border: `1px solid ${c.line}`,
    borderRadius: 4,
    color: c.ink,
    fontFamily: FONT,
    fontSize: 12,
    boxShadow: 'none',
  }

  return (
    <div className="chart-frame" style={{ height }} role="img" aria-label="Emotions by chapter chart">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 8, right: 4, left: 0, bottom: 4 }}>
          <CartesianGrid stroke={c.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="chapter"
            tick={tick}
            interval={chapterTickInterval(data.length)}
            angle={-35}
            textAnchor="end"
            height={52}
            stroke={c.grid}
            tickLine={false}
            axisLine={{ stroke: c.grid }}
          />
          <YAxis tick={tickY} width={32} stroke={c.grid} tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={tooltipStyle}
            labelStyle={{ color: c.muted, fontFamily: FONT }}
            itemStyle={{ color: c.ink, fontFamily: FONT }}
          />
          <Legend wrapperStyle={{ color: c.muted, fontSize: 11, fontFamily: FONT }} />
          {EMOTION_KEYS.map((k) => (
            <Area
              key={k}
              type="monotone"
              dataKey={k}
              stackId="1"
              stroke={emotionColors[k]}
              fill={emotionColors[k]}
              fillOpacity={0.45}
              isAnimationActive={false}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

export function PacingChapterChart({
  rows,
  height = 280,
}: {
  rows?: PacingRow[] | null
  height?: number
}) {
  const c = useChartTheme()
  if (!rows?.length) return <div className="empty">No chapter pacing data.</div>
  const data = rows.map((r, i) => ({
    chapter: chapterLabel(r, i),
    pacing: typeof r.pacing_mean === 'number' ? r.pacing_mean : 0,
    dialogue: typeof r.dialogue_density_mean === 'number' ? r.dialogue_density_mean : 0,
  }))
  const hasSeries = data.some((row) => row.pacing !== 0 || row.dialogue !== 0)
  if (!hasSeries) return <div className="empty">No chapter pacing data.</div>

  const tick = { fill: c.muted, fontSize: 10, fontFamily: FONT }
  const tickY = { fill: c.muted, fontSize: 11, fontFamily: FONT }
  const tooltipStyle = {
    background: c.paper,
    border: `1px solid ${c.line}`,
    borderRadius: 4,
    color: c.ink,
    fontFamily: FONT,
    fontSize: 12,
    boxShadow: 'none',
  }

  return (
    <div className="chart-frame" style={{ height }} role="img" aria-label="Pacing by chapter chart">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 4, left: 0, bottom: 4 }}>
          <CartesianGrid stroke={c.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="chapter"
            tick={tick}
            interval={chapterTickInterval(data.length)}
            angle={-35}
            textAnchor="end"
            height={52}
            stroke={c.grid}
            tickLine={false}
            axisLine={{ stroke: c.grid }}
          />
          <YAxis tick={tickY} width={32} stroke={c.grid} tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={tooltipStyle}
            labelStyle={{ color: c.muted, fontFamily: FONT }}
            itemStyle={{ color: c.ink, fontFamily: FONT }}
          />
          <Legend wrapperStyle={{ color: c.muted, fontSize: 11, fontFamily: FONT }} />
          <Bar dataKey="pacing" name="pacing" fill={c.accent} radius={[2, 2, 0, 0]} isAnimationActive={false} />
          <Bar
            dataKey="dialogue"
            name="dialogue density"
            fill={c.secondary}
            radius={[2, 2, 0, 0]}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
