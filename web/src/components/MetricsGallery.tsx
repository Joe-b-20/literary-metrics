import {
  useCallback,
  useId,
  useMemo,
  useState,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import ExplainerDropdown from './ExplainerDropdown'
import type { BookMetrics } from '../lib/types'
import { useChartTheme } from '../lib/theme'

type Tab = {
  id: string
  label: string
  explainer: string
  available: (m: BookMetrics) => boolean
}

const TABS: Tab[] = [
  { id: 'sentiment', label: 'Sentiment', explainer: 'metric_sentiment', available: (m) => !!(m.sentiment_trajectory?.length || m.sentiment_chapter?.length) },
  { id: 'emotions', label: 'Emotions', explainer: 'metric_emotions', available: (m) => !!m.emotional_dynamics?.length },
  { id: 'pacing', label: 'Pacing', explainer: 'metric_pacing', available: (m) => !!m.pacing_trajectory?.length },
  { id: 'dialogue', label: 'Dialogue', explainer: 'metric_dialogue', available: (m) => !!m.dialogue?.length },
  { id: 'chapters', label: 'Chapter lengths', explainer: 'metric_chapter_lengths', available: (m) => !!m.chapter_lengths?.length },
  { id: 'syntax', label: 'Syntax', explainer: 'metric_syntax', available: (m) => !!(m.syntax_chapter?.length || m.syntax_trajectory?.length) },
  { id: 'readability', label: 'Readability', explainer: 'metric_readability', available: (m) => !!m.readability?.length },
  { id: 'lexical', label: 'Lexical', explainer: 'metric_lexical', available: (m) => !!m.lexical_diversity },
  { id: 'entities', label: 'Entities', explainer: 'metric_entities', available: (m) => !!(m.entities_top?.length || m.entity_timeline?.length) },
  { id: 'topics', label: 'Topics', explainer: 'metric_topics', available: (m) => !!(m.topic_prevalence?.length || m.topics_by_chapter?.length) },
  { id: 'lengths', label: 'Sentence lengths', explainer: 'metric_sentence_lengths', available: (m) => !!m.sentence_length_distribution?.length },
  { id: 'cognitive', label: 'Cognitive texture', explainer: 'cognitive_texture', available: (m) => !!m.cognitive_components?.length },
]

function ChartBox({ children, height = 320, label }: { children: ReactNode; height?: number; label?: string }) {
  return (
    <div className="chart-frame" style={{ height }} role="img" aria-label={label}>
      <ResponsiveContainer width="100%" height="100%">
        {children as ReactElement}
      </ResponsiveContainer>
    </div>
  )
}

function EmptyPanel({ children }: { children: ReactNode }) {
  return <div className="empty empty--inset">{children}</div>
}

function entityTimelineWide(rows: NonNullable<BookMetrics['entity_timeline']>) {
  const chapters = [...new Set(rows.map((r) => r.chapter))].filter(Boolean)
  const entities = [...new Set(rows.map((r) => r.entity))].filter(Boolean) as string[]
  return chapters.map((chapter) => {
    const row: Record<string, string | number | null> = { chapter: chapter as string }
    for (const e of entities) {
      const hit = rows.find((r) => r.chapter === chapter && r.entity === e)
      row[e] = hit?.mentions ?? 0
    }
    return row
  })
}

function topicsWide(rows: NonNullable<BookMetrics['topics_by_chapter']>) {
  const chapters = [...new Set(rows.map((r) => r.chapter))]
  const topics = [...new Set(rows.map((r) => r.topic))].slice(0, 8)
  return chapters.map((chapter) => {
    const row: Record<string, string | number | null> = { chapter }
    for (const t of topics) {
      const hit = rows.find((r) => r.chapter === chapter && r.topic === t)
      row[t] = hit?.share ?? hit?.count ?? 0
    }
    return { row, topics }
  })
}

export default function MetricsGallery({ metrics }: { metrics?: BookMetrics | null }) {
  const c = useChartTheme()
  const SERIES = useMemo(
    () => ({
      accent: c.accent,
      accentSoft: c.accent,
      secondary: c.tertiary,
      tertiary: c.secondary,
      danger: c.danger,
      neutral: c.muted,
    }),
    [c],
  )
  const TICK = useMemo(() => ({ fill: c.muted, fontSize: 11 }), [c.muted])
  const TICK_SM = useMemo(() => ({ fill: c.muted, fontSize: 10 }), [c.muted])
  const GRID = c.grid
  const TOOLTIP_STYLE = useMemo(
    () => ({
      background: c.paper,
      border: `1px solid ${c.line}`,
      borderRadius: 4,
      color: c.ink,
      boxShadow: 'none',
    }),
    [c],
  )
  const ENTITY_COLORS = useMemo(
    () => [c.accent, c.tertiary, c.secondary, c.danger, '#4a6b5a', c.muted, '#8a5a3a', '#2a5a6a'],
    [c],
  )

  const baseId = useId()
  const availableTabs = useMemo(
    () => (metrics ? TABS.filter((t) => t.available(metrics)) : []),
    [metrics],
  )
  const [tab, setTab] = useState<string>('')
  const active = availableTabs.find((t) => t.id === tab)?.id || availableTabs[0]?.id
  const activeTab = availableTabs.find((t) => t.id === active)

  const selectTab = useCallback((id: string) => setTab(id), [])

  const onTabListKeyDown = useCallback(
    (e: KeyboardEvent<HTMLDivElement>) => {
      if (!availableTabs.length || !active) return
      const idx = availableTabs.findIndex((t) => t.id === active)
      if (idx < 0) return

      let next = -1
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        next = (idx + 1) % availableTabs.length
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        next = (idx - 1 + availableTabs.length) % availableTabs.length
      } else if (e.key === 'Home') {
        next = 0
      } else if (e.key === 'End') {
        next = availableTabs.length - 1
      }
      if (next < 0) return
      e.preventDefault()
      selectTab(availableTabs[next].id)
      const el = document.getElementById(`${baseId}-tab-${availableTabs[next].id}`)
      el?.focus()
    },
    [active, availableTabs, baseId, selectTab],
  )

  if (!metrics || !availableTabs.length) {
    return (
      <div className="metrics-gallery">
        <div className="empty">No extended metrics in this pack.</div>
      </div>
    )
  }

  const m = metrics
  const panelId = `${baseId}-panel-${active}`

  return (
    <div className="metrics-gallery">
      <div
        className="tabs tabs--underline"
        role="tablist"
        aria-label="Metric panels"
        onKeyDown={onTabListKeyDown}
      >
        {availableTabs.map((t) => {
          const selected = active === t.id
          return (
            <button
              key={t.id}
              type="button"
              id={`${baseId}-tab-${t.id}`}
              role="tab"
              className={`tabs__tab ${selected ? 'is-active' : ''}`}
              aria-selected={selected}
              aria-controls={`${baseId}-panel-${t.id}`}
              tabIndex={selected ? 0 : -1}
              onClick={() => selectTab(t.id)}
            >
              {t.label}
            </button>
          )
        })}
      </div>

      <ExplainerDropdown id={activeTab?.explainer} />

      <div
        className="tabs__panel"
        role="tabpanel"
        id={panelId}
        aria-labelledby={active ? `${baseId}-tab-${active}` : undefined}
      >
        {active === 'sentiment' ? (
          <div className="stack">
            {m.sentiment_trajectory?.length ? (
              <ChartBox label="Sentiment trajectory">
                <LineChart data={m.sentiment_trajectory}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="position" type="number" domain={[0, 1]} tick={TICK} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Line type="monotone" dataKey="compound_smoothed" name="smoothed" stroke={SERIES.accent} dot={false} strokeWidth={2} isAnimationActive={false} />
                  <Line type="monotone" dataKey="compound" name="raw" stroke={SERIES.accent} strokeOpacity={0.35} dot={false} isAnimationActive={false} />
                </LineChart>
              </ChartBox>
            ) : null}
            {m.sentiment_chapter?.length ? (
              <ChartBox height={280} label="Sentiment by chapter">
                <BarChart data={m.sentiment_chapter}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="chapter" tick={TICK_SM} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Bar dataKey="pos" stackId="a" fill={SERIES.accent} isAnimationActive={false} />
                  <Bar dataKey="neu" stackId="a" fill={SERIES.neutral} isAnimationActive={false} />
                  <Bar dataKey="neg" stackId="a" fill={SERIES.danger} isAnimationActive={false} />
                </BarChart>
              </ChartBox>
            ) : null}
            {!m.sentiment_trajectory?.length && !m.sentiment_chapter?.length ? (
              <EmptyPanel>No sentiment series in this pack.</EmptyPanel>
            ) : null}
          </div>
        ) : null}

        {active === 'emotions' && m.emotional_dynamics ? (
          <div className="stack">
            <ChartBox label="Emotional intensity and entropy">
              <LineChart data={m.emotional_dynamics}>
                <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                <XAxis dataKey="chapter" tick={TICK_SM} />
                <YAxis tick={TICK} width={40} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                <Line type="monotone" dataKey="intensity" stroke={SERIES.tertiary} strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="emotion_entropy" stroke={SERIES.secondary} strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartBox>
            <ChartBox label="Emotion composition by chapter">
              <AreaChart data={m.emotional_dynamics}>
                <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                <XAxis dataKey="chapter" tick={TICK_SM} />
                <YAxis tick={TICK} width={40} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend />
                {['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral'].map((k, i) => (
                  <Area key={k} type="monotone" dataKey={k} stackId="1" stroke={ENTITY_COLORS[i % ENTITY_COLORS.length]} fill={ENTITY_COLORS[i % ENTITY_COLORS.length]} fillOpacity={0.45} isAnimationActive={false} />
                ))}
              </AreaChart>
            </ChartBox>
            {m.emotion_summary ? (
              <dl className="meta-list">
                <div className="meta-list__item">
                  <dt>Intensity</dt>
                  <dd>
                    {typeof m.emotion_summary.intensity_mean === 'number'
                      ? m.emotion_summary.intensity_mean.toFixed(3)
                      : '—'}
                  </dd>
                </div>
                <div className="meta-list__item">
                  <dt>Volatility</dt>
                  <dd>
                    {typeof m.emotion_summary.intensity_volatility === 'number'
                      ? m.emotion_summary.intensity_volatility.toFixed(3)
                      : '—'}
                  </dd>
                </div>
                <div className="meta-list__item">
                  <dt>Entropy</dt>
                  <dd>
                    {typeof m.emotion_summary.entropy_mean === 'number'
                      ? m.emotion_summary.entropy_mean.toFixed(3)
                      : '—'}
                  </dd>
                </div>
              </dl>
            ) : null}
          </div>
        ) : null}

        {active === 'pacing' && m.pacing_trajectory ? (
          <ChartBox label="Pacing trajectory">
            <LineChart data={m.pacing_trajectory}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis dataKey="position" type="number" domain={[0, 1]} tick={TICK} />
              <YAxis tick={TICK} width={40} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend />
              {'pacing_smoothed' in (m.pacing_trajectory[0] || {}) ? (
                <Line type="monotone" dataKey="pacing_smoothed" stroke={SERIES.secondary} strokeWidth={2} dot={false} isAnimationActive={false} />
              ) : null}
              {'pacing_score' in (m.pacing_trajectory[0] || {}) ? (
                <Line type="monotone" dataKey="pacing_score" stroke={SERIES.secondary} strokeOpacity={0.4} dot={false} isAnimationActive={false} />
              ) : null}
              {'pacing_acceleration' in (m.pacing_trajectory[0] || {}) ? (
                <Line type="monotone" dataKey="pacing_acceleration" stroke={SERIES.tertiary} dot={false} isAnimationActive={false} />
              ) : null}
            </LineChart>
          </ChartBox>
        ) : null}

        {active === 'dialogue' && m.dialogue ? (
          <ChartBox label="Dialogue ratios by chapter">
            <BarChart data={m.dialogue}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis dataKey="chapter" tick={TICK_SM} />
              <YAxis tick={TICK} width={40} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend />
              <Bar dataKey="dialogue_word_ratio" name="dialogue word ratio" fill={SERIES.accent} radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="dialogue_sentence_ratio" name="dialogue sentence ratio" fill={SERIES.tertiary} radius={[2, 2, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ChartBox>
        ) : null}

        {active === 'chapters' && m.chapter_lengths ? (
          <ChartBox label="Chapter lengths">
            <BarChart data={m.chapter_lengths}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis dataKey="chapter" tick={TICK_SM} />
              <YAxis tick={TICK} width={48} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend />
              <Bar dataKey="n_words" name="words" fill={SERIES.accent} radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="avg_sentence_words" name="avg sentence words" fill={SERIES.tertiary} radius={[2, 2, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ChartBox>
        ) : null}

        {active === 'syntax' ? (
          <div className="stack">
            {m.syntax_chapter?.length ? (
              <ChartBox label="Syntax by chapter">
                <LineChart data={m.syntax_chapter}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="chapter" tick={TICK_SM} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Line type="monotone" dataKey="dep_tree_depth_mean" name="syntax depth" stroke={SERIES.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="clause_density" name="clause density" stroke={SERIES.tertiary} strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="passive_rate" name="passive rate" stroke={SERIES.danger} strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ChartBox>
            ) : null}
            {m.syntax_trajectory?.length ? (
              <ChartBox label="Syntax trajectory">
                <LineChart data={m.syntax_trajectory}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="position" type="number" domain={[0, 1]} tick={TICK} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  <Line type="monotone" dataKey="dep_tree_depth_mean" name="depth" stroke={SERIES.accent} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="clause_density" name="clauses" stroke={SERIES.secondary} dot={false} isAnimationActive={false} />
                </LineChart>
              </ChartBox>
            ) : null}
            {!m.syntax_chapter?.length && !m.syntax_trajectory?.length ? (
              <EmptyPanel>No syntax series in this pack.</EmptyPanel>
            ) : null}
          </div>
        ) : null}

        {active === 'readability' && m.readability ? (
          <ChartBox label="Readability by chapter">
            <LineChart data={m.readability}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis dataKey="chapter" tick={TICK_SM} />
              <YAxis tick={TICK} width={40} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Legend />
              <Line type="monotone" dataKey="flesch_reading_ease" name="Flesch ease" stroke={SERIES.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="flesch_kincaid_grade" name="FK grade" stroke={SERIES.tertiary} strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="gunning_fog" name="Gunning fog" stroke={SERIES.secondary} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ChartBox>
        ) : null}

        {active === 'lexical' && m.lexical_diversity ? (
          <div className="stack">
            <div className="stat-row" style={{ margin: 0 }}>
              {(['ttr', 'mattr', 'mtld', 'hapax_ratio', 'vocab_size', 'n_tokens'] as const).map((k) => (
                <div className="stat" key={k}>
                  <div className="stat__label">{k.replace(/_/g, ' ')}</div>
                  <div className="stat__value" style={{ fontSize: '1.2rem' }}>
                    {typeof m.lexical_diversity?.[k] === 'number'
                      ? Number(m.lexical_diversity[k]).toFixed(k === 'vocab_size' || k === 'n_tokens' ? 0 : 3)
                      : '—'}
                  </div>
                </div>
              ))}
            </div>
            {m.keywords?.length ? (
              <ul className="keyword-list">
                {m.keywords.slice(0, 16).map((kw, i) => {
                  const label = String(kw.term || kw.keyword || kw.lemma || kw.word || `kw${i}`)
                  const score = kw.score ?? kw.weight ?? kw.count
                  return (
                    <li key={i} className="keyword-list__item">
                      <span className="keyword-list__term">{label}</span>
                      {typeof score === 'number' ? (
                        <span className="keyword-list__score muted">{score.toFixed(2)}</span>
                      ) : null}
                    </li>
                  )
                })}
              </ul>
            ) : null}
          </div>
        ) : null}

        {active === 'entities' ? (
          <div className="stack">
            {m.entities_top?.length ? (
              <ChartBox label="Top entities">
                <BarChart
                  data={m.entities_top.map((row) => ({
                    ...row,
                    canonical_name: String(
                      row.canonical_name || row.name || row.entity || 'entity',
                    ),
                  }))}
                  layout="vertical"
                  margin={{ left: 24 }}
                >
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis type="number" tick={TICK} />
                  <YAxis type="category" dataKey="canonical_name" width={100} tick={TICK} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Bar dataKey="frequency" fill={SERIES.accent} radius={[0, 2, 2, 0]} isAnimationActive={false} />
                </BarChart>
              </ChartBox>
            ) : null}
            {m.entity_timeline?.length ? (
              <ChartBox label="Entity mentions over chapters">
                <LineChart data={entityTimelineWide(m.entity_timeline)}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="chapter" tick={TICK_SM} />
                  <YAxis tick={TICK} width={36} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  {[...new Set(m.entity_timeline.map((r) => r.entity))].slice(0, 8).map((e, i) => (
                    <Line
                      key={String(e)}
                      type="monotone"
                      dataKey={String(e)}
                      stroke={ENTITY_COLORS[i % ENTITY_COLORS.length]}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              </ChartBox>
            ) : null}
            {m.entity_cooccurrence?.length ? (
              <div className="neighbor-list">
                {m.entity_cooccurrence.slice(0, 10).map((row, i) => (
                  <div key={i} className="neighbor">
                    <div>
                      <strong>
                        {row.name_a} · {row.name_b}
                      </strong>
                      <div className="muted">{row.scope || 'co-occurrence'}</div>
                    </div>
                    <span className="meta-list__value">{row.cooccurrence_count}</span>
                  </div>
                ))}
              </div>
            ) : null}
            {!m.entities_top?.length && !m.entity_timeline?.length && !m.entity_cooccurrence?.length ? (
              <EmptyPanel>No entity metrics in this pack.</EmptyPanel>
            ) : null}
          </div>
        ) : null}

        {active === 'topics' ? (
          <div className="stack">
            {m.topic_prevalence?.length ? (
              <ChartBox height={280} label="Topic prevalence">
                <BarChart data={m.topic_prevalence}>
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="topic" tick={{ fill: c.muted, fontSize: 9 }} interval={0} angle={-25} textAnchor="end" height={70} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Bar dataKey="count" fill={SERIES.tertiary} radius={[2, 2, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ChartBox>
            ) : null}
            {m.topics_by_chapter?.length ? (
              <ChartBox label="Topics by chapter">
                <AreaChart
                  data={(() => {
                    const built = topicsWide(m.topics_by_chapter!)
                    return built.map((b) => b.row)
                  })()}
                >
                  <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                  <XAxis dataKey="chapter" tick={TICK_SM} />
                  <YAxis tick={TICK} width={40} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend />
                  {[...new Set(m.topics_by_chapter.map((r) => r.topic))].slice(0, 8).map((t, i) => (
                    <Area
                      key={t}
                      type="monotone"
                      dataKey={t}
                      stackId="1"
                      stroke={ENTITY_COLORS[i % ENTITY_COLORS.length]}
                      fill={ENTITY_COLORS[i % ENTITY_COLORS.length]}
                      fillOpacity={0.4}
                      isAnimationActive={false}
                    />
                  ))}
                </AreaChart>
              </ChartBox>
            ) : null}
            {!m.topic_prevalence?.length && !m.topics_by_chapter?.length ? (
              <EmptyPanel>No topic metrics in this pack.</EmptyPanel>
            ) : null}
          </div>
        ) : null}

        {active === 'lengths' && m.sentence_length_distribution ? (
          <ChartBox label="Sentence length distribution">
            <BarChart data={m.sentence_length_distribution}>
              <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
              <XAxis dataKey="bin" tick={TICK_SM} interval={0} angle={-30} textAnchor="end" height={55} />
              <YAxis tick={TICK} width={40} />
              <Tooltip contentStyle={TOOLTIP_STYLE} />
              <Bar dataKey="count" fill={SERIES.secondary} radius={[2, 2, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ChartBox>
        ) : null}

        {active === 'cognitive' && m.cognitive_components ? (
          <div className="stack">
            <ChartBox label="Cognitive texture components">
              <BarChart
                data={m.cognitive_components.filter((c) => c.available !== false)}
                layout="vertical"
                margin={{ left: 16 }}
              >
                <CartesianGrid stroke={GRID} strokeDasharray="3 3" />
                <XAxis type="number" domain={[0, 1]} tick={TICK} />
                <YAxis
                  type="category"
                  dataKey="component"
                  width={130}
                  tick={{ fill: c.inkSoft, fontSize: 10 }}
                  tickFormatter={(v) => String(v).replace(/_/g, ' ')}
                />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="normalized_value" name="normalized" fill={SERIES.accent} radius={[0, 2, 2, 0]} isAnimationActive={false} />
              </BarChart>
            </ChartBox>
            <p className="muted">
              Composite score:{' '}
              {typeof m.cognitive_composite === 'number' ? m.cognitive_composite.toFixed(3) : '—'}
            </p>
          </div>
        ) : null}
      </div>
    </div>
  )
}
