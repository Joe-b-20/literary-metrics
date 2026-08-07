import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { motion } from 'framer-motion'
import { fetchBook, fetchCorpusIndex, fetchSimilarities } from '../lib/api'
import {
  arcShapeLabel,
  authorLine,
  clusterColor,
  dimLabel,
  formatNumber,
  formatWords,
  markdownLite,
} from '../lib/format'
import type { BookDetail, BookSummary, CorpusIndex, Similarities } from '../lib/types'
import ArcChart from '../components/ArcChart'
import { EmotionsChapterChart, PacingChapterChart } from '../components/ChapterCharts'
import ExplainerDropdown from '../components/ExplainerDropdown'
import FingerprintRadar from '../components/FingerprintRadar'
import MetricsGallery from '../components/MetricsGallery'

type SimsStatus = 'loading' | 'ready' | 'missing'

function neighborsFromMatrix(
  bookId: string,
  sims: Similarities | null,
  limit = 5,
): { neighbor_book_id: string; score: number }[] {
  const matrix = sims?.composite
  if (!matrix?.ids?.length || !matrix.matrix?.length) return []
  const idx = matrix.ids.indexOf(bookId)
  if (idx < 0) return []
  const row = matrix.matrix[idx]
  if (!row) return []
  return matrix.ids
    .map((id, j) => ({ neighbor_book_id: id, score: row[j] ?? 0 }))
    .filter((n) => n.neighbor_book_id !== bookId)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
}

const fadeUp = {
  initial: { opacity: 0, y: 10 },
  animate: { opacity: 1, y: 0 },
}

export default function BookPage() {
  const { bookId = '' } = useParams()
  const [book, setBook] = useState<BookDetail | null>(null)
  const [corpus, setCorpus] = useState<CorpusIndex | null>(null)
  const [sims, setSims] = useState<Similarities | null>(null)
  const [simsStatus, setSimsStatus] = useState<SimsStatus>('loading')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    setBook(null)
    setCorpus(null)
    setSims(null)
    setSimsStatus('loading')
    setError(null)

    if (!bookId) {
      setError('Missing book id')
      return
    }

    Promise.all([fetchBook(bookId), fetchCorpusIndex()])
      .then(([b, c]) => {
        if (cancelled) return
        setBook(b)
        setCorpus(c)
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message || 'Failed to load book')
      })

    fetchSimilarities()
      .then((s) => {
        if (cancelled) return
        setSims(s)
        setSimsStatus('ready')
      })
      .catch(() => {
        if (cancelled) return
        setSims(null)
        setSimsStatus('missing')
      })

    return () => {
      cancelled = true
    }
  }, [bookId])

  const booksById = useMemo(() => {
    const map: Record<string, BookSummary> = {}
    corpus?.books.forEach((b) => {
      map[b.book_id] = b
    })
    return map
  }, [corpus])

  const neighbors = useMemo(() => {
    const fromIndex = corpus?.neighbors?.[bookId] || []
    if (fromIndex.length) return fromIndex
    return neighborsFromMatrix(bookId, sims)
  }, [corpus, bookId, sims])

  const cluster =
    book?.cluster ??
    corpus?.clusters?.[bookId] ??
    corpus?.books.find((b) => b.book_id === bookId)?.cluster

  if (error) {
    return (
      <div className="book-folio">
        <div className="error" role="alert">
          {error}
        </div>
      </div>
    )
  }

  if (!book || !corpus) {
    return (
      <div className="book-folio">
        <div className="loading" aria-live="polite">
          Loading measurements…
        </div>
      </div>
    )
  }

  const shapes = book.arcs?.shapes || []
  const primaryShape = shapes.find((s) => s.arc === 'sentiment') || shapes[0]
  const dims = corpus.fingerprint_dimensions || []
  const changePoints = book.change_points || []
  const hasMetrics = book.metrics != null && Object.keys(book.metrics).length > 0
  const cognitive =
    typeof book.cognitive_texture?.composite === 'number'
      ? book.cognitive_texture.composite.toFixed(2)
      : typeof book.cognitive_texture?.score === 'number'
        ? book.cognitive_texture.score.toFixed(2)
        : null

  const supportParts = [
    authorLine(book),
    `${formatWords(book.n_words)} words`,
    `${formatNumber(book.n_chapters)} chapters`,
  ]
  if (arcShapeLabel(primaryShape)) supportParts.push(`${arcShapeLabel(primaryShape)} arc`)

  return (
    <div className="book-folio">
      <style>{`
        .book-folio {
          color: var(--ink, #161b22);
          font-family: var(--font-body, 'Manrope', ui-sans-serif, system-ui, sans-serif);
        }
        .book-folio .error {
          color: var(--danger, #9b3b32);
        }
        .book-folio__hero {
          padding-bottom: 1.75rem;
          margin-bottom: 0.25rem;
          border-bottom: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__brand {
          display: block;
          margin-bottom: 0.85rem;
          font-size: 0.72rem;
          letter-spacing: 0.14em;
          text-transform: uppercase;
          color: var(--muted, #6b7582);
        }
        .book-folio__brand-name {
          color: var(--accent, #1a6b63);
        }
        .book-folio__title {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: clamp(2.15rem, 5.2vw, 3.35rem);
          font-weight: 600;
          letter-spacing: -0.02em;
          line-height: 1.12;
          max-width: 18ch;
          margin: 0 0 0.85rem;
          color: var(--ink, #161b22);
        }
        .book-folio__support {
          margin: 0;
          max-width: 54ch;
          font-size: 1.02rem;
          line-height: 1.5;
          color: var(--ink-soft, #3a4450);
        }
        .book-folio__support .sep {
          margin: 0 0.45em;
          color: var(--muted, #6b7582);
        }
        .book-folio__cluster {
          color: inherit;
          font-weight: 500;
        }
        .book-folio__cta {
          display: flex;
          flex-wrap: wrap;
          gap: 0.65rem;
          margin-top: 1.35rem;
        }
        .book-folio__cta .btn {
          border-radius: var(--radius, 4px);
        }
        .book-folio__cta .btn--primary {
          background: var(--accent, #1a6b63);
          color: #f4f6f8;
          border: 1px solid transparent;
        }
        .book-folio__cta .btn--primary:hover {
          opacity: 0.92;
          transform: none;
        }
        .book-folio__cta .btn--ghost {
          color: var(--ink, #161b22);
          border: 1px solid var(--line-strong, rgba(22, 27, 34, 0.22));
          background: transparent;
        }
        .book-folio__cta .btn--ghost:hover {
          background: var(--accent-soft, rgba(26, 107, 99, 0.12));
          transform: none;
        }
        .book-folio__sections {
          display: flex;
          flex-direction: column;
        }
        .book-folio__section {
          padding: 2.15rem 0;
          border-bottom: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__section:last-child {
          border-bottom: none;
        }
        .book-folio__head {
          margin-bottom: 1.1rem;
          max-width: 54ch;
        }
        .book-folio__head h2 {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: clamp(1.35rem, 2.4vw, 1.65rem);
          font-weight: 600;
          letter-spacing: -0.02em;
          margin: 0 0 0.4rem;
          color: var(--ink, #161b22);
        }
        .book-folio__head p {
          margin: 0;
          font-size: 0.95rem;
          color: var(--muted, #6b7582);
          line-height: 1.45;
        }
        .book-folio__meta {
          display: flex;
          flex-wrap: wrap;
          gap: 1.5rem 2.25rem;
          margin: 0;
          padding: 0;
          list-style: none;
        }
        .book-folio__meta li {
          min-width: 7rem;
        }
        .book-folio__meta dt,
        .book-folio__meta .label {
          display: block;
          font-size: 0.68rem;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          color: var(--muted, #6b7582);
          margin-bottom: 0.25rem;
        }
        .book-folio__meta .value {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: 1.25rem;
          color: var(--ink, #161b22);
        }
        .book-folio__dims {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
          gap: 0.55rem 1.25rem;
          margin-top: 1.25rem;
          padding-top: 1.1rem;
          border-top: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__dim {
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          padding: 0.35rem 0;
        }
        .book-folio__dim-name {
          font-size: 0.78rem;
          color: var(--ink-soft, #3a4450);
        }
        .book-folio__dim-val {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: 1.05rem;
          font-variant-numeric: tabular-nums;
          color: var(--ink, #161b22);
        }
        .book-folio__neighbors {
          display: flex;
          flex-direction: column;
        }
        .book-folio__neighbor {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          gap: 1rem;
          padding: 0.85rem 0;
          border-bottom: 1px solid var(--line, rgba(22, 27, 34, 0.12));
          transition: color 160ms ease;
        }
        .book-folio__neighbor:first-child {
          border-top: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__neighbor:hover {
          color: var(--accent, #1a6b63);
        }
        .book-folio__neighbor strong {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-weight: 600;
          display: block;
        }
        .book-folio__neighbor .muted {
          color: var(--muted, #6b7582);
          font-size: 0.86rem;
          margin-top: 0.15rem;
        }
        .book-folio__score {
          font-variant-numeric: tabular-nums;
          font-size: 0.92rem;
          color: var(--accent, #1a6b63);
          flex-shrink: 0;
        }
        .book-folio__cp {
          display: flex;
          flex-direction: column;
        }
        .book-folio__cp-item {
          display: grid;
          grid-template-columns: 4.5rem 1fr;
          gap: 1rem;
          padding: 1rem 0;
          border-bottom: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__cp-item:first-child {
          border-top: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__cp-pos {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: 1.2rem;
          color: var(--accent, #1a6b63);
        }
        .book-folio__cp-meta {
          font-size: 0.78rem;
          letter-spacing: 0.04em;
          color: var(--muted, #6b7582);
          margin-bottom: 0.35rem;
        }
        .book-folio__cp-item p {
          margin: 0;
          font-size: 0.92rem;
          color: var(--ink-soft, #3a4450);
          line-height: 1.45;
        }
        .book-folio__chapter-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 0;
        }
        .book-folio__chapter-grid > .book-folio__section {
          padding-right: 1.5rem;
        }
        .book-folio__chapter-grid > .book-folio__section + .book-folio__section {
          padding-left: 1.5rem;
          padding-right: 0;
          border-left: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__report article {
          padding: 1.15rem 0;
          border-top: 1px solid var(--line, rgba(22, 27, 34, 0.12));
        }
        .book-folio__report article:first-of-type {
          border-top: none;
          padding-top: 0;
        }
        .book-folio__report h3 {
          font-family: var(--font-display, 'Newsreader', Georgia, serif);
          font-size: 1.1rem;
          margin: 0 0 0.55rem;
        }
        .book-folio__report p,
        .book-folio__report li {
          color: var(--ink-soft, #3a4450);
          font-size: 0.95rem;
          line-height: 1.55;
        }
        .book-folio__report p {
          margin: 0 0 0.55rem;
        }
        .book-folio__report ul {
          margin: 0.35rem 0 0;
          padding-left: 1.15rem;
        }
        .book-folio .empty {
          border-style: solid;
          border-color: var(--line, rgba(22, 27, 34, 0.12));
          background: var(--bg-elevated, #f4f6f8);
          color: var(--muted, #6b7582);
        }
        .book-folio .explainer-row {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem 0.85rem;
          margin-bottom: 0.85rem;
        }
        @media (max-width: 820px) {
          .book-folio__chapter-grid {
            grid-template-columns: 1fr;
          }
          .book-folio__chapter-grid > .book-folio__section {
            padding-right: 0;
          }
          .book-folio__chapter-grid > .book-folio__section + .book-folio__section {
            padding-left: 0;
            border-left: none;
          }
          .book-folio__cp-item {
            grid-template-columns: 3.5rem 1fr;
          }
        }
      `}</style>

      <motion.header
        className="book-folio__hero"
        {...fadeUp}
        transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
      >
        <span className="book-folio__brand">
          <span className="book-folio__brand-name">Book Analyzer</span>
          {' · '}measured edition
        </span>
        <h1 className="book-folio__title">{book.title}</h1>
        <p className="book-folio__support">
          {supportParts.map((part, i) => (
            <span key={part}>
              {i > 0 ? <span className="sep" aria-hidden>·</span> : null}
              {part}
            </span>
          ))}
          {cluster != null ? (
            <>
              <span className="sep" aria-hidden>
                ·
              </span>
              <span className="book-folio__cluster" style={{ color: clusterColor(cluster) }}>
                cluster {cluster}
                {book.is_outlier ? ' · outlier' : ''}
              </span>
            </>
          ) : null}
        </p>
        <div className="book-folio__cta">
          <Link className="btn btn--primary" to={`/compare?a=${encodeURIComponent(book.book_id)}`}>
            Compare
          </Link>
          <Link className="btn btn--ghost" to="/">
            Back to library
          </Link>
        </div>
      </motion.header>

      <div className="book-folio__sections">
        <motion.section
          className="book-folio__section"
          aria-labelledby="book-measures-heading"
          {...fadeUp}
          transition={{ delay: 0.06, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-measures-heading">Reading measures</h2>
            <p>Scale and texture of the edition before the arcs.</p>
          </div>
          <ul className="book-folio__meta">
            <li>
              <span className="label">Language</span>
              <span className="value">{String(book.language || '—')}</span>
            </li>
            <li>
              <span className="label">Sentences</span>
              <span className="value">{formatNumber(book.n_sentences)}</span>
            </li>
            <li>
              <span className="label">Paragraphs</span>
              <span className="value">{formatNumber(book.n_paragraphs)}</span>
            </li>
            <li>
              <span className="label">Cognitive texture</span>
              <span className="value">{cognitive ?? '—'}</span>
              <ExplainerDropdown id="cognitive_texture" compact />
            </li>
            <li>
              <span className="label">Change points</span>
              <span className="value">{changePoints.length}</span>
              <ExplainerDropdown id="change_points" compact />
            </li>
          </ul>
        </motion.section>

        <motion.section
          className="book-folio__section"
          aria-labelledby="book-arcs-heading"
          {...fadeUp}
          transition={{ delay: 0.1, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-arcs-heading">Narrative arcs</h2>
            <p>Sentiment, emotion intensity, and pacing over normalized book position.</p>
          </div>
          <ExplainerDropdown id="narrative_arcs" />
          <div className="explainer-row">
            <ExplainerDropdown id="sentiment" compact />
            <ExplainerDropdown id="emotion_intensity" compact />
            <ExplainerDropdown id="pacing" compact />
          </div>
          {book.arcs?.binned?.length ? (
            <ArcChart binned={book.arcs.binned} changePoints={changePoints} />
          ) : (
            <div className="empty">No arc measurements available for this book.</div>
          )}
        </motion.section>

        <motion.section
          className="book-folio__section"
          aria-labelledby="book-fingerprint-heading"
          {...fadeUp}
          transition={{ delay: 0.12, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-fingerprint-heading">Stylistic fingerprint</h2>
            <p>Corpus-normalized dimensions that place this book among its peers.</p>
          </div>
          <ExplainerDropdown id="fingerprint" />
          <FingerprintRadar
            books={[{ label: book.title, fingerprint: book.fingerprint || {} }]}
            dimensions={dims}
            reference={corpus.books}
          />
          {dims.length === 0 ? (
            <div className="empty">No fingerprint dimensions in this corpus pack.</div>
          ) : (
            <div className="book-folio__dims">
              {dims.slice(0, 12).map((dim) => (
                <div key={dim} className="book-folio__dim">
                  <span className="book-folio__dim-name">{dimLabel(dim)}</span>
                  <span className="book-folio__dim-val">
                    {typeof book.fingerprint?.[dim] === 'number'
                      ? (book.fingerprint[dim] as number).toFixed(3)
                      : '—'}
                  </span>
                  <ExplainerDropdown dim={dim} fallbackDoc={corpus.fingerprint_docs?.[dim]} compact />
                </div>
              ))}
            </div>
          )}
        </motion.section>

        <motion.section
          className="book-folio__section"
          aria-labelledby="book-neighbors-heading"
          {...fadeUp}
          transition={{ delay: 0.14, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-neighbors-heading">Nearest neighbors</h2>
            <p>Titles with the strongest composite resemblance in this corpus.</p>
          </div>
          <ExplainerDropdown id="nearest_neighbors" />
          {neighbors.length > 0 ? (
            <div className="book-folio__neighbors">
              {neighbors.map((n) => {
                const nb = booksById[n.neighbor_book_id]
                return (
                  <Link
                    key={n.neighbor_book_id}
                    to={`/book/${n.neighbor_book_id}`}
                    className="book-folio__neighbor"
                  >
                    <div>
                      <strong>{nb?.title || n.neighbor_book_id}</strong>
                      <div className="muted">{nb ? authorLine(nb) : ''}</div>
                    </div>
                    <span className="book-folio__score">
                      {typeof n.score === 'number' ? n.score.toFixed(3) : '—'}
                    </span>
                  </Link>
                )
              })}
            </div>
          ) : simsStatus === 'loading' && !(corpus.neighbors?.[bookId]?.length) ? (
            <div className="loading" aria-live="polite">
              Loading similarity neighbors…
            </div>
          ) : simsStatus === 'missing' && !(corpus.neighbors?.[bookId]?.length) ? (
            <div className="empty" role="status">
              Similarity matrices unavailable — neighbors cannot be computed from the pack.
            </div>
          ) : (
            <div className="empty">No neighbors recorded for this book.</div>
          )}
        </motion.section>

        <motion.section
          className="book-folio__section"
          aria-labelledby="book-changepoints-heading"
          {...fadeUp}
          transition={{ delay: 0.16, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-changepoints-heading">Change points</h2>
            <p>Multi-signal shifts where the narrative measurement turns.</p>
          </div>
          <ExplainerDropdown id="change_points" />
          {changePoints.length === 0 ? (
            <div className="empty">No change points detected for this book.</div>
          ) : (
            <div className="book-folio__cp">
              {changePoints.slice(0, 6).map((cp, i) => (
                <div key={`${cp.position ?? 'x'}-${i}`} className="book-folio__cp-item">
                  <div className="book-folio__cp-pos">
                    {cp.position != null ? cp.position.toFixed(2) : '—'}
                  </div>
                  <div>
                    <div className="book-folio__cp-meta">
                      importance {cp.importance != null ? cp.importance.toFixed(2) : '—'}
                      {cp.n_signals != null ? ` · ${cp.n_signals} signals` : ''}
                    </div>
                    <p>{cp.explanation || 'Shift detected across measurement channels.'}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </motion.section>

        <div className="book-folio__chapter-grid">
          <motion.section
            className="book-folio__section"
            aria-labelledby="book-emotions-heading"
            {...fadeUp}
            transition={{ delay: 0.18, duration: 0.4 }}
          >
            <div className="book-folio__head">
              <h2 id="book-emotions-heading">Emotions by chapter</h2>
              <p>Stacked emotion mix across chapters.</p>
            </div>
            <ExplainerDropdown id="emotions_chapter" />
            {book.emotions_chapter?.length ? (
              <EmotionsChapterChart rows={book.emotions_chapter} />
            ) : (
              <div className="empty">No chapter emotion series for this book.</div>
            )}
          </motion.section>

          <motion.section
            className="book-folio__section"
            aria-labelledby="book-pacing-heading"
            {...fadeUp}
            transition={{ delay: 0.2, duration: 0.4 }}
          >
            <div className="book-folio__head">
              <h2 id="book-pacing-heading">Pacing by chapter</h2>
              <p>Average pacing and dialogue density.</p>
            </div>
            <ExplainerDropdown id="pacing_chapter" />
            {book.pacing_chapter?.length ? (
              <PacingChapterChart rows={book.pacing_chapter} />
            ) : (
              <div className="empty">No chapter pacing series for this book.</div>
            )}
          </motion.section>
        </div>

        <motion.section
          className="book-folio__section"
          aria-labelledby="book-metrics-heading"
          {...fadeUp}
          transition={{ delay: 0.22, duration: 0.4 }}
        >
          <div className="book-folio__head">
            <h2 id="book-metrics-heading">Full metrics</h2>
            <p>
              Pipeline measurements across sentiment, emotions, pacing, dialogue, syntax,
              readability, lexical stats, entities, and topics.
            </p>
          </div>
          <ExplainerDropdown id="metrics_gallery" />
          {hasMetrics ? (
            <MetricsGallery metrics={book.metrics} />
          ) : (
            <div className="empty" role="status">
              Metrics gallery is empty for this pack — export or enrich metrics to populate it.
            </div>
          )}
        </motion.section>

        {book.written_report?.sections?.length ? (
          <motion.section
            className="book-folio__section book-folio__report"
            aria-labelledby="book-report-heading"
            {...fadeUp}
            transition={{ delay: 0.24, duration: 0.4 }}
          >
            <div className="book-folio__head">
              <h2 id="book-report-heading">Written report</h2>
              <p>Deterministic narrative generated from the measurements.</p>
            </div>
            <ExplainerDropdown id="written_report" />
            {book.written_report.sections
              .filter((s) => s.available !== false)
              .map((sec) => (
                <article key={sec.key} className="report-section">
                  <h3>{sec.title}</h3>
                  {(sec.paragraphs || []).map((p, i) => (
                    <p key={i} dangerouslySetInnerHTML={{ __html: markdownLite(p) }} />
                  ))}
                  {sec.bullets?.length ? (
                    <ul>
                      {sec.bullets.map((b, i) => (
                        <li key={i} dangerouslySetInnerHTML={{ __html: markdownLite(b) }} />
                      ))}
                    </ul>
                  ) : null}
                </article>
              ))}
          </motion.section>
        ) : null}
      </div>
    </div>
  )
}
