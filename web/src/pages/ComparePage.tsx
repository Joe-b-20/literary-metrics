import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { motion } from 'framer-motion'
import { fetchBook, fetchCorpusIndex } from '../lib/api'
import { authorLine, formatWords, uniqueTitles } from '../lib/format'
import type { ArcBin, BookDetail, BookSummary, CorpusIndex } from '../lib/types'
import ArcChart from '../components/ArcChart'
import ExplainerDropdown from '../components/ExplainerDropdown'
import FingerprintRadar from '../components/FingerprintRadar'

/** Series colors: accent + cool stone companions — readable on light ground */
const COLORS = ['#1a6b63', '#3a4450', '#6b7582']

export default function ComparePage() {
  const [params, setParams] = useSearchParams()
  const [corpus, setCorpus] = useState<CorpusIndex | null>(null)
  const [details, setDetails] = useState<Record<string, BookDetail>>({})
  const [failed, setFailed] = useState<Record<string, string>>({})
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')

  const selected = useMemo(() => {
    const raw = [params.get('a'), params.get('b'), params.get('c')].filter(Boolean) as string[]
    return [...new Set(raw)].slice(0, 3)
  }, [params])

  const selectedKey = selected.join('|')

  useEffect(() => {
    let cancelled = false
    fetchCorpusIndex()
      .then((c) => {
        if (!cancelled) setCorpus(c)
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message || 'Failed to load corpus')
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    for (const id of selected) {
      if (details[id]) continue
      fetchBook(id)
        .then((b) => {
          if (cancelled) return
          setDetails((d) => (d[id] ? d : { ...d, [id]: b }))
          setFailed((f) => {
            if (!f[id]) return f
            const next = { ...f }
            delete next[id]
            return next
          })
        })
        .catch((e: Error) => {
          if (cancelled) return
          setFailed((f) => ({ ...f, [id]: e.message || 'Failed to load' }))
        })
    }
    return () => {
      cancelled = true
    }
    // details intentionally omitted: only fetch newly selected ids when selection changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedKey])

  const library = useMemo(() => {
    if (!corpus) return [] as BookSummary[]
    let list = uniqueTitles(corpus.books)
    const q = query.trim().toLowerCase()
    if (q) {
      list = list.filter(
        (b) =>
          (b.title || '').toLowerCase().includes(q) ||
          (b.authors || []).some((a) => a.toLowerCase().includes(q)),
      )
    }
    return [...list].sort((a, b) => (a.title || '').localeCompare(b.title || ''))
  }, [corpus, query])

  const booksById = useMemo(() => {
    const map: Record<string, BookSummary> = {}
    corpus?.books.forEach((b) => {
      map[b.book_id] = b
    })
    return map
  }, [corpus])

  function toggle(id: string) {
    const next = selected.includes(id)
      ? selected.filter((x) => x !== id)
      : selected.length >= 3
        ? selected
        : [...selected, id]
    const [a, b, c] = next
    const sp = new URLSearchParams()
    if (a) sp.set('a', a)
    if (b) sp.set('b', b)
    if (c) sp.set('c', c)
    setParams(sp)
  }

  const selectedBooks = selected.map((id) => details[id]).filter(Boolean) as BookDetail[]
  const stillLoading = selected.some((id) => !details[id] && !failed[id])
  const loadFailures = selected.filter((id) => failed[id])

  const overlayMeta = selectedBooks.map((b, i) => ({
    arc: `sentiment_book_${i}`,
    title: b.title,
  }))
  const overlayBins: ArcBin[] = selectedBooks.flatMap((b, i) =>
    (b.arcs?.binned || [])
      .filter((x) => x.arc === 'sentiment')
      .map((x) => ({ ...x, arc: `sentiment_book_${i}` })),
  )
  const overlayArcs = overlayMeta.map((m) => m.arc)

  if (error) return <div className="error" role="alert">{error}</div>
  if (!corpus) return <div className="loading" aria-live="polite">Loading corpus…</div>

  return (
    <div className="compare-folio">
      <style>{COMPARE_FOLIO_CSS}</style>

      <motion.header
        className="compare-folio__hero"
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
      >
        <h1>Compare</h1>
        <p>Select up to three titles and read their arcs and fingerprints side by side.</p>
        <ExplainerDropdown id="compare" />
      </motion.header>

      <motion.section
        className="compare-folio__select"
        aria-labelledby="compare-select-heading"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08, duration: 0.45 }}
      >
        <div className="compare-folio__select-bar">
          <div>
            <h2 id="compare-select-heading">Library</h2>
            <p className="compare-folio__meta" aria-live="polite">
              {selected.length} of 3 selected
            </p>
          </div>
          <label className="compare-folio__filter">
            <span className="sr-only">Filter library</span>
            <input
              id="compare-search"
              type="search"
              placeholder="Filter by title or author…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Filter library by title or author"
            />
          </label>
        </div>

        {selected.length > 0 ? (
          <ul className="compare-folio__chosen" aria-label="Currently selected books">
            {selected.map((id, i) => {
              const title = booksById[id]?.title || id
              return (
                <li key={id}>
                  <span className="compare-folio__swatch" style={{ background: COLORS[i] }} aria-hidden />
                  <span className="compare-folio__chosen-title">
                    {title}
                    {failed[id] ? <span className="compare-folio__fail"> — failed</span> : null}
                  </span>
                  <button
                    type="button"
                    className="compare-folio__clear"
                    onClick={() => toggle(id)}
                    aria-label={`Remove ${title} from comparison`}
                  >
                    Remove
                  </button>
                </li>
              )
            })}
          </ul>
        ) : null}

        {loadFailures.length > 0 ? (
          <div className="empty" role="alert">
            Could not load: {loadFailures.map((id) => booksById[id]?.title || id).join(', ')}
          </div>
        ) : null}

        {library.length === 0 ? (
          <div className="empty">No books match that filter.</div>
        ) : (
          <ul
            className="compare-folio__list"
            role="group"
            aria-labelledby="compare-select-heading"
            aria-describedby={selected.length >= 3 ? 'compare-max-hint' : undefined}
          >
            {library.map((b) => {
              const on = selected.includes(b.book_id)
              const full = !on && selected.length >= 3
              const labelId = `compare-opt-${b.book_id}`
              return (
                <li key={b.book_id}>
                  <label
                    htmlFor={`compare-cb-${b.book_id}`}
                    className={`compare-folio__row${on ? ' is-on' : ''}${full ? ' is-full' : ''}`}
                    title={full ? 'Maximum of 3 books selected' : undefined}
                  >
                    <input
                      id={`compare-cb-${b.book_id}`}
                      type="checkbox"
                      checked={on}
                      disabled={full}
                      onChange={() => toggle(b.book_id)}
                      aria-labelledby={labelId}
                    />
                    <span className="compare-folio__check" aria-hidden />
                    <span className="compare-folio__row-text">
                      <strong id={labelId}>{b.title}</strong>
                      <small>{authorLine(b)}</small>
                    </span>
                  </label>
                </li>
              )
            })}
          </ul>
        )}
        {selected.length >= 3 ? (
          <p id="compare-max-hint" className="compare-folio__hint">
            Maximum of three books. Remove one to choose another.
          </p>
        ) : null}
      </motion.section>

      {selected.length >= 1 ? (
        <div className="compare-folio__results">
          {stillLoading && selectedBooks.length === 0 ? (
            <div className="loading" aria-live="polite">
              Loading selected books…
            </div>
          ) : null}

          {selectedBooks.length >= 1 ? (
            <>
              <section className="compare-folio__block" aria-labelledby="compare-arcs-heading">
                <header className="compare-folio__block-head">
                  <div>
                    <h2 id="compare-arcs-heading">Sentiment arcs</h2>
                    <p>Overlaid smoothed sentiment trajectories through each narrative.</p>
                  </div>
                  <ExplainerDropdown id="sentiment" />
                </header>
                <ul className="compare-folio__legend" aria-label="Arc series legend">
                  {selectedBooks.map((b, i) => (
                    <li key={b.book_id}>
                      <span className="compare-folio__swatch" style={{ background: COLORS[i] }} aria-hidden />
                      <Link to={`/book/${b.book_id}`}>{b.title}</Link>
                      <span className="compare-folio__legend-meta">{formatWords(b.n_words)} words</span>
                    </li>
                  ))}
                </ul>
                {stillLoading && !overlayBins.length ? (
                  <div className="loading" aria-live="polite">
                    Loading arc data…
                  </div>
                ) : overlayBins.length ? (
                  <div className="compare-folio__chart">
                    <ArcChart
                      binned={overlayBins}
                      arcs={overlayArcs}
                      changePoints={[]}
                      arcLabels={Object.fromEntries(overlayMeta.map((m) => [m.arc, m.title]))}
                    />
                  </div>
                ) : (
                  <div className="empty">No sentiment arcs available for the selected books.</div>
                )}
              </section>

              <section className="compare-folio__block" aria-labelledby="compare-fp-heading">
                <header className="compare-folio__block-head">
                  <div>
                    <h2 id="compare-fp-heading">Fingerprints</h2>
                    <p>Stylistic dimensions normalized against the full corpus.</p>
                  </div>
                  <ExplainerDropdown id="fingerprint" />
                </header>
                <div className="compare-folio__chart compare-folio__chart--radar">
                  <FingerprintRadar
                    dimensions={corpus.fingerprint_dimensions}
                    reference={corpus.books}
                    books={selectedBooks.map((b, i) => ({
                      label: b.title,
                      fingerprint: b.fingerprint || {},
                      color: COLORS[i],
                    }))}
                  />
                </div>
              </section>
            </>
          ) : null}
        </div>
      ) : (
        <div className="empty compare-folio__empty">Select at least one book to begin comparing.</div>
      )}
    </div>
  )
}

const COMPARE_FOLIO_CSS = `
.compare-folio {
  --cf-ink: var(--ink, #161b22);
  --cf-soft: var(--ink-soft, #3a4450);
  --cf-muted: var(--muted, #6b7582);
  --cf-line: var(--line, rgba(22, 27, 34, 0.12));
  --cf-line-strong: var(--line-strong, rgba(22, 27, 34, 0.22));
  --cf-elev: var(--bg-elevated, #f4f6f8);
  --cf-accent: var(--accent, #1a6b63);
  --cf-accent-soft: var(--accent-soft, rgba(26, 107, 99, 0.12));
  color: var(--cf-ink);
}

.compare-folio__hero {
  margin-bottom: 1.75rem;
  max-width: 40rem;
}

.compare-folio__hero h1 {
  font-family: var(--font-display, Newsreader, Georgia, serif);
  font-size: clamp(2.4rem, 5.5vw, 3.6rem);
  font-weight: 500;
  letter-spacing: -0.02em;
  line-height: 1.1;
  margin: 0 0 0.65rem;
  color: var(--cf-ink);
}

.compare-folio__hero > p {
  margin: 0 0 1rem;
  font-family: var(--font-body, Manrope, sans-serif);
  font-size: 1.05rem;
  line-height: 1.55;
  color: var(--cf-soft);
  max-width: 36ch;
}

.compare-folio__select {
  margin-bottom: 2.5rem;
  padding-bottom: 1.75rem;
  border-bottom: 1px solid var(--cf-line);
}

.compare-folio__select-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem 1.5rem;
  margin-bottom: 1rem;
}

.compare-folio__select-bar h2 {
  font-family: var(--font-display, Newsreader, Georgia, serif);
  font-size: 1.35rem;
  font-weight: 500;
  margin: 0 0 0.2rem;
}

.compare-folio__meta {
  margin: 0;
  font-size: 0.82rem;
  color: var(--cf-muted);
  letter-spacing: 0.02em;
}

.compare-folio__filter {
  flex: 1 1 14rem;
  max-width: 22rem;
}

.compare-folio__filter input {
  width: 100%;
  padding: 0.65rem 0.85rem;
  border: 1px solid var(--cf-line-strong);
  border-radius: var(--radius, 4px);
  background: var(--cf-elev);
  color: var(--cf-ink);
  font-family: var(--font-body, Manrope, sans-serif);
  font-size: 0.92rem;
  outline: none;
  transition: border-color 150ms ease, box-shadow 150ms ease;
}

.compare-folio__filter input:focus-visible {
  border-color: var(--cf-accent);
  box-shadow: 0 0 0 2px var(--cf-accent-soft);
}

.compare-folio__chosen {
  list-style: none;
  margin: 0 0 1rem;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 0;
  border: 1px solid var(--cf-line);
  border-radius: var(--radius, 4px);
  background: var(--cf-elev);
  overflow: hidden;
}

.compare-folio__chosen li {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.55rem 0.75rem;
  border-bottom: 1px solid var(--cf-line);
  font-size: 0.9rem;
}

.compare-folio__chosen li:last-child {
  border-bottom: none;
}

.compare-folio__swatch {
  flex: 0 0 auto;
  width: 0.55rem;
  height: 0.55rem;
  border-radius: 1px;
}

.compare-folio__chosen-title {
  flex: 1 1 auto;
  min-width: 0;
  font-weight: 500;
}

.compare-folio__fail {
  color: var(--danger, #9b3b32);
  font-weight: 400;
}

.compare-folio__clear {
  flex: 0 0 auto;
  padding: 0.25rem 0.45rem;
  border: none;
  background: transparent;
  color: var(--cf-muted);
  font-family: var(--font-body, Manrope, sans-serif);
  font-size: 0.78rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  cursor: pointer;
}

.compare-folio__clear:hover {
  color: var(--cf-ink);
}

.compare-folio__clear:focus-visible {
  outline: 2px solid var(--cf-accent);
  outline-offset: 2px;
}

.compare-folio__list {
  list-style: none;
  margin: 0;
  padding: 0;
  max-height: min(42vh, 22rem);
  overflow: auto;
  border: 1px solid var(--cf-line);
  border-radius: var(--radius, 4px);
  background: var(--cf-elev);
  scrollbar-gutter: stable;
}

.compare-folio__list > li {
  border-bottom: 1px solid var(--cf-line);
}

.compare-folio__list > li:last-child {
  border-bottom: none;
}

.compare-folio__row {
  display: flex;
  align-items: flex-start;
  gap: 0.75rem;
  padding: 0.7rem 0.85rem;
  cursor: pointer;
  transition: background 140ms ease;
}

.compare-folio__row:hover {
  background: rgba(26, 107, 99, 0.06);
}

.compare-folio__row.is-on {
  background: var(--cf-accent-soft);
}

.compare-folio__row.is-full {
  opacity: 0.45;
  cursor: not-allowed;
}

.compare-folio__row input {
  position: absolute;
  opacity: 0;
  width: 1px;
  height: 1px;
  pointer-events: none;
}

.compare-folio__check {
  flex: 0 0 auto;
  width: 1rem;
  height: 1rem;
  margin-top: 0.15rem;
  border: 1.5px solid var(--cf-line-strong);
  border-radius: 2px;
  background: #fff;
  position: relative;
}

.compare-folio__row.is-on .compare-folio__check {
  border-color: var(--cf-accent);
  background: var(--cf-accent);
}

.compare-folio__row.is-on .compare-folio__check::after {
  content: '';
  position: absolute;
  left: 0.22rem;
  top: 0.05rem;
  width: 0.28rem;
  height: 0.5rem;
  border: solid #fff;
  border-width: 0 1.5px 1.5px 0;
  transform: rotate(45deg);
}

.compare-folio__row:focus-within {
  outline: 2px solid var(--cf-accent);
  outline-offset: -2px;
}

.compare-folio__row-text {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
  min-width: 0;
}

.compare-folio__row-text strong {
  font-family: var(--font-body, Manrope, sans-serif);
  font-weight: 560;
  font-size: 0.95rem;
  color: var(--cf-ink);
}

.compare-folio__row-text small {
  font-size: 0.8rem;
  color: var(--cf-muted);
}

.compare-folio__hint {
  margin: 0.65rem 0 0;
  font-size: 0.8rem;
  color: var(--cf-muted);
}

.compare-folio__results {
  display: flex;
  flex-direction: column;
  gap: 3rem;
}

.compare-folio__block {
  padding: 0;
  border: none;
  background: transparent;
}

.compare-folio__block-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem 1.25rem;
  margin-bottom: 1.25rem;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid var(--cf-line);
}

.compare-folio__block-head h2 {
  font-family: var(--font-display, Newsreader, Georgia, serif);
  font-size: clamp(1.45rem, 3vw, 1.85rem);
  font-weight: 500;
  margin: 0 0 0.35rem;
  letter-spacing: -0.015em;
}

.compare-folio__block-head p {
  margin: 0;
  max-width: 42ch;
  font-size: 0.92rem;
  color: var(--cf-soft);
  line-height: 1.5;
}

.compare-folio__legend {
  list-style: none;
  margin: 0 0 1.25rem;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}

@media (min-width: 640px) {
  .compare-folio__legend {
    flex-direction: row;
    flex-wrap: wrap;
    gap: 0.75rem 1.75rem;
  }
}

.compare-folio__legend li {
  display: flex;
  align-items: baseline;
  gap: 0.5rem;
  font-size: 0.9rem;
}

.compare-folio__legend a {
  color: var(--cf-ink);
  text-decoration: underline;
  text-decoration-color: transparent;
  text-underline-offset: 0.15em;
  transition: text-decoration-color 140ms ease;
}

.compare-folio__legend a:hover {
  text-decoration-color: var(--cf-accent);
}

.compare-folio__legend a:focus-visible {
  outline: 2px solid var(--cf-accent);
  outline-offset: 2px;
}

.compare-folio__legend-meta {
  color: var(--cf-muted);
  font-size: 0.78rem;
}

.compare-folio__chart {
  min-height: 22rem;
  width: 100%;
}

.compare-folio__chart--radar {
  min-height: 26rem;
  max-width: 36rem;
}

.compare-folio__empty {
  margin-top: 0.5rem;
}

@media (max-width: 639px) {
  .compare-folio__select-bar {
    flex-direction: column;
    align-items: stretch;
  }

  .compare-folio__filter {
    max-width: none;
  }

  .compare-folio__list {
    max-height: min(50vh, 18rem);
  }

  .compare-folio__chart,
  .compare-folio__chart--radar {
    min-height: 18rem;
    max-width: none;
  }

  .compare-folio__results {
    gap: 2.25rem;
  }
}
`
