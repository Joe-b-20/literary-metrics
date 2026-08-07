import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion, useReducedMotion } from 'framer-motion'
import { fetchCorpusIndex, fetchSimilarities } from '../lib/api'
import {
  arcShapeLabel,
  authorLine,
  clusterColor,
  formatNumber,
  formatWords,
  uniqueTitles,
} from '../lib/format'
import type { BookSummary, CorpusIndex, Similarities } from '../lib/types'
import ExplainerDropdown from '../components/ExplainerDropdown'
import SimilarityHeatmap from '../components/SimilarityHeatmap'

const SIM_AXES = [
  { id: 'composite', label: 'Composite', explainer: 'similarity_composite' },
  { id: 'semantic', label: 'Semantic', explainer: 'similarity_semantic' },
  { id: 'stylistic', label: 'Stylistic', explainer: 'similarity_stylistic' },
  { id: 'emotional_arc', label: 'Emotional arc', explainer: 'similarity_emotional_arc' },
  { id: 'pacing', label: 'Pacing', explainer: 'similarity_pacing' },
  { id: 'lexical', label: 'Lexical', explainer: 'similarity_lexical' },
  { id: 'topic', label: 'Topic', explainer: 'similarity_topic' },
]

export default function CorpusPage() {
  const reduceMotion = useReducedMotion()
  const [corpus, setCorpus] = useState<CorpusIndex | null>(null)
  const [sims, setSims] = useState<Similarities | null>(null)
  const [simsError, setSimsError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [cluster, setCluster] = useState<number | 'all'>('all')
  const [axis, setAxis] = useState('composite')
  const [dedupe, setDedupe] = useState(true)

  useEffect(() => {
    let cancelled = false
    fetchCorpusIndex()
      .then((c) => {
        if (!cancelled) setCorpus(c)
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message || 'Failed to load corpus')
      })
    fetchSimilarities()
      .then((s) => {
        if (cancelled) return
        setSims(s)
        setSimsError(null)
      })
      .catch((e: Error) => {
        if (cancelled) return
        setSims(null)
        setSimsError(e.message || 'Similarity matrices unavailable')
      })
    return () => {
      cancelled = true
    }
  }, [])

  const booksById = useMemo(() => {
    const map: Record<string, BookSummary> = {}
    corpus?.books.forEach((b) => {
      map[b.book_id] = b
    })
    return map
  }, [corpus])

  const clusters = useMemo(() => {
    if (!corpus) return [] as number[]
    return [...new Set(corpus.books.map((b) => b.cluster).filter((c): c is number => c != null))].sort(
      (a, b) => a - b,
    )
  }, [corpus])

  const filtered = useMemo(() => {
    if (!corpus) return [] as BookSummary[]
    let list = dedupe ? uniqueTitles(corpus.books) : corpus.books
    const q = query.trim().toLowerCase()
    if (q) {
      list = list.filter(
        (b) =>
          (b.title || '').toLowerCase().includes(q) ||
          (b.authors || []).some((a) => a.toLowerCase().includes(q)) ||
          (b.description || '').toLowerCase().includes(q),
      )
    }
    if (cluster !== 'all') list = list.filter((b) => b.cluster === cluster)
    return [...list].sort((a, b) => (a.title || '').localeCompare(b.title || ''))
  }, [corpus, query, cluster, dedupe])

  if (error) {
    return (
      <div className="corpus-page corpus-page--state">
        <div className="error" role="alert">
          <p className="corpus-state__brand">Book Analyzer</p>
          <p>No gallery data yet.</p>
          <p className="corpus-state__hint">
            Run an analysis into <code>../outputs</code>, then from <code>web/</code>:{' '}
            <code>python scripts/export_data.py</code>
          </p>
          <p className="corpus-state__detail">{error}</p>
        </div>
      </div>
    )
  }

  if (!corpus) {
    return (
      <div className="corpus-page corpus-page--state">
        <div className="loading" aria-live="polite">
          <p className="corpus-state__brand">Book Analyzer</p>
          <p>Opening the library…</p>
        </div>
      </div>
    )
  }

  const matrix = sims?.[axis]
  const activeAxis = SIM_AXES.find((a) => a.id === axis)
  const introMotion = reduceMotion
    ? { initial: false as const, animate: { opacity: 1 } }
    : {
        initial: { opacity: 0, y: 12 },
        animate: { opacity: 1, y: 0 },
        transition: { duration: 0.5, ease: [0.22, 1, 0.36, 1] as const },
      }
  const sectionMotion = reduceMotion
    ? { initial: false as const, animate: { opacity: 1 } }
    : {
        initial: { opacity: 0 },
        animate: { opacity: 1 },
        transition: { duration: 0.45, delay: 0.08, ease: 'easeOut' as const },
      }

  return (
    <div className="corpus-page">
      <motion.header className="corpus-intro page-hero" {...introMotion}>
        <p className="corpus-intro__brand">Book Analyzer</p>
        <h1>Library</h1>
        <p className="corpus-intro__lede">
          Browse the measured corpus — {corpus.n_books} editions across {clusters.length} clusters —
          then explore how they resemble one another.
        </p>

        <div className="corpus-controls">
          <div className="corpus-controls__search">
            <label htmlFor="corpus-search">Find a title</label>
            <input
              id="corpus-search"
              className="search corpus-search"
              type="search"
              placeholder="Title, author, or description"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search title, author, or description"
            />
          </div>

          <div className="corpus-controls__filters">
            <div className="corpus-filter" role="group" aria-label="Filter by cluster">
              <span className="corpus-filter__label" id="corpus-cluster-label">
                Cluster
              </span>
              <div className="corpus-filter__options" aria-labelledby="corpus-cluster-label">
                <button
                  type="button"
                  className={`corpus-filter__option ${cluster === 'all' ? 'is-active' : ''}`}
                  aria-pressed={cluster === 'all'}
                  onClick={() => setCluster('all')}
                >
                  All
                </button>
                {clusters.map((c) => (
                  <button
                    type="button"
                    key={c}
                    className={`corpus-filter__option ${cluster === c ? 'is-active' : ''}`}
                    aria-pressed={cluster === c}
                    onClick={() => setCluster(c)}
                    style={
                      cluster === c
                        ? { ['--cluster' as string]: clusterColor(c) }
                        : undefined
                    }
                  >
                    {c}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="button"
              className="corpus-dedupe"
              aria-pressed={dedupe}
              onClick={() => setDedupe((v) => !v)}
            >
              {dedupe ? 'Show editions' : 'Hide duplicates'}
            </button>
          </div>
        </div>
      </motion.header>

      <div className="corpus-body stack">
        <section className="corpus-catalog" aria-labelledby="corpus-catalog-heading">
          <header className="corpus-catalog__head">
            <div>
              <h2 id="corpus-catalog-heading">Index</h2>
              <p className="muted">
                {filtered.length} {filtered.length === 1 ? 'title' : 'titles'}
                {dedupe ? ' · duplicate editions hidden' : ''}
              </p>
            </div>
            <ExplainerDropdown id="library" />
          </header>

          {filtered.length === 0 ? (
            <div className="empty corpus-empty" role="status">
              No books match that filter.
            </div>
          ) : (
            <ul className="corpus-index">
              {filtered.map((book) => {
                const arc = arcShapeLabel(book.arc_shapes?.[0])
                return (
                  <li key={book.book_id} className="corpus-index__item">
                    <Link
                      to={`/book/${book.book_id}`}
                      className="corpus-index__link"
                      style={{ ['--cluster' as string]: clusterColor(book.cluster) }}
                    >
                      <div className="corpus-index__main">
                        <h3 className="corpus-index__title">{book.title}</h3>
                        <p className="corpus-index__author muted">{authorLine(book)}</p>
                      </div>
                      <dl className="corpus-index__meta">
                        <div>
                          <dt className="sr-only">Cluster</dt>
                          <dd>Cluster {book.cluster ?? '—'}</dd>
                        </div>
                        <div>
                          <dt className="sr-only">Length</dt>
                          <dd>{formatWords(book.n_words)}</dd>
                        </div>
                        <div>
                          <dt className="sr-only">Chapters</dt>
                          <dd>{formatNumber(book.n_chapters)} ch.</dd>
                        </div>
                        {arc ? (
                          <div>
                            <dt className="sr-only">Arc shape</dt>
                            <dd>{arc}</dd>
                          </div>
                        ) : null}
                        {book.is_outlier ? (
                          <div>
                            <dt className="sr-only">Status</dt>
                            <dd className="corpus-index__outlier">Outlier</dd>
                          </div>
                        ) : null}
                      </dl>
                    </Link>
                  </li>
                )
              })}
            </ul>
          )}
        </section>

        <motion.section
          className="corpus-similarity"
          aria-labelledby="corpus-similarity-heading"
          {...sectionMotion}
        >
          <header className="corpus-similarity__head">
            <div>
              <h2 id="corpus-similarity-heading">Similarity</h2>
              <p className="muted">Choose an axis, then read the full matrix.</p>
            </div>
            <ExplainerDropdown id="similarity" />
          </header>

          <div className="corpus-axes" role="group" aria-label="Similarity axis">
            {SIM_AXES.map((a) => (
              <button
                type="button"
                key={a.id}
                className={`corpus-axes__option ${axis === a.id ? 'is-active' : ''}`}
                aria-pressed={axis === a.id}
                onClick={() => setAxis(a.id)}
              >
                {a.label}
              </button>
            ))}
          </div>
          {activeAxis ? <ExplainerDropdown id={activeAxis.explainer} /> : null}

          {simsError ? (
            <div className="empty corpus-empty" role="status">
              Similarity matrices could not be loaded.
            </div>
          ) : matrix ? (
            <div className="corpus-similarity__heatmap">
              <SimilarityHeatmap matrix={matrix} booksById={booksById} />
            </div>
          ) : sims ? (
            <div className="empty corpus-empty">Similarity matrix unavailable for this axis.</div>
          ) : (
            <div className="loading corpus-empty" aria-live="polite">
              Loading similarity…
            </div>
          )}
        </motion.section>
      </div>
    </div>
  )
}
