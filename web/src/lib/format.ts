import type { ArcShape, BookSummary, Fingerprint } from './types'

export function formatNumber(n: number | null | undefined, digits = 0): string {
  if (n == null || Number.isNaN(n)) return '—'
  return new Intl.NumberFormat('en-US', {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(n)
}

export function formatWords(n: number | null | undefined): string {
  if (n == null) return '—'
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`
  return formatNumber(n)
}

export function formatDuration(sec: number | null | undefined): string {
  if (sec == null || Number.isNaN(sec)) return '—'
  const total = Math.max(0, Math.round(sec))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`
  return `${m}m`
}

export function authorLine(book: Pick<BookSummary, 'authors'>): string {
  return book.authors?.length ? book.authors.join(', ') : 'Unknown author'
}

export function dimLabel(dim: string): string {
  return dim
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export function uniqueTitles(books: BookSummary[]): BookSummary[] {
  const seen = new Set<string>()
  const out: BookSummary[] = []
  for (const b of books) {
    const title = (b.title || '').toLowerCase()
    const author = (b.authors?.[0] || '').toLowerCase()
    const key = `${title}::${author}`
    if (seen.has(key)) continue
    seen.add(key)
    out.push(b)
  }
  return out
}

/** Min-max normalize fingerprint values across a corpus for radar charts. */
export function normalizeFingerprints(
  books: { fingerprint: Fingerprint }[],
  dimensions: string[],
): number[][] {
  const mins: number[] = []
  const maxs: number[] = []
  for (const dim of dimensions) {
    const vals = books
      .map((b) => b.fingerprint[dim])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    mins.push(vals.length ? Math.min(...vals) : 0)
    maxs.push(vals.length ? Math.max(...vals) : 1)
  }
  return books.map((b) =>
    dimensions.map((dim, i) => {
      const v = b.fingerprint[dim]
      if (typeof v !== 'number' || !Number.isFinite(v)) return 0
      const span = maxs[i] - mins[i]
      if (span <= 1e-12) return 0.5
      return (v - mins[i]) / span
    }),
  )
}

export function arcShapeLabel(shape?: ArcShape | null): string | null {
  if (!shape) return null
  const label = shape.assigned_shape || shape.best_template || shape.alternatives?.[0]?.template
  return label ? label.replace(/-/g, ' ') : null
}

export const CLUSTER_COLORS = [
  '#3d8b7a',
  '#c4a35a',
  '#6b8cae',
  '#b56b5a',
  '#7a6b9a',
  '#5a8f6b',
  '#a67c52',
  '#4a7a8c',
]

export function clusterColor(cluster: number | null | undefined): string {
  if (cluster == null) return '#6b7280'
  return CLUSTER_COLORS[Math.abs(cluster) % CLUSTER_COLORS.length]
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

/** Escape HTML, then apply a tiny markdown subset (**bold**, `code`). */
export function markdownLite(text: string): string {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
}
