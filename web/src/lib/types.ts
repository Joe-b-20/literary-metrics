export type Fingerprint = Record<string, number | null | undefined>

export type ArcShape = {
  arc: string
  assigned_shape?: string | null
  best_template?: string
  best_similarity?: number
  similarity?: number
  confidence?: string
  alternatives?: { template: string; similarity: number }[]
}

export type ArcBin = {
  arc: string
  bin: number
  position_norm: number
  value: number
  n_points?: number
  kind?: string
}

export type ArcData = {
  arcs?: string[]
  shapes?: ArcShape[]
  summary?: Record<string, unknown>[]
  templates?: string[]
  binned?: ArcBin[]
}

export type ChangePoint = {
  position: number | null
  importance: number | null
  strength: number | null
  n_signals: number | null
  signals: string[] | string | null
  explanation: string | null
}

export type ReportSection = {
  key: string
  title: string
  available?: boolean
  paragraphs?: string[]
  bullets?: string[]
}

export type WrittenReport = {
  book_id: string
  title: string
  sections: ReportSection[]
}

export type BookSummary = {
  book_id: string
  title: string
  authors: string[]
  description?: string | null
  n_chapters?: number | null
  n_sentences?: number | null
  n_words?: number | null
  language?: string | null
  cluster?: number | null
  is_outlier?: boolean
  fingerprint: Fingerprint
  figures?: string[]
  arc_shapes?: ArcShape[]
}

export type Neighbor = {
  neighbor_book_id: string
  score?: number
  rank?: number
  explanation?: string
}

export type CorpusIndex = {
  n_books: number
  fingerprint_dimensions: string[]
  fingerprint_docs: Record<string, string>
  books: BookSummary[]
  clusters: Record<string, number>
  outliers: string[]
  duplicates: unknown
  neighbors: Record<string, Neighbor[]>
  neighbors_by_type?: Record<string, Record<string, Neighbor[]>>
  run: {
    run_id?: string
    device?: string
    n_books?: number
    n_failures?: number
    duration_sec?: number
  }
}

export type SimilarityMatrix = {
  ids: string[]
  matrix: number[][]
}

export type Similarities = Record<string, SimilarityMatrix>

export type BookDetail = BookSummary & {
  n_paragraphs?: number | null
  arcs?: ArcData | null
  cognitive_texture?: {
    score?: number
    composite?: number
    components?: unknown
    weights?: Record<string, number>
    explanation?: string
    [key: string]: unknown
  } | null
  change_points?: ChangePoint[]
  emotions_chapter?: Record<string, unknown>[]
  pacing_chapter?: Record<string, unknown>[]
  written_report?: WrittenReport | null
  sentiment_slim?: {
    position?: number
    compound?: number
    compound_smoothed?: number
    pos?: number
    neg?: number
  }[]
  metrics?: BookMetrics | null
}

export type BookMetrics = {
  chapter_lengths?: Record<string, unknown>[]
  dialogue?: Record<string, unknown>[]
  sentiment_chapter?: Record<string, unknown>[]
  sentiment_trajectory?: Record<string, unknown>[]
  emotional_dynamics?: Record<string, unknown>[]
  emotion_summary?: Record<string, unknown>
  lexical_diversity?: Record<string, unknown>
  lexical_style_markers?: Record<string, unknown>[]
  keywords?: Record<string, unknown>[]
  syntax_trajectory?: Record<string, unknown>[]
  syntax_chapter?: Record<string, unknown>[]
  readability?: Record<string, unknown>[]
  entities_top?: Record<string, unknown>[]
  entity_timeline?: {
    entity?: string
    chapter?: string
    chapter_id?: string
    mentions?: number | null
    label?: string
  }[]
  entity_cooccurrence?: {
    name_a?: string
    name_b?: string
    cooccurrence_count?: number
    scope?: string
  }[]
  topic_labels?: Record<string, string>
  topics_by_chapter?: {
    chapter: string
    topic_id?: number | null
    topic: string
    count?: number | null
    share?: number | null
  }[]
  topic_prevalence?: { topic_id: number; topic: string; count: number }[]
  pacing_trajectory?: Record<string, unknown>[]
  cognitive_components?: {
    component?: string
    available?: boolean
    normalized_value?: number | null
    raw_value?: number | null
    definition?: string
    weight_used?: number | null
  }[]
  cognitive_composite?: number | null
  sentence_length_distribution?: { bin: string; count: number }[]
}
