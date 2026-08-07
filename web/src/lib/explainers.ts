/** Plain-language explainers for UI metrics and panels. */

export type Explainer = {
  title: string
  what: string
  how: string
  note?: string
}

export const EXPLAINERS: Record<string, Explainer> = {
  library: {
    title: 'Library',
    what: 'Every book the pipeline finished analyzing, shown as a browsable collection.',
    how: 'Each card pulls title, author, length, and cluster membership from the run’s saved metadata and corpus comparison stage.',
    note: 'Duplicate editions of the same title can be hidden so the shelf stays readable.',
  },
  clusters: {
    title: 'Clusters',
    what: 'Groups of books that look alike on the measured features — not “genres,” and not quality grades.',
    how: 'Books are clustered from their stylistic fingerprints and related similarity scores so nearby books share measurement patterns.',
  },
  similarity: {
    title: 'Similarity heatmap',
    what: 'A grid showing how much each book resembles every other book on one chosen axis.',
    how: 'We pick an axis (semantic, stylistic, emotional arc, pacing, lexical, topic, or composite), score every pair, and color the cell from low (dark) to high (amber).',
    note: '“Composite” averages the available axes. Always read the axis name — resemblance on pacing is not the same as resemblance on topics.',
  },
  similarity_composite: {
    title: 'Composite resemblance',
    what: 'An average likeness score across the similarity channels we have for both books.',
    how: 'Available axis scores are combined into one number so you can scan the corpus quickly, then drill into a single axis for detail.',
  },
  similarity_semantic: {
    title: 'Semantic resemblance',
    what: 'How similar the overall meaning/content embeddings of two books are.',
    how: 'Each book gets an embedding vector from its text; we compare those vectors with cosine similarity.',
  },
  similarity_stylistic: {
    title: 'Stylistic resemblance',
    what: 'How similar two books are in writing mechanics — sentence shape, dialogue share, punctuation, and related fingerprint dims.',
    how: 'Distances are computed on the documented fingerprint vector, not on plot summary.',
  },
  similarity_emotional_arc: {
    title: 'Emotional-arc resemblance',
    what: 'Whether two books rise and fall in affect in a similar shape across the story.',
    how: 'Sentiment/emotion trajectories are resampled onto a shared 0→1 timeline, then compared as curves.',
  },
  similarity_pacing: {
    title: 'Pacing resemblance',
    what: 'Whether the books speed up and slow down in similar places along the timeline.',
    how: 'Pacing trajectories are aligned on normalized position and compared as curves.',
  },
  similarity_lexical: {
    title: 'Lexical resemblance',
    what: 'Overlap in vocabulary / lexical fingerprint patterns.',
    how: 'Lexical features (diversity, function words, related signals) are compared across books.',
  },
  similarity_topic: {
    title: 'Topic resemblance',
    what: 'How much the discovered topic mixtures overlap between two books.',
    how: 'Topic models produce per-book topic weights; we score overlap between those mixtures.',
  },
  narrative_arcs: {
    title: 'Narrative arcs',
    what: 'Three measured signals drawn from start to end of the book: sentiment, emotion intensity, and pacing.',
    how: 'Sentences are scored, then binned along a normalized position from 0 (beginning) to 1 (end) so long and short books share the same x-axis.',
    note: 'These are measurement curves, not a plot summary or a claim about author intent.',
  },
  sentiment: {
    title: 'Sentiment',
    what: 'How positive or negative the language reads at each stretch of the book.',
    how: 'Each sentence gets a VADER-style compound score; we smooth and bin those scores along the book.',
  },
  emotion_intensity: {
    title: 'Emotion intensity',
    what: 'How strong the detected emotions are, regardless of which emotion dominates.',
    how: 'A classifier scores emotions per sentence; intensity is aggregated and tracked across the timeline.',
  },
  pacing: {
    title: 'Pacing',
    what: 'A transparent “how busy does this stretch feel” score built from measurable pieces — length, dialogue, punctuation, and related signals.',
    how: 'Components are computed per sentence/window, standardized inside the book, then averaged with documented weights. Higher usually means denser or more rapidly changing text.',
    note: 'It is not a drama rating and does not claim the author “sped up on purpose.”',
  },
  change_points: {
    title: 'Change points',
    what: 'Places where several measurement channels jump at once — candidate narrative shifts.',
    how: 'We watch multiple standardized signals and keep locations where several agree. Importance rises when more signals move together.',
    note: 'A single noisy metric alone is not enough to call something important.',
  },
  fingerprint: {
    title: 'Stylistic fingerprint',
    what: 'A fixed checklist of writing-behavior measurements for the whole book — a profile, not a grade.',
    how: 'About two dozen documented features (sentence length, dialogue share, lexical diversity, emotion range, and more) are computed once per book and drawn on the radar.',
    note: 'Radar axes are scaled relative to this corpus so shapes are comparable across titles.',
  },
  cognitive_texture: {
    title: 'Cognitive texture',
    what: 'A descriptive mix of proxies for density, variety, nesting, and affective variability in the prose.',
    how: 'Available components (syntax depth, lexical diversity, emotional entropy, and related measures) are normalized and combined with published weights.',
    note: 'This is not a measure of intelligence, difficulty-as-worth, or author cognition.',
  },
  nearest_neighbors: {
    title: 'Nearest neighbors',
    what: 'The books that most resemble this one on the composite similarity score.',
    how: 'We rank other titles by composite resemblance and keep the top few with their scores.',
  },
  written_report: {
    title: 'Written report',
    what: 'A deterministic walkthrough of what the measurements show, written in plain language.',
    how: 'A report builder reads the saved tables and findings and fills fixed section templates — it does not invent plot or author intent.',
  },
  emotions_chapter: {
    title: 'Emotions by chapter',
    what: 'Which emotion labels dominate each chapter, and how intense they are.',
    how: 'Sentence-level emotion scores are averaged inside each chapter for anger, fear, joy, sadness, and related labels.',
  },
  pacing_chapter: {
    title: 'Pacing by chapter',
    what: 'Average pacing (and dialogue density) for each chapter.',
    how: 'Sentence pacing scores are summarized per chapter so you can spot quieter vs denser sections.',
  },
  outliers: {
    title: 'Outliers',
    what: 'Books whose fingerprint sits unusually far from the rest of the collection.',
    how: 'Distance from the corpus center (or cluster) flags titles that are measurement-unusual, not “bad.”',
  },
  compare: {
    title: 'Compare',
    what: 'Side-by-side fingerprints and sentiment arcs for up to three books.',
    how: 'Selected books share the same normalized radar axes and the same 0→1 timeline so differences are visual, not buried in tables.',
  },
  metrics_gallery: {
    title: 'Full metrics',
    what: 'The rest of the pipeline measurements for this book — sentiment, emotions, pacing, dialogue, syntax, readability, lexical stats, entities, topics, and more.',
    how: 'Each tab reads a curated slice of the saved analysis tables (Parquet/JSON) and draws it with React charts.',
  },
  metric_sentiment: {
    title: 'Sentiment',
    what: 'How positive/negative the language reads along the book and per chapter.',
    how: 'Sentence sentiment scores are smoothed into a trajectory and also averaged by chapter into positive / neutral / negative shares.',
  },
  metric_emotions: {
    title: 'Emotions',
    what: 'Emotion intensity, entropy (mix), and per-label shares across chapters.',
    how: 'A classifier scores each sentence; we average labels by chapter and summarize intensity/volatility for the whole book.',
  },
  metric_pacing: {
    title: 'Pacing trajectory',
    what: 'How “busy” the prose feels from start to end, plus acceleration.',
    how: 'Composite pacing components are scored per sentence, smoothed, and plotted on a 0→1 timeline.',
  },
  metric_dialogue: {
    title: 'Dialogue',
    what: 'How much of each chapter is spoken dialogue vs narration.',
    how: 'Dialogue spans are detected, then we compute word and sentence ratios (and quotation density) per chapter.',
  },
  metric_chapter_lengths: {
    title: 'Chapter lengths',
    what: 'How long each chapter is, and average sentence length inside it.',
    how: 'Word and sentence counts come from the reconstructed chapter text.',
  },
  metric_syntax: {
    title: 'Syntax complexity',
    what: 'Nesting depth, clause density, and related grammar proxies over the book.',
    how: 'Sentences are parsed; we track dependency-tree depth and clause stats by chapter and along the timeline.',
  },
  metric_readability: {
    title: 'Readability',
    what: 'Classic readability formulas estimated per chapter (ease, grade level, fog).',
    how: 'Formulas like Flesch and Gunning Fog are computed from sentence/word/syllable proxies in each chapter.',
    note: 'These are formula outputs, not judgments of literary quality.',
  },
  metric_lexical: {
    title: 'Lexical diversity',
    what: 'Vocabulary size and diversity measures for the whole book, plus standout keywords.',
    how: 'We count types/tokens (TTR, MATTR, MTLD, hapax) and rank prominent keywords inside the book.',
  },
  metric_entities: {
    title: 'Entities',
    what: 'Who/what shows up most, when they appear, and which names co-occur.',
    how: 'Named-entity recognition produces mentions; we rank by frequency, chart mentions by chapter, and list top co-occurring pairs.',
  },
  metric_topics: {
    title: 'Topics',
    what: 'Themes the topic model found, and how their share shifts by chapter.',
    how: 'BERTopic-style modeling assigns topics to sentences; we aggregate counts/shares by chapter and for the whole book.',
  },
  metric_sentence_lengths: {
    title: 'Sentence length distribution',
    what: 'How short vs long sentences are spread across the book.',
    how: 'We histogram sentence word counts (clipped at high outliers so the chart stays readable).',
  },
}

export const FINGERPRINT_EXPLAINERS: Record<string, Explainer> = {
  mean_sentence_length: {
    title: 'Mean sentence length',
    what: 'Average number of words per sentence.',
    how: 'Count words in each sentence, then average across the book.',
  },
  sentence_length_cv: {
    title: 'Sentence length variation',
    what: 'How much sentence length wobbles around the average.',
    how: 'Divide the standard deviation of sentence length by the mean (coefficient of variation).',
  },
  mean_paragraph_length: {
    title: 'Mean paragraph length',
    what: 'Average words per paragraph.',
    how: 'Aggregate sentence words into paragraphs, then average.',
  },
  lexical_ttr: {
    title: 'Type–token ratio',
    what: 'Share of unique words among all words — a rough diversity signal.',
    how: 'Unique word types ÷ total tokens. Longer books tend to score lower, so we also keep MATTR.',
  },
  lexical_mattr: {
    title: 'Moving-average TTR (MATTR)',
    what: 'A length-friendlier lexical diversity score.',
    how: 'Compute type–token ratio inside sliding windows and average those windows.',
  },
  function_word_rate: {
    title: 'Function-word rate',
    what: 'How often small grammar words (the, of, and, …) appear.',
    how: 'Count function-word tokens and divide by total tokens.',
  },
  punctuation_rate: {
    title: 'Punctuation rate',
    what: 'How densely punctuation marks show up in the text.',
    how: 'Punctuation marks ÷ tokens.',
  },
  dialogue_proportion: {
    title: 'Dialogue proportion',
    what: 'Share of the book that looks like spoken dialogue.',
    how: 'Detect dialogue spans, then divide dialogue words by total words.',
  },
  syntax_depth_mean: {
    title: 'Mean syntax depth',
    what: 'How deeply sentences nest grammatically, on average.',
    how: 'Parse sentences and average dependency-tree depth.',
  },
  clause_density_mean: {
    title: 'Clause density',
    what: 'How many clauses tend to pack into a sentence.',
    how: 'Estimate clauses per sentence from the parse and average.',
  },
  pronoun_rate: {
    title: 'Pronoun rate',
    what: 'How often pronouns appear.',
    how: 'Pronoun tokens ÷ total tokens.',
  },
  pos_noun_prop: {
    title: 'Noun proportion',
    what: 'Share of words tagged as nouns.',
    how: 'POS-tag the text and divide noun tags by tokens.',
  },
  pos_verb_prop: {
    title: 'Verb proportion',
    what: 'Share of words tagged as verbs.',
    how: 'POS-tag the text and divide verb tags by tokens.',
  },
  pos_adj_prop: {
    title: 'Adjective proportion',
    what: 'Share of words tagged as adjectives.',
    how: 'POS-tag the text and divide adjective tags by tokens.',
  },
  emotion_range: {
    title: 'Emotion range',
    what: 'How much emotion intensity swings across the book.',
    how: 'Take the standard deviation of sentence emotion intensity.',
  },
  emotion_entropy_mean: {
    title: 'Emotion entropy',
    what: 'Whether emotions are mixed/uncertain vs peaked on one label.',
    how: 'Turn emotion scores into a probability distribution and compute Shannon entropy; average over units.',
  },
  sentiment_volatility: {
    title: 'Sentiment volatility',
    what: 'How jumpy positive/negative sentiment is over time.',
    how: 'Rolling standard deviation of sentiment compound scores.',
  },
  pacing_mean: {
    title: 'Mean pacing',
    what: 'Average pacing score for the whole book.',
    how: 'Average the composite pacing trajectory.',
  },
  pacing_volatility: {
    title: 'Pacing volatility',
    what: 'How much pacing fluctuates.',
    how: 'Variation (e.g. std) of the pacing trajectory.',
  },
  scene_break_rate: {
    title: 'Scene-break rate',
    what: 'How often scene/section breaks appear relative to length.',
    how: 'Count detected breaks and normalize by book length/windows.',
  },
  fragment_rate: {
    title: 'Fragment rate',
    what: 'Share of sentences that look like fragments rather than full clauses.',
    how: 'Flag fragment-like sentences and divide by sentence count.',
  },
  passive_rate: {
    title: 'Passive rate',
    what: 'How often passive constructions appear.',
    how: 'Detect passive voice from the parse and divide by sentences/clauses.',
  },
  negation_rate: {
    title: 'Negation rate',
    what: 'How often negation shows up in the text.',
    how: 'Count negation cues and normalize by tokens or sentences.',
  },
  modal_rate: {
    title: 'Modal rate',
    what: 'How often modal verbs (could, might, must, …) appear.',
    how: 'Count modal verbs and normalize by tokens.',
  },
}

export function explainerForFingerprint(dim: string, fallbackDoc?: string): Explainer {
  if (FINGERPRINT_EXPLAINERS[dim]) return FINGERPRINT_EXPLAINERS[dim]
  const title = dim.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
  return {
    title,
    what: fallbackDoc || 'A documented stylistic measurement for this book.',
    how: 'Computed by the analysis pipeline and stored in the book fingerprint vector.',
  }
}
