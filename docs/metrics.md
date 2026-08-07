# Composite metrics

This document describes how **pacing**, **cognitive texture**, and **stylistic fingerprints** are defined. Implementations must expose components, normalization, and weights — never a single opaque “quality” number.

## Notation

- Units may be sentence, paragraph, passage window, or chapter.
- Normalized book position \(p \in [0,1]\) maps a unit’s midpoint (or start) into fractional progress through the analysis-layer text.
- Raw trajectories are retained; smoothed series use a centered rolling mean with odd window \(w\) (default 11) and `min_periods=1`.

## Pacing

Pacing is a **transparent composite** of observable components, not a black-box drama score.

### Typical components \(c_i\)

| Component | Proxy |
|-----------|--------|
| Sentence length | tokens/words per sentence |
| Paragraph length | tokens/words per paragraph |
| Chapter length | words per chapter (broadcast to units) |
| Dialogue density | fraction of text in dialogue spans |
| Punctuation intensity | punctuation marks per token |
| Syntactic complexity | dependency depth / clause density |
| Scene-break frequency | breaks per window |
| Semantic change rate | cosine distance between successive embeddings |
| Entity introduction rate | new entities per window |
| Sentiment / emotion volatility | rolling std of affective scores |
| Action-verb density | optional, when POS tagging is reliable |

Each component is computed per unit, then **z-scored within the book** (or min–max normalized when variance is tiny):

\[
z_i = \frac{c_i - \mu_i}{\sigma_i + \varepsilon}
\]

### Composite score

Default equal-weight mean over available components (missing components dropped, never imputed with random values):

\[
\mathrm{pacing\_score} = \frac{1}{|A|} \sum_{i \in A} w_i \, z_i
\quad\text{with}\quad \sum_{i \in A} w_i = |A| \text{ when equal weights}
\]

Outputs must include:

- `pacing_score`
- each `*_component` (raw and/or z-scored)
- weights / formula metadata in `book_profile` or findings
- chapter summaries (mean/std of score)
- acceleration: first difference of smoothed pacing
- high/low regions: e.g. scores above 90th / below 10th percentile

**Interpretation language:** “measurements show local acceleration,” “consistent with denser dialogue,” — never “the author sped up on purpose.”

## Structural rhythm

Rhythm profiles track recurring co-changes among length, dialogue, punctuation, affect, syntax, topic, and semantic movement. Detectors may flag:

- cycles (autocorrelation peaks on smoothed signals)
- buildup–release (sustained rise then drop in pacing or intensity)
- dense/sparse alternation
- irregular sections (high residual vs local baseline)

Claims of intentional form require stronger evidence; prefer “the measured pattern is consistent with…”.

## Stylistic fingerprint

A fingerprint is a **fixed, documented vector of book-level features**, length-normalized where needed, comparable across titles.

### Example dimensions

- mean / std sentence length
- mean paragraph length
- lexical diversity (TTR on length-controlled samples, MTLD)
- function-word rates
- punctuation rates
- dialogue density
- mean syntactic complexity
- pronoun rates / POS distribution summaries
- emotional range (std / entropy of emotion vectors)
- topic-transition rate
- semantic recurrence (mean self-similarity at lag \(k\))
- mean pacing components
- structural regularity (e.g. CV of chapter lengths)

### Comparability

- Prefer features computed on stratified samples of equal token budget when comparing books of different lengths.
- Store raw feature values **and** corpus-relative z-scores separately.
- Similarity: cosine or Euclidean distance on the selected normalized subset; always label which subset (“stylistic cosine on 14 dims”).

Do **not** collapse the fingerprint into a single literary-quality grade.

## Cognitive-texture profile

A descriptive profile of measurable proxies for density, variety, repetition, directness, abstraction, nesting, and affective variability. It is **not** a measure of intelligence, difficulty-as-worth, or author cognition.

### Example dimensions

| Dimension | Proxy |
|-----------|--------|
| Syntactic depth | mean dependency tree depth |
| Lexical diversity | MTLD / TTR (length-controlled) |
| Semantic change rate | mean adjacent embedding distance |
| Abstraction vocabulary | lexicon hit rate (when available) |
| Entity density | entities per 100 tokens |
| Referential density | pronoun / NP ratios |
| Topic mixture | entropy of topic weights |
| Sentence variability | CV of sentence length |
| Emotional entropy | Shannon entropy of emotion distribution |
| Recurrence | motif / paraphrase rate |
| Clause density | clauses per sentence |

### Optional composite

If a single `cognitive_texture_score` is emitted:

1. List every component value
2. State normalization (within-book vs corpus)
3. State weights \(w_i\)
4. State formula (usually weighted mean of z-scores)
5. State limitations (model language, lexicon coverage, short-text bias)

Prefer presenting the **profile chart** alongside any composite.

## Emotional volatility & entropy

- **Volatility:** rolling standard deviation of sentiment compound or of a selected emotion intensity.
- **Entropy:** for a vector of non-negative emotion scores \(e_k\), form \(p_k = e_k / \sum_j e_j\), then \(H = -\sum_k p_k \log(p_k + \varepsilon)\).

Both are measurements of score dynamics, not claims about characters’ inner lives.

## Change points

Candidate boundaries where several standardized signals jump (Pelt/CUSUM/rolling z-threshold — implementation choice). A combined change point should require **multi-signal** agreement; single noisy metrics must not alone imply “importance.”

## Cross-book similarity

Separate channels:

- semantic (book embedding cosine)
- stylistic (fingerprint distance)
- topic overlap (Jaccard / Bhattacharyya)
- emotional-arc similarity (trajectory DTW / correlation on resampled grids)
- pacing similarity (same on pacing curves)

Resample trajectories onto a shared \(p \in [0,1]\) grid before comparing books of different lengths. Always name the channel when saying two books “resemble” each other.

## Reporting linkage

HTML and written reports read these fields by name (`pacing_score`, fingerprint `dimensions`, etc.). If a metric is unavailable, reporting marks the section/chart unavailable and explains why — it does not invent values.
