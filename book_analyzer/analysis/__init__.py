"""Analysis module exports.

Exports are registered lazily so optional heavy dependencies (embeddings, topics)
do not block importing lighter analyzers.
"""

from __future__ import annotations

import logging

__all__: list[str] = []

logger = logging.getLogger(__name__)


def _export(name: str, module: str, attr: str) -> None:
    try:
        mod = __import__(module, fromlist=[attr])
        globals()[name] = getattr(mod, attr)
        __all__.append(name)
    except Exception as exc:  # noqa: BLE001 — optional deps may be absent
        logger.debug("Skipping analysis export %s (%s.%s): %s", name, module, attr, exc)


_export("analyze_mechanical", "book_analyzer.analysis.mechanical", "analyze_mechanical")
_export("analyze_lexical", "book_analyzer.analysis.lexical", "analyze_lexical")
_export("analyze_pos_syntax", "book_analyzer.analysis.pos_syntax", "analyze_pos_syntax")
_export("analyze_readability", "book_analyzer.analysis.readability", "analyze_readability")
_export("analyze_sentiment", "book_analyzer.analysis.sentiment", "analyze_sentiment")
_export("analyze_emotion", "book_analyzer.analysis.emotion", "analyze_emotion")
_export("analyze_dialogue", "book_analyzer.analysis.dialogue", "analyze_dialogue")
_export("analyze_pacing", "book_analyzer.analysis.pacing", "analyze_pacing")
_export("analyze_rhythm", "book_analyzer.analysis.rhythm", "analyze_rhythm")
_export("analyze_change_points", "book_analyzer.analysis.change_points", "analyze_change_points")
_export("analyze_entities", "book_analyzer.analysis.entities", "analyze_entities")
_export("analyze_motifs", "book_analyzer.analysis.motifs", "analyze_motifs")
_export("analyze_fingerprint", "book_analyzer.analysis.fingerprint", "analyze_fingerprint")
_export("compute_cognitive_texture", "book_analyzer.analysis.cognitive", "compute_cognitive_texture")
_export("analyze_arcs", "book_analyzer.analysis.arcs", "analyze_arcs")
_export("EmbeddingEngine", "book_analyzer.analysis.embeddings", "EmbeddingEngine")
_export("TopicModeler", "book_analyzer.analysis.topics", "TopicModeler")
