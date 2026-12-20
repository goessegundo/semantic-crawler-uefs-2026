from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Stopwords PT + EN básicas para não poluir o índice
_STOPWORDS = {
    "de", "da", "do", "das", "dos", "e", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "a", "o", "as", "os", "para", "por",
    "com", "sem", "sobre", "entre", "que", "se", "não", "mais", "como",
    "mas", "ou", "por", "até", "após", "seu", "sua", "seus", "suas",
    "the", "of", "and", "in", "to", "a", "is", "for", "on", "with",
    "are", "at", "by", "an", "be", "this", "that", "it", "was", "as",
}


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^\w\sáéíóúâêîôûãõçÁÉÍÓÚÂÊÎÔÛÃÕÇ]", " ", text)
    tokens = [t for t in text.split() if len(t) >= 2 and t not in _STOPWORDS]
    return tokens


class InvertedIndex:
    """
    Índice invertido com ponderação TF-IDF para recuperação de informação.

    Estrutura interna:
      postings: {termo → {doc_id → tf_normalizado}}
      docs:     {doc_id → {"url", "title", "excerpt"}}
      idf:      {termo → idf} — calculado sob demanda após indexação

    Persistência via JSON (save/load).
    """

    def __init__(self) -> None:
        # postings[termo][doc_id] = tf normalizado
        self.postings: Dict[str, Dict[str, float]] = defaultdict(dict)
        # metadados dos documentos
        self.docs: Dict[str, Dict[str, str]] = {}
        # IDF por termo (calculado após indexação)
        self.idf: Dict[str, float] = {}
        self._idf_dirty: bool = True

    # --------------------------------------------------
    # Indexação
    # --------------------------------------------------

    def add_document(
        self,
        doc_id: str,
        text: str,
        url: str = "",
        title: str = "",
    ) -> None:
        """
        Adiciona um documento ao índice.

        doc_id   — identificador único (ex.: URL canônica)
        text     — texto extraído da página
        url      — URL original
        title    — título da página
        """
        tokens = _tokenize(text)
        if not tokens:
            return

        # TF bruto
        tf_raw: Dict[str, int] = defaultdict(int)
        for t in tokens:
            tf_raw[t] += 1

        # TF normalizado (por comprimento do documento)
        n = len(tokens)
        for term, count in tf_raw.items():
            self.postings[term][doc_id] = count / n

        # Metadados: título + excerto de 300 chars
        excerpt = text[:300].replace("\n", " ").strip()
        self.docs[doc_id] = {
            "url": url or doc_id,
            "title": title or url or doc_id,
            "excerpt": excerpt,
        }

        self._idf_dirty = True

    def _compute_idf(self) -> None:
        """Recalcula IDF para todos os termos do índice."""
        N = len(self.docs)
        if N == 0:
            return
        self.idf = {}
        for term, posting in self.postings.items():
            df = len(posting)
            self.idf[term] = math.log((N + 1) / (df + 1)) + 1.0
        self._idf_dirty = False

    # --------------------------------------------------
    # Busca
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 10,
        require_all: bool = False,
    ) -> List[Tuple[str, float, Dict[str, str]]]:
        """
        Busca por relevância TF-IDF.

        query       — texto livre da consulta
        top_k       — número de resultados a retornar
        require_all — se True, exige que todos os termos da query
                      apareçam no documento (AND); padrão: OR

        Retorna lista de (doc_id, score, metadados) ordenada por score.
        """
        if self._idf_dirty:
            self._compute_idf()

        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scores: Dict[str, float] = defaultdict(float)
        term_hits: Dict[str, int] = defaultdict(int)

        for term in query_terms:
            if term not in self.postings:
                continue
            idf = self.idf.get(term, 1.0)
            for doc_id, tf in self.postings[term].items():
                scores[doc_id] += tf * idf
                term_hits[doc_id] += 1

        if require_all:
            n_terms = len(set(query_terms))
            scores = {
                d: s for d, s in scores.items()
                if term_hits[d] >= n_terms
            }

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(doc_id, score, self.docs[doc_id]) for doc_id, score in ranked]

    # --------------------------------------------------
    # Estatísticas
    # --------------------------------------------------

    def stats(self) -> Dict[str, int]:
        return {
            "n_docs": len(self.docs),
            "n_terms": len(self.postings),
        }

    # --------------------------------------------------
    # Persistência
    # --------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Salva o índice em JSON."""
        if self._idf_dirty:
            self._compute_idf()
        data = {
            "docs": self.docs,
            "postings": {t: dict(p) for t, p in self.postings.items()},
            "idf": self.idf,
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=None),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Carrega índice salvo em JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = cls()
        idx.docs = data["docs"]
        idx.postings = defaultdict(dict, {t: p for t, p in data["postings"].items()})
        idx.idf = data["idf"]
        idx._idf_dirty = False
        return idx
