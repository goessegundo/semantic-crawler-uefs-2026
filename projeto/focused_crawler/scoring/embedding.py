from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class EmbeddingScorer:
    """
    Classificador por similaridade de embeddings (Sentence-Transformers).

    Usa um modelo local multilíngue para computar a similaridade cosseno
    entre o texto representativo do domínio e a URL candidata.

    Interface pública:
      score(url, anchor_text) -> (decision, detalhes_dict)

    Decisões possíveis:
      - ACCEPT  (similaridade >= threshold)
      - REJECT  (similaridade < threshold)
    """

    domain: str
    representative_text: str
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    threshold: float = 0.30

    _model: Any = field(default=None, init=False, repr=False)
    _domain_embedding: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        print(f"[EMB] Carregando modelo {self.model_name} ...")
        self._model = SentenceTransformer(self.model_name)

        # Centróide formado por domain + representative_text, para simetria
        # real com LLM (prompt inclui DOMÍNIO DE INTERESSE + texto
        # representativo) e ontologia (domain_keywords alimenta os
        # domain_nodes do grafo). Antes só o representative_text era usado —
        # o campo domain ficava sem efeito no cálculo do score.
        domain_text = f"{self.domain.strip()}\n\n{self.representative_text.strip()}".strip()
        self._domain_embedding = self._model.encode([domain_text])[0]

        print(f"[EMB] Modelo carregado. threshold={self.threshold}")

    def score(
        self,
        url: str,
        anchor_text: Optional[str] = None,
        context_text: str = "",
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Retorna (decision, detalhes_dict).

        O texto candidato combina a URL com os sinais disponíveis antes do
        download: texto âncora e contexto agregado (títulos do link, texto ao
        redor e título da página de origem).
        """
        anchor = (anchor_text or "").strip()
        ctx = (context_text or "").strip()

        candidate_text = f"URL\n{url}\n\nTEXTO ÂNCORA\n{anchor}\n\nCONTEXTO\n{ctx}".strip()

        candidate_embedding = self._model.encode([candidate_text])[0]

        sim = float(
            cosine_similarity(
                [self._domain_embedding],
                [candidate_embedding],
            )[0][0]
        )

        decision = "ACCEPT" if sim >= self.threshold else "REJECT"

        details: Dict[str, Any] = {
            "decision": decision,
            "score_embedding": sim,
            "threshold": self.threshold,
            "model": self.model_name,
        }

        return decision, details

    def score_page(
        self,
        text: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Classifica o conteúdo de uma página baixada.

        Recebe a MESMA representação textual única enviada às demais
        abordagens (sem truncamento artificial aplicado aqui — decisão de
        2026-07-10, ver NOTA_METODOLOGICA.md). Atenção: o modelo
        sentence-transformers usado (paraphrase-multilingual-MiniLM-L12-v2)
        tem um teto RÍGIDO de max_seq_length=128 tokens (~500-700 caracteres
        em português) — texto além disso é truncado SILENCIOSAMENTE pelo
        tokenizer, independentemente do que este método recebe. Esse é um
        limite técnico intrínseco do modelo, não uma escolha do pipeline, e
        deve ser reportado como limitação de validade na dissertação.
        """
        excerpt = text.strip()
        candidate_embedding = self._model.encode([excerpt])[0]

        sim = float(
            cosine_similarity(
                [self._domain_embedding],
                [candidate_embedding],
            )[0][0]
        )

        decision = "ACCEPT" if sim >= self.threshold else "REJECT"

        details: Dict[str, Any] = {
            "decision": decision,
            "score_embedding": sim,
            "threshold": self.threshold,
            "model": self.model_name,
            "_source": "page_content",
        }

        return decision, details
