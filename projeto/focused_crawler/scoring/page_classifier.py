from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from ..textproc import (
    extract_clean_text, extract_pdf_text, assess_content, detect_language,
)


class PageClassifier:
    """
    Segundo nível de classificação do focused crawler (pós-download).

    Avalia o CONTEÚDO da página baixada para decidir se ela deve ser retida no
    repositório. Usa o extrator textual ÚNICO (focused_crawler.textproc) e
    envia ao scorer UMA representação textual única da página — sem
    segmentação em blocos, sem múltiplas chamadas por página (decisão da
    orientação de 2026-07-10; ver NOTA_METODOLOGICA.md).

    Suporta HTML (extract_clean_text) e, quando explicitamente habilitado
    (enable_pdf_text=True), PDF textual (extract_pdf_text) pela mesma rota de
    classificação — o scorer recebe a mesma representação textual única
    independentemente da origem. PDF sem camada de texto (ex.: escaneado, sem
    OCR) ou ilegível cai em PENDENTE (reason="pdf_no_extractable_text" /
    "pdf_extraction_failed"), nunca REJECT.

    Por padrão (enable_pdf_text=False — orientação de 2026-07-11), PDF fica
    FORA DO ESCOPO processável: is_pdf=True vira PENDENTE
    (reason="pdf_disabled") sem sequer chamar extract_pdf_text ou o scorer.
    Motivo: a especialista pode não perceber que uma URL abriu PDF ao anotar,
    e PDFs longos aumentam o risco de timeout nos modelos locais — o controle
    de escopo precisa ser feito pelo pipeline, não pela anotação manual. A
    extração de PDF textual continua disponível para uso exploratório via
    enable_pdf_text=True (ver --enable-pdf-text em run_experiments.py /
    classify_pool_content.py).

    Antes de qualquer classificação, o texto passa por um filtro de
    suficiência COMUM a todas as abordagens (textproc.assess_content):
    conteúdo vazio, insuficiente ou bloqueado (CAPTCHA/login/paywall) NUNCA
    vira REJECT — fica como (None, {"status": "FAILED", "reason": ...}),
    isto é, PENDENTE/falha técnica, excluído das métricas temáticas.

    Uso:
        classifier = PageClassifier(scorer=emb_scorer, threshold=0.35)
        decision, details = classifier.classify(html, url)
        # PDF (requer enable_pdf_text=True na construção):
        # classifier.classify("", url, is_pdf=True, raw_bytes=b"...")
        # details inclui: status, score, reason (se FAILED), clean_text_chars,
        #                 sent_text_chars, language
    """

    def __init__(
        self,
        scorer: Any,
        threshold: float = 0.30,
        enable_pdf_text: bool = False,
    ) -> None:
        self.scorer = scorer
        self.threshold = threshold
        self.enable_pdf_text = enable_pdf_text

    # --------------------------------------------------
    # Classificação
    # --------------------------------------------------

    def classify(
        self,
        html: str,
        url: str = "",
        *,
        is_pdf: bool = False,
        raw_bytes: Optional[bytes] = None,
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        if is_pdf and not self.enable_pdf_text:
            return None, {
                "status": "FAILED",
                "reason": "pdf_disabled",
                "url": url,
                "clean_text_chars": 0,
                "sent_text_chars": 0,
                "language": "",
            }

        if is_pdf:
            clean, pdf_error = extract_pdf_text(raw_bytes or b"")
            if pdf_error:
                return None, {
                    "status": "FAILED",
                    "reason": pdf_error,
                    "url": url,
                    "clean_text_chars": clean.clean_chars,
                    "sent_text_chars": 0,
                    "language": "",
                }
        else:
            clean = extract_clean_text(html)

        processable, reason = assess_content(clean.text)
        if not processable:
            # PDF lido com sucesso mas sem texto extraível (ex.: escaneado) —
            # motivo específico para auditoria, mesmo critério de suficiência
            # (assess_content) usado por HTML.
            if is_pdf and reason == "empty_text":
                reason = "pdf_no_extractable_text"
            return None, {
                "status": "FAILED",
                "reason": reason,
                "url": url,
                "clean_text_chars": clean.clean_chars,
                "sent_text_chars": 0,
                "language": detect_language(clean.text) if clean.text else "",
            }

        text = clean.text
        decision, score, status, scorer_reason = self._score_page(text, url)

        details: Dict[str, Any] = {
            "status": status,
            "decision": decision,
            "score": score,
            "threshold": self.threshold,
            "clean_text_chars": clean.clean_chars,
            "sent_text_chars": len(text) if status == "COMPLETED" else 0,
            "language": detect_language(clean.text),
            "_source": "page_content",
        }
        if status == "FAILED":
            details["reason"] = scorer_reason or "scorer_failed"
        return decision, details

    # --------------------------------------------------
    # Classificação da página (uma única chamada ao scorer)
    # --------------------------------------------------

    def _score_page(
        self, text: str, url: str
    ) -> Tuple[Optional[str], float, str, Optional[str]]:
        """Retorna (decision, score, status, reason) para a página inteira."""
        scorer = self.scorer

        # Seam de testabilidade / futuro protocolo de scorer.
        if hasattr(scorer, "classify_page"):
            dec, score, status = scorer.classify_page(text, url)
            return dec, score, status, (None if status == "COMPLETED" else "scorer_failed")

        from .ontology_graph import GraphOntologyScorer
        from .llm import LLMScorer
        from .embedding import EmbeddingScorer

        try:
            if isinstance(scorer, GraphOntologyScorer):
                s = scorer.score_text(text)
                decision = "ACCEPT" if s >= self.threshold else "REJECT"
                return decision, float(s), "COMPLETED", None

            if isinstance(scorer, EmbeddingScorer):
                _dec, det = scorer.score_page(text)
                if det is None:
                    return None, 0.0, "FAILED", "scorer_failed"
                s = float(det.get("score_embedding", 0.0))
                decision = "ACCEPT" if s >= self.threshold else "REJECT"
                return decision, s, "COMPLETED", None

            if isinstance(scorer, LLMScorer):
                dec, meta = scorer.score_page(text, url)
                if dec not in ("ACCEPT", "REJECT"):
                    reason = (meta or {}).get("reason", "scorer_failed")
                    return None, 0.0, "FAILED", reason
                return dec, 0.0, "COMPLETED", None
        except Exception:
            return None, 0.0, "FAILED", "scorer_exception"

        return None, 0.0, "FAILED", "scorer_unrecognized"
