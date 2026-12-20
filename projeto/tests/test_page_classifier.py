"""
Testes do PageClassifier — classificação de conteúdo por representação ÚNICA
da página (sem segmentação em blocos; decisão da orientação de 2026-07-10).

Usa scorers falsos (duck-typed via classify_page), evitando dependências
pesadas (sentence-transformers / owlready2).
"""

from __future__ import annotations

from focused_crawler.scoring.page_classifier import PageClassifier


class _PageScorer:
    """Scorer duck-typed: classify_page(text, url) -> (decision, score, status).

    Registra quantas vezes foi chamado, para provar que a página inteira gera
    NO MÁXIMO uma chamada ao scorer (nunca uma por bloco).
    """
    def __init__(self, decision, score=0.0, status="COMPLETED"):
        self.decision = decision
        self.score = score
        self.status = status
        self.calls = 0

    def classify_page(self, text, url):
        self.calls += 1
        return self.decision, self.score, self.status


def test_classify_pagina_longa_uma_unica_chamada_ao_scorer():
    # Texto bem maior que os antigos limites de bloco (3000/6 blocos) — não
    # deve gerar mais de uma chamada ao scorer.
    html = "<html><body><p>" + ("conteudo sobre autismo e TEA " * 2000) + "</p></body></html>"
    scorer = _PageScorer("ACCEPT", score=0.75)
    pc = PageClassifier(scorer=scorer, threshold=0.30)

    decision, details = pc.classify(html, "http://x")

    assert scorer.calls == 1                 # uma avaliação por página, nunca por bloco
    assert decision == "ACCEPT"
    assert details["status"] == "COMPLETED"
    assert details["score"] == 0.75
    assert "chunk_count" not in details       # segmentação em blocos removida
    assert "chunks" not in details


def test_classify_texto_vazio_falha_nao_reject():
    pc = PageClassifier(scorer=_PageScorer("ACCEPT"), threshold=0.30)
    decision, details = pc.classify("<html><body></body></html>", "http://x")
    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "empty_text"


def test_classify_texto_insuficiente_e_pendente_nao_reject():
    html = "<html><body><p>oi</p></body></html>"  # abaixo de MIN_CONTENT_CHARS
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30)
    decision, details = pc.classify(html, "http://x")

    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "insufficient_content"
    assert scorer.calls == 0                 # nem chega a chamar o scorer


def test_classify_conteudo_bloqueado_e_pendente_nao_reject():
    texto = "Por favor, complete o CAPTCHA para continuar. " * 10
    html = f"<html><body><p>{texto}</p></body></html>"
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30)
    decision, details = pc.classify(html, "http://x")

    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "blocked_or_gated"
    assert scorer.calls == 0


def test_classify_falha_do_scorer_nao_vira_reject():
    scorer = _PageScorer(None, status="FAILED")
    pc = PageClassifier(scorer=scorer, threshold=0.30)
    html = "<html><body><p>" + ("conteudo sobre autismo " * 50) + "</p></body></html>"
    decision, details = pc.classify(html, "http://x")

    assert decision is None
    assert details["status"] == "FAILED"


def test_classify_detecta_idioma():
    html = ("<html><body><p>"
            + ("O autismo e o diagnóstico da criança e o tratamento. " * 20)
            + "</p></body></html>")
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30)
    decision, details = pc.classify(html, "http://x")
    assert details["language"] == "pt"


def test_classify_registra_tamanho_original_e_enviado():
    html = "<html><body><p>" + ("conteudo sobre autismo e TEA " * 20) + "</p></body></html>"
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30)
    decision, details = pc.classify(html, "http://x")

    assert details["clean_text_chars"] > 0
    assert details["sent_text_chars"] == details["clean_text_chars"]  # sem limite artificial
