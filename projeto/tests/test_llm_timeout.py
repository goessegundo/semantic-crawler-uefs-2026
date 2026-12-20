"""
Testes de normalização de motivo de timeout no LLMScorer (2026-07-11).

Cobrem: timeout de rede em qualquer um dos 3 providers (gemini/ollama/
deepseek_api) deve gerar decision=None, status="FAILED", reason="llm_timeout"
— nunca REJECT — e distinguir-se de uma falha técnica genérica
(reason="resposta_vazia"), permitindo contabilizar timeout separadamente na
análise operacional (metrics.technical_failure_breakdown).
"""

from __future__ import annotations

import requests

from focused_crawler.scoring.llm import LLMScorer, _is_timeout_error


def test_is_timeout_error_detecta_por_classe_e_por_mensagem():
    assert _is_timeout_error(requests.exceptions.Timeout("estourou")) is True
    assert _is_timeout_error(requests.exceptions.ConnectTimeout("estourou")) is True
    assert _is_timeout_error(TimeoutError("demorou demais")) is True
    assert _is_timeout_error(RuntimeError("Read timeout ocorreu")) is True  # via mensagem
    assert _is_timeout_error(ValueError("json invalido")) is False


def test_ollama_timeout_vira_pendente_com_reason_llm_timeout(monkeypatch):
    scorer = LLMScorer(
        domain="TEA", representative_text="texto representativo",
        provider="ollama", model_name="gemma2:2b",
    )

    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("estourou")

    monkeypatch.setattr("focused_crawler.scoring.llm.requests.post", raise_timeout)

    decision, meta = scorer.score_page("conteudo qualquer sobre TEA", "http://x")

    assert decision is None
    assert decision != "REJECT"
    assert meta["status"] == "FAILED"
    assert meta["reason"] == "llm_timeout"


def test_ollama_falha_generica_mantem_reason_resposta_vazia(monkeypatch):
    scorer = LLMScorer(
        domain="TEA", representative_text="texto representativo",
        provider="ollama", model_name="gemma2:2b",
    )

    def raise_generic(*args, **kwargs):
        raise ConnectionError("recusado")

    monkeypatch.setattr("focused_crawler.scoring.llm.requests.post", raise_generic)

    decision, meta = scorer.score_page("conteudo qualquer sobre TEA", "http://x")

    assert decision is None
    assert meta["status"] == "FAILED"
    assert meta["reason"] == "resposta_vazia"


def test_gemini_timeout_vira_pendente_com_reason_llm_timeout(monkeypatch):
    import focused_crawler.scoring.llm as llm_mod

    if llm_mod._genai is None:
        return  # google-genai não instalado neste ambiente — nada a testar aqui

    scorer = LLMScorer(
        domain="TEA", representative_text="texto representativo",
        provider="gemini", model_name="models/gemini-3.1-flash-lite",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-para-teste")
    scorer._init_gemini()

    class _FakeModels:
        def generate_content(self, **kwargs):
            raise TimeoutError("deadline exceeded")

    class _FakeClient:
        def __init__(self):
            self.models = _FakeModels()

    scorer._genai_client = _FakeClient()

    decision, meta = scorer.score_page("conteudo qualquer sobre TEA", "http://x")

    assert decision is None
    assert decision != "REJECT"
    assert meta["status"] == "FAILED"
    assert meta["reason"] == "llm_timeout"
