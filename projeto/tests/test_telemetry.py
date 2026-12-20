"""
Testes da Etapa 6 — telemetria de custo e tempo (módulo).
"""

from __future__ import annotations

from focused_crawler.telemetry import TelemetryCollector, LLMCall, estimate_cost


def test_estimate_cost_gemini_positivo():
    c = estimate_cost("gemini", "models/gemini-2.5-flash", 1000, 500)
    assert c is not None and c > 0


def test_estimate_cost_flash_lite_mais_barato_que_flash():
    lite = estimate_cost("gemini", "models/gemini-2.5-flash-lite", 10000, 2000)
    flash = estimate_cost("gemini", "models/gemini-2.5-flash", 10000, 2000)
    assert 0 < lite < flash        # flash-lite deve custar menos que flash


def test_estimate_cost_deepseek_chat():
    c = estimate_cost("deepseek_api", "deepseek-chat", 10000, 500)
    assert c is not None and c > 0


def test_estimate_cost_ollama_zero():
    assert estimate_cost("ollama", "gemma2:2b", 100, 50) == 0.0


def test_estimate_cost_sem_tokens_none():
    assert estimate_cost("gemini", "x", None, None) is None


def test_estimate_cost_provider_desconhecido_none():
    assert estimate_cost("outra_coisa", "x", 100, 100) is None


def test_collector_snapshot_e_summary():
    col = TelemetryCollector()
    col.record(LLMCall("pre", "gemini", "m", 120, 1000, 200, 0,
                       estimate_cost("gemini", "m", 1000, 200), "COMPLETED"))
    col.record(LLMCall("post", "gemini", "m", 80, 500, 100, 0,
                       estimate_cost("gemini", "m", 500, 100), "FAILED"))

    snap = col.snapshot()
    assert snap["n_calls"] == 2
    assert snap["input_tokens"] == 1500

    s = col.summary()
    assert s["n_calls"] == 2
    assert s["failures"] == 1
    assert s["tokens_reliable"] is True
    assert s["by_stage"]["pre"]["n"] == 1
    assert s["total_estimated_cost"] >= 0


def test_collector_tokens_none_documenta_limitacao():
    col = TelemetryCollector()
    col.record(LLMCall("pre", "ollama", "gemma2:2b", 50, None, None, 0, 0.0, "COMPLETED"))
    s = col.summary()
    assert s["tokens_reliable"] is False
    assert s["total_input_tokens"] is None      # não inventa tokens
    assert s["local_mean_inference_ms"] == 50
