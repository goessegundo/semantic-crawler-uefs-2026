"""
E2E-6 — testes da tarifa oficial DeepSeek (cache-aware) em
focused_crawler/telemetry.py: estimate_cost_actual (relatório, off-peak,
cache real) e estimate_cost_budget (orçamento, peak, cache real com
fallback 100% cache-miss). Não realiza rede.
"""

from __future__ import annotations

from focused_crawler.telemetry import (
    DEEPSEEK_OFFICIAL_RATES,
    estimate_cost_actual,
    estimate_cost_budget,
)


def test_estimate_cost_actual_usa_off_peak_e_cache_real():
    # 1000 cache_hit + 1000 cache_miss + 10 output, off-peak.
    c = estimate_cost_actual("deepseek_api", "deepseek-v4-flash", 1000, 1000, 10)
    off = DEEPSEEK_OFFICIAL_RATES["off_peak"]
    expected = round(1000/1e6*off["cache_hit"] + 1000/1e6*off["cache_miss"] + 10/1e6*off["output"], 8)
    assert c == expected


def test_estimate_cost_actual_none_sem_provedor_deepseek():
    assert estimate_cost_actual("gemini", "models/gemini-2.5-flash", 100, 100, 10) is None


def test_estimate_cost_actual_none_sem_split_de_cache():
    assert estimate_cost_actual("deepseek_api", "deepseek-v4-flash", None, None, 10) is None


def test_estimate_cost_budget_usa_peak_e_cache_real():
    c = estimate_cost_budget("deepseek_api", "deepseek-v4-flash",
                              input_tokens=2000, cache_hit_tokens=1000,
                              cache_miss_tokens=1000, output_tokens=10)
    peak = DEEPSEEK_OFFICIAL_RATES["peak"]
    expected = round(1000/1e6*peak["cache_hit"] + 1000/1e6*peak["cache_miss"] + 10/1e6*peak["output"], 8)
    assert c == expected


def test_estimate_cost_budget_peak_e_2x_off_peak():
    args_hit_miss = dict(cache_hit_tokens=1000, cache_miss_tokens=1000, output_tokens=10)
    budget = estimate_cost_budget("deepseek_api", "deepseek-v4-flash", input_tokens=2000, **args_hit_miss)
    actual = estimate_cost_actual("deepseek_api", "deepseek-v4-flash",
                                   args_hit_miss["cache_hit_tokens"],
                                   args_hit_miss["cache_miss_tokens"],
                                   args_hit_miss["output_tokens"])
    assert budget == round(actual * 2, 8)   # peak == 2x off-peak, mesmos tokens/cache split


def test_estimate_cost_budget_fallback_100_cache_miss_sem_split():
    # Sem cache_hit/cache_miss reportados -> assume 100% cache-miss sobre input_tokens.
    c = estimate_cost_budget("deepseek_api", "deepseek-v4-flash",
                              input_tokens=1000, cache_hit_tokens=None,
                              cache_miss_tokens=None, output_tokens=10)
    peak = DEEPSEEK_OFFICIAL_RATES["peak"]
    expected = round(1000/1e6*peak["cache_miss"] + 10/1e6*peak["output"], 8)
    assert c == expected


def test_estimate_cost_budget_none_sem_provedor_deepseek():
    assert estimate_cost_budget("gemini", "models/gemini-2.5-flash",
                                 input_tokens=100, cache_hit_tokens=None,
                                 cache_miss_tokens=None, output_tokens=10) is None


def test_estimate_cost_budget_100_cache_miss_maior_que_cache_real():
    # Fallback (sem cache) é sempre >= usar o split real, pois cache_hit é mais barato.
    real = estimate_cost_budget("deepseek_api", "deepseek-v4-flash", input_tokens=1000,
                                 cache_hit_tokens=1000, cache_miss_tokens=0, output_tokens=0)
    fallback = estimate_cost_budget("deepseek_api", "deepseek-v4-flash", input_tokens=1000,
                                     cache_hit_tokens=None, cache_miss_tokens=None, output_tokens=0)
    assert fallback > real
