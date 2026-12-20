"""
Telemetria de custo e tempo das chamadas LLM — Etapa 6.

Registra, por chamada: etapa (pre/post/extract), provedor, modelo, latência,
tokens de entrada/saída, tentativas (retries), custo estimado e status.

Quando o provedor não reporta tokens de forma confiável, os campos ficam None
e a limitação é documentada (nada é inventado). Custo é uma ESTIMATIVA baseada
na tabela PRICING abaixo — confirme os preços vigentes antes de reportar valores
na dissertação.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Preços por 1 milhão de tokens (USD): (entrada, saída). ESTIMATIVAS —
# CONFIRMAR os valores vigentes (ai.google.dev/pricing e api-docs.deepseek.com).
# Chaveado por MODELO (o flash-lite é ~3x mais barato que o flash).
MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash":      (0.30, 2.50),
    "gemini-2.5-pro":        (1.25, 10.00),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash":      (0.10, 0.40),
    "deepseek-chat":         (0.27, 1.10),
    "deepseek-reasoner":     (0.55, 2.19),
}

# Fallback por provedor quando o modelo não casa com nenhum padrão acima.
PROVIDER_FALLBACK: Dict[str, Tuple[float, float]] = {
    "gemini":   (0.30, 2.50),
    "deepseek": (0.27, 1.10),
    "ollama":   (0.0, 0.0),   # modelo local — sem custo monetário de API
}


def _rates(provider: str, model: str) -> Optional[Tuple[float, float]]:
    """Resolve (entrada, saída) por modelo (mais específico primeiro) ou provedor."""
    norm = (model or "").split("/")[-1].lower()
    for key in sorted(MODEL_PRICING, key=len, reverse=True):
        if key in norm:
            return MODEL_PRICING[key]
    p = (provider or "").replace("_api", "").lower()
    if p.startswith("ollama"):
        return PROVIDER_FALLBACK["ollama"]
    return PROVIDER_FALLBACK.get(p)


def estimate_cost(
    provider: str, model: str,
    input_tokens: Optional[int], output_tokens: Optional[int],
) -> Optional[float]:
    """Custo estimado em USD. None quando provedor/modelo é desconhecido ou não há tokens."""
    rates = _rates(provider, model)
    if rates is None:
        return None
    if input_tokens is None and output_tokens is None:
        return None
    ci, co = rates
    return round((input_tokens or 0) / 1e6 * ci + (output_tokens or 0) / 1e6 * co, 8)


# ---------------------------------------------------------------------------
# Tarifa oficial DeepSeek (E2E-6 — orçamento financeiro da execução
# definitiva). MODEL_PRICING/PROVIDER_FALLBACK acima é uma estimativa GERAL
# (qualquer provedor, tabela interna antiga, sem distinção de cache) — usada
# por estimate_cost() para relatórios genéricos e mantida intacta por
# compatibilidade. As duas funções abaixo são específicas do deepseek-v4-flash
# e distinguem cache_hit/cache_miss/output, para os dois acumuladores da
# execução definitiva: custo estimado real (relatório) e custo de orçamento
# (decisão de parada max_api_cost_usd).
#
# Fonte: https://api-docs.deepseek.com/quick_start/pricing — consultada em
# 2026-08-24 (WebFetch + WebSearch, dois métodos independentes convergiram).
# USD por 1.000.000 de tokens. NÃO tratar como eterna — esta é a versão
# congelada usada nesta dissertação; reconfirmar antes de reusar em outro
# contexto/data.
DEEPSEEK_OFFICIAL_RATES_REF_DATE = "2026-08-24"
DEEPSEEK_OFFICIAL_RATES: Dict[str, Dict[str, float]] = {
    "off_peak": {"cache_hit": 0.007, "cache_miss": 0.22, "output": 0.66},
    "peak":     {"cache_hit": 0.014, "cache_miss": 0.44, "output": 1.32},
}
# Peak: 01:00-04:00 e 06:00-10:00 UTC, segunda a sexta; demais horários = off-peak.


def _is_deepseek(provider: str) -> bool:
    return "deepseek" in (provider or "").lower()


def estimate_cost_actual(
    provider: str, model: str,
    cache_hit_tokens: Optional[int], cache_miss_tokens: Optional[int],
    output_tokens: Optional[int],
) -> Optional[float]:
    """
    Custo estimado REAL desta chamada (para relatório, não para decisão de
    parada) — tarifa oficial OFF-PEAK do deepseek-v4-flash, usando o split de
    cache REAL reportado por esta chamada. None quando o provedor não é
    DeepSeek ou o split de cache não foi reportado (nada é inventado, mesma
    política de estimate_cost()/tokens_reliable).

    Off-peak é assumido como base de relatório porque não há detecção de
    horário de pico por chamada (sem timestamp UTC comparado à janela de
    peak neste caminho) — uma simplificação documentada. O acumulador de
    ORÇAMENTO (estimate_cost_budget) usa peak para compensar essa
    simplificação de forma conservadora, não este.
    """
    if not _is_deepseek(provider) or cache_hit_tokens is None or cache_miss_tokens is None:
        return None
    rates = DEEPSEEK_OFFICIAL_RATES["off_peak"]
    return round(
        (cache_hit_tokens or 0) / 1e6 * rates["cache_hit"]
        + (cache_miss_tokens or 0) / 1e6 * rates["cache_miss"]
        + (output_tokens or 0) / 1e6 * rates["output"],
        8,
    )


def estimate_cost_budget(
    provider: str, model: str,
    input_tokens: Optional[int],
    cache_hit_tokens: Optional[int], cache_miss_tokens: Optional[int],
    output_tokens: Optional[int],
) -> Optional[float]:
    """
    Custo de ORÇAMENTO desta chamada — usado para decidir a parada por
    max_api_cost_usd. Sempre tarifa oficial PEAK do deepseek-v4-flash (2x
    off-peak): um teto conservador independente do horário real de execução
    (peak-real domina off-peak-real em qualquer horário, então o orçamento
    nunca subestima o custo real em dólares, mesmo rodando inteiramente
    off-peak). Usa o split de cache REAL desta chamada quando disponível
    (mais fiel ao consumo observado — Alternativa 1, política recomendada);
    se não reportado, assume 100% cache-miss sobre input_tokens (mais
    conservador ainda, para provedores/casos sem telemetria de cache).

    None quando o provedor não é DeepSeek — não há política de orçamento
    formal definida para outros provedores nesta dissertação; o chamador
    deve usar estimate_cost() (estimativa geral) nesse caso.
    """
    if not _is_deepseek(provider):
        return None
    rates = DEEPSEEK_OFFICIAL_RATES["peak"]
    if cache_hit_tokens is not None and cache_miss_tokens is not None:
        input_cost = ((cache_hit_tokens or 0) * rates["cache_hit"]
                      + (cache_miss_tokens or 0) * rates["cache_miss"]) / 1e6
    else:
        input_cost = (input_tokens or 0) / 1e6 * rates["cache_miss"]
    return round(input_cost + (output_tokens or 0) / 1e6 * rates["output"], 8)


@dataclass
class LLMCall:
    stage: str                       # "pre" | "post" | "extract"
    provider: str
    model: str
    latency_ms: int
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    retries: int
    estimated_cost: Optional[float]
    status: str                      # "COMPLETED" | "FAILED"
    # Tokens de cache (E2E-1, item 9) — apenas DeepSeek reporta hoje
    # (usage.prompt_cache_hit_tokens / prompt_cache_miss_tokens). None quando
    # o provedor não reporta. Puramente aditivo: nenhum cálculo de custo ou
    # decisão depende destes campos.
    cache_hit_tokens: Optional[int] = None
    cache_miss_tokens: Optional[int] = None
    # E2E-1B, item 4: liga esta chamada LLM à URL avaliada, fechando a
    # junção com decisions_<rid>.csv/jsonl (campo "url") sem depender apenas
    # de ordem/timing entre arquivos. None quando o chamador não informa
    # (retrocompatível com qualquer código que ainda instancie LLMCall sem
    # este campo).
    url: Optional[str] = None
    # E2E-6 — orçamento financeiro da execução definitiva. Aditivos (None
    # quando não aplicável/calculável, mesma política de estimated_cost);
    # não afetam parsing/decisão/classificação. Ver estimate_cost_actual()/
    # estimate_cost_budget() acima para semântica exata de cada um.
    estimated_cost_actual: Optional[float] = None
    estimated_cost_budget: Optional[float] = None
    # E2E-6-hardening — ledger financeiro crash-safe. call_id identifica
    # unicamente esta chamada (gerado em record(), nunca reemitido); visit_id
    # correlaciona à visita (= url, já 1:1 por rid em todo o resto do
    # pipeline — decisions.jsonl/downloads.jsonl); ts é o timestamp de
    # gravação no ledger (não da chamada em si, que já está em latency_ms
    # relativo). Preenchidos automaticamente por TelemetryCollector.record()
    # quando ausentes.
    call_id: Optional[str] = None
    visit_id: Optional[str] = None
    ts: Optional[str] = None


class TelemetryCollector:
    """Acumula chamadas LLM e fornece snapshots (para atribuição por URL) e resumo."""

    def __init__(self) -> None:
        self.calls: List[LLMCall] = []
        self._ledger_f = None

    def open_ledger(self, path: str | Path) -> None:
        """
        Abre (sempre em modo APPEND, mesmo em execução nova — nunca trunca
        registro financeiro) o ledger append-only de chamadas LLM
        (E2E-6-hardening). A partir daqui, cada record() grava e fsync'a a
        chamada imediatamente — fonte de verdade financeira crash-safe.
        """
        self._ledger_f = Path(path).open("a", encoding="utf-8")

    def close_ledger(self) -> None:
        if self._ledger_f is not None:
            self._ledger_f.close()
            self._ledger_f = None

    def record(self, call: LLMCall) -> None:
        """
        Registra a chamada em memória (para snapshot()/summary()/deltas por
        URL) e, se o ledger estiver aberto, grava-a IMEDIATAMENTE em disco
        (append + flush + fsync) — E2E-6-hardening. Preenche call_id/
        visit_id/ts quando ausentes.

        Janela residual: entre o retorno da chamada de API (usage/custo já
        conhecidos, calculados em memória pelo chamador) e a conclusão desta
        gravação, não há nenhum I/O nem chamada de rede adicional — é uma
        única escrita síncrona de uma linha JSON. Um crash exatamente nessa
        janela estreita (ex.: kill -9/queda de energia entre write() e o
        retorno de fsync()) é o único cenário em que esta chamada específica
        poderia não ser persistida — mas, como o crawler é sequencial (uma
        chamada LLM por vez, nunca concorrente), o máximo de custo que pode
        escapar da persistência é o de EXATAMENTE 1 chamada (nunca uma
        visita inteira, nunca mais de uma chamada).
        """
        if not call.call_id:
            call.call_id = uuid.uuid4().hex
        if not call.visit_id and call.url:
            call.visit_id = call.url
        if not call.ts:
            call.ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.calls.append(call)
        if self._ledger_f is not None:
            self._ledger_f.write(json.dumps(asdict(call), ensure_ascii=False) + "\n")
            self._ledger_f.flush()
            try:
                os.fsync(self._ledger_f.fileno())
            except OSError:
                pass  # sistema de arquivos sem suporte a fsync (raro) — flush() já ocorreu

    def snapshot(self) -> Dict[str, float]:
        """Totais acumulados — o runner usa deltas para custo por URL."""
        return {
            "n_calls": len(self.calls),
            "input_tokens": sum(c.input_tokens or 0 for c in self.calls),
            "output_tokens": sum(c.output_tokens or 0 for c in self.calls),
            "cost": sum(c.estimated_cost or 0.0 for c in self.calls),
            # E2E-6: acumuladores dedicados (tarifa oficial DeepSeek,
            # cache-aware) — independentes de "cost" (legado, tabela
            # interna, sem cache), mantido intacto por compatibilidade.
            "cost_actual": sum(c.estimated_cost_actual or 0.0 for c in self.calls),
            "cost_budget": sum(c.estimated_cost_budget or 0.0 for c in self.calls),
        }

    def write_jsonl(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            for c in self.calls:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    def summary(self) -> Dict[str, Any]:
        n = len(self.calls)
        failures = sum(1 for c in self.calls if c.status == "FAILED")

        by_stage: Dict[str, Any] = {}
        for st in ("pre", "post", "extract"):
            lat = [c.latency_ms for c in self.calls if c.stage == st]
            by_stage[st] = {
                "n": len(lat),
                "total_ms": sum(lat),
                "mean_ms": round(sum(lat) / len(lat), 1) if lat else 0,
            }

        # tokens só são reportados se algum provedor os forneceu de forma confiável
        any_tokens = any(c.input_tokens is not None for c in self.calls)
        snap = self.snapshot()

        # Modelos locais (Ollama): latência média de inferência
        local_lat = [c.latency_ms for c in self.calls
                     if (c.provider or "").lower().startswith("ollama")]

        return {
            "n_calls": n,
            "failures": failures,
            "total_input_tokens": snap["input_tokens"] if any_tokens else None,
            "total_output_tokens": snap["output_tokens"] if any_tokens else None,
            "total_estimated_cost": round(snap["cost"], 6),
            "total_estimated_cost_actual": round(snap["cost_actual"], 6),
            "total_estimated_cost_budget": round(snap["cost_budget"], 6),
            "tokens_reliable": any_tokens,
            "by_stage": by_stage,
            "local_mean_inference_ms": (round(sum(local_lat) / len(local_lat), 1)
                                        if local_lat else None),
        }
