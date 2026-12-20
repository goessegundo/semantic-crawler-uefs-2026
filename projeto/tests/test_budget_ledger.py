"""
E2E-6-hardening — ledger financeiro append-only (llm_ledger_<rid>.jsonl)
como fonte de verdade para reconciliação de custo após crash/resume.
Cobre: persistência imediata por chamada (URL e Página), sobrevivência a
crash entre a chamada e a gravação da linha de decisions.jsonl, reconciliação
com checkpoint atrasado, e ausência de dupla contagem. Não realiza rede —
usa scorers de teste que chamam telemetry.record() diretamente, como
LLMScorer._record_call faria.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from focused_crawler.downloader import DownloadResult
from focused_crawler.telemetry import LLMCall, TelemetryCollector
import runner


class _URLScorer:
    def __init__(self, mapping, telemetry, custo_url):
        self.mapping = mapping
        self.telemetry = telemetry
        self.custo_url = custo_url

    def classify_url(self, url, ctx):
        v = self.mapping.get(url, (0.9, "ACCEPT", "COMPLETED", ""))
        self.telemetry.record(LLMCall(
            stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
            latency_ms=1, input_tokens=1000, output_tokens=6, retries=0,
            estimated_cost=0.0, status="COMPLETED",
            cache_hit_tokens=0, cache_miss_tokens=1000, url=url,
            estimated_cost_budget=self.custo_url, estimated_cost_actual=self.custo_url / 2,
        ))
        return v


class _PageClf:
    def __init__(self, mapping, telemetry, custo_page):
        self.mapping = mapping
        self.telemetry = telemetry
        self.custo_page = custo_page

    def classify(self, html, url, is_pdf=False, raw_bytes=None):
        self.telemetry.record(LLMCall(
            stage="post", provider="deepseek_api", model="deepseek-v4-flash",
            latency_ms=1, input_tokens=2000, output_tokens=6, retries=0,
            estimated_cost=0.0, status="COMPLETED",
            cache_hit_tokens=0, cache_miss_tokens=2000, url=url,
            estimated_cost_budget=self.custo_page, estimated_cost_actual=self.custo_page / 2,
        ))
        return self.mapping.get(url, (None, {"status": "FAILED"}))


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _ledger_lines(output_dir):
    paths = list(Path(output_dir).glob("llm_ledger_*.jsonl"))
    assert len(paths) == 1
    with paths[0].open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _fake_dl(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          content_type="text/html", html="<html></html>")


def test_persistencia_imediata_chamada_url(tmp_path, monkeypatch):
    """A chamada de URL é gravada no ledger antes mesmo do download/
    classificação de Página acontecerem — não espera a visita terminar."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = [("http://d/a", None)]
    # REJECT -> nenhuma chamada de Página; só a de URL deve aparecer.
    url_map = {"http://d/a": (0.1, "REJECT", "COMPLETED", "")}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.42),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        telemetry=telemetry,
    )
    pipe.run(seeds)
    lines = _ledger_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["stage"] == "pre"
    assert lines[0]["url"] == "http://d/a"
    assert lines[0]["estimated_cost_budget"] == 0.42
    assert lines[0]["call_id"]          # gerado automaticamente
    assert lines[0]["visit_id"] == "http://d/a"
    assert lines[0]["ts"]


def test_persistencia_imediata_chamada_pagina(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = [("http://d/a", None)]
    url_map = {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}
    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.1),
        page_classifier=_PageClf(page_map, telemetry, custo_page=0.55),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        telemetry=telemetry,
    )
    pipe.run(seeds)
    lines = _ledger_lines(tmp_path)
    assert len(lines) == 2
    stages = {l["stage"] for l in lines}
    assert stages == {"pre", "post"}
    post = next(l for l in lines if l["stage"] == "post")
    assert post["estimated_cost_budget"] == 0.55
    assert post["call_id"] != next(l for l in lines if l["stage"] == "pre")["call_id"]


def test_crash_apos_chamada_url_antes_de_decisions_jsonl_nao_perde_custo(tmp_path, monkeypatch):
    """Simula crash no DOWNLOAD (depois da classificação de URL, antes de
    decisions.jsonl ser gravado para essa URL). O ledger já tem a chamada
    de URL registrada — o custo não é perdido, mesmo sem linha em
    decisions.jsonl."""
    telemetry = TelemetryCollector()
    seeds = [("http://d/a", None)]
    url_map = {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}

    def crash_dl(url, timeout_s=10.0):
        raise RuntimeError("crash simulado no download")
    monkeypatch.setattr(runner.downloader, "download", crash_dl)

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.7),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
        telemetry=telemetry,
    )
    with pytest.raises(RuntimeError, match="crash simulado"):
        pipe.run(seeds)

    # decisions.jsonl não existe/está vazio para essa URL (visita nunca terminou).
    jsonl_paths = list(Path(tmp_path).glob("decisions_*.jsonl"))
    if jsonl_paths:
        content = jsonl_paths[0].read_text(encoding="utf-8").strip()
        assert content == ""

    # mas o ledger JÁ tem a chamada de URL, com o custo real.
    lines = _ledger_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["stage"] == "pre"
    assert lines[0]["estimated_cost_budget"] == 0.7


def test_crash_apos_chamada_pagina_antes_de_decisions_jsonl_nao_perde_custo(tmp_path, monkeypatch):
    """Simula crash DEPOIS da classificação de Página (custo já incorrido e
    já persistido no ledger) mas ANTES da linha da visita ser gravada em
    decisions.jsonl. _classify_page() tem seu próprio try/except (falha de
    classificador nunca derruba o crawler) — então o crash é forçado no
    passo seguinte da mesma visita (extração estruturada, sem try/except em
    runner.py), que roda DEPOIS da classificação de Página e ANTES de
    save_row()/decisions.jsonl."""
    telemetry = TelemetryCollector()
    seeds = [("http://d/a", None)]
    url_map = {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)

    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}

    class _CrashingExtractor:
        def extract(self, **kwargs):
            raise RuntimeError("crash simulado na extração, após a chamada de Página")

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.3),
        page_classifier=_PageClf(page_map, telemetry, custo_page=0.9),
        extractor=_CrashingExtractor(), llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        telemetry=telemetry,
    )
    with pytest.raises(RuntimeError, match="crash simulado na extra"):
        pipe.run(seeds)

    jsonl_paths = list(Path(tmp_path).glob("decisions_*.jsonl"))
    if jsonl_paths:
        assert jsonl_paths[0].read_text(encoding="utf-8").strip() == ""

    lines = _ledger_lines(tmp_path)
    assert len(lines) == 2   # URL + Página, ambas persistidas apesar do crash
    total = sum(l["estimated_cost_budget"] for l in lines)
    assert total == pytest.approx(1.2)   # 0.3 + 0.9


def test_reconciliacao_ledger_prevalece_sobre_checkpoint_atrasado(tmp_path, monkeypatch):
    """checkpoint_every alto o suficiente para nunca disparar durante a
    execução -> checkpoint só é escrito ao FINAL (valor correto), mas o
    teste força um checkpoint parcial/desatualizado manualmente para provar
    que o max() com o ledger reconciliado prevalece quando o ledger tem
    mais informação."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None), ("http://d/c", None)]
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}

    telemetry1 = TelemetryCollector()
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry1, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=2, expand_depth=0, save_pages=False, dry_run=False,   # só A,B
        checkpoint_path=str(ckpt), checkpoint_every=1,
        telemetry=telemetry1,
    )
    pipe1.run(seeds)

    # Corrompe o checkpoint para simular um valor DEFASADO/menor que o real
    # (ex.: escrita parcial anterior) — a reconciliação a partir do ledger
    # deve prevalecer via max(), não o valor salvo (mais baixo) do checkpoint.
    snap = json.loads(ckpt.read_text(encoding="utf-8"))
    assert snap["api_cost_budget_usd"] == 2.0
    snap["api_cost_budget_usd"] = 0.5   # defasado artificialmente
    ckpt.write_text(json.dumps(snap), encoding="utf-8")

    telemetry2 = TelemetryCollector()
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry2, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
        telemetry=telemetry2,
    )
    result2 = pipe2.run(seeds)
    # reconciliado do ledger = 2.0 (A+B), prevalece sobre o 0.5 do
    # checkpoint corrompido; + C (nova visita) = 3.0.
    assert result2["execution"]["api_cost_budget_usd"] == 3.0


def test_prevencao_dupla_contagem_ao_reler_ledger(tmp_path, monkeypatch):
    """Reler o mesmo ledger várias vezes (ex.: múltiplas tentativas de
    resume sem nenhuma nova chamada) não deve inflar o total — a soma é
    sempre recomputada do zero sobre as linhas existentes, nunca acumulada
    incrementalmente sobre uma leitura anterior."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = [("http://d/a", None), ("http://d/b", None)]
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in seeds}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=1.5),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        telemetry=telemetry,
    )
    pipe.run(seeds)
    ledger_path = list(Path(tmp_path).glob("llm_ledger_*.jsonl"))[0]

    r1 = runner._read_cost_reconciliation(ledger_path)
    r2 = runner._read_cost_reconciliation(ledger_path)
    r3 = runner._read_cost_reconciliation(ledger_path)
    assert r1 == r2 == r3
    assert r1["budget_usd"] == 3.0   # 2 * 1.5, não 6.0 nem 9.0 (sem inflar por releitura)


def test_resume_proximo_do_limite_financeiro_encerra_sem_nova_visita(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    ckpt = tmp_path / "ck.json"
    seeds = [(f"http://d/s{i}", None) for i in range(5)]
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in seeds}

    telemetry1 = TelemetryCollector()
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry1, custo_url=2.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=2, expand_depth=0, save_pages=False, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1,
        telemetry=telemetry1,
    )
    pipe1.run(seeds)   # custo acumulado real = 4.0 (2 visitas * 2.0)

    telemetry2 = TelemetryCollector()
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry2, custo_url=2.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
        max_api_cost_usd=4.0,   # já exatamente no teto reconciliado
        telemetry=telemetry2,
    )
    result2 = pipe2.run(seeds)
    assert result2["processed"] == 2          # nenhuma nova visita
    assert result2["execution"]["stop_reason"] == "max_api_cost"
    assert result2["execution"]["queue_remaining"] == 3
