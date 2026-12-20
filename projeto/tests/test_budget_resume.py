"""
E2E-6, itens 13-15 — resume não pode zerar o orçamento financeiro. Testa a
reconciliação determinística a partir de decisions_<rid>.jsonl (mesma fonte
de verdade do resume de URLs, E2E-1B item 1), crash-safe independentemente
da cadência de checkpoint_every, sem dupla contagem. Não realiza rede.
"""

from __future__ import annotations

import csv
from pathlib import Path

from focused_crawler.downloader import DownloadResult
from focused_crawler.telemetry import LLMCall, TelemetryCollector
import runner


class _URLScorer:
    def __init__(self, mapping, telemetry, custo_url):
        self.mapping = mapping
        self.telemetry = telemetry
        self.custo_url = custo_url

    def classify_url(self, url, ctx):
        v = self.mapping.get(url, (0.9, "REJECT", "COMPLETED", ""))
        self.telemetry.record(LLMCall(
            stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
            latency_ms=1, input_tokens=1000, output_tokens=6, retries=0,
            estimated_cost=0.0, status="COMPLETED",
            cache_hit_tokens=0, cache_miss_tokens=1000, url=url,
            estimated_cost_budget=self.custo_url, estimated_cost_actual=self.custo_url / 2,
        ))
        return v


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _seeds(n, prefix="s"):
    return [(f"http://d/{prefix}{i}", None) for i in range(n)]


def _fake_dl(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          content_type="text/html", html="<html></html>")


def test_checkpoint_com_custo_e_resume_preserva(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    ckpt = tmp_path / "ck.json"
    seeds = _seeds(3)
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in seeds}

    telemetry1 = TelemetryCollector()
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry1, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1,
        telemetry=telemetry1,
    )
    result1 = pipe1.run(seeds)
    assert result1["execution"]["api_cost_budget_usd"] == 3.0

    # Processo novo (telemetria em memória reinicia do zero) + resume=True:
    # o orçamento acumulado NÃO pode reiniciar em 0.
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
    # fila já vazia (3 seeds, todas já concluídas) -> nenhuma nova visita,
    # orçamento permanece o já acumulado (3.0), não soma nem zera.
    assert result2["execution"]["api_cost_budget_usd"] == 3.0
    assert result2["processed"] == 3


def test_reconciliacao_apos_crash_entre_checkpoints(tmp_path, monkeypatch):
    """checkpoint_every=2: checkpoint salvo após A,B (custo salvo=2.0), mas
    C é concluída e persistida em decisions.jsonl, e a chamada de URL de D
    também já ocorreu de fato (classify_url roda antes do download), SEM
    novo checkpoint antes do crash simulado no download de D. Resume deve
    reconciliar a partir do LEDGER (fonte de verdade financeira, não
    decisions.jsonl nem o checkpoint defasado) -> 4.0 (A+B+C+D_abandonada),
    não 2.0 (checkpoint) nem 3.0 (decisions.jsonl, que não veria D)."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None), ("http://d/c", None),
             ("http://d/d", None)]
    # ACCEPT (não REJECT) para forçar o download de cada URL — save_pages=True
    # torna o conteúdo necessário mesmo sem page_classifier, garantindo que
    # o crash simulado no download de D seja de fato acionado.
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}

    def crash_dl(url, timeout_s=10.0):
        if url == "http://d/d":
            raise RuntimeError("crash simulado")
        return _fake_dl(url, timeout_s)
    monkeypatch.setattr(runner.downloader, "download", crash_dl)

    telemetry1 = TelemetryCollector()
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry1, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=2,
        telemetry=telemetry1,
    )
    import pytest
    with pytest.raises(RuntimeError, match="crash simulado"):
        pipe1.run(seeds)

    import json as _json
    snap = _json.loads(ckpt.read_text(encoding="utf-8"))
    assert snap.get("api_cost_budget_usd", 0.0) == 2.0   # checkpoint defasado (só A,B)

    rows_before = _rows(tmp_path)
    assert set(rows_before) == {"http://d/a", "http://d/b", "http://d/c"}  # C já persistida

    # Resume: reconciliação deve pegar os 3.0 reais (A+B+C), não os 2.0 do
    # checkpoint defasado, e continuar para D sem reprocessar A/B/C.
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)  # sem crash agora
    telemetry2 = TelemetryCollector()
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry2, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=2, resume=True,
        telemetry=telemetry2,
    )
    result2 = pipe2.run(seeds)
    # D ainda não tinha linha em decisions.jsonl (crash ocorreu durante o
    # download, DEPOIS da classificação de URL) -> é reprocessada; A,B,C não
    # são. Mas a chamada de URL de D já tinha ocorrido de fato ANTES do
    # crash (classify_url roda antes do download) e foi capturada pelo
    # ledger (fonte de verdade financeira) -> custo real acumulado no
    # ledger de pipe1 = A+B+C+D_abandonada = 4.0 (não 3.0: decisions.jsonl
    # só veria A+B+C). Reprocessar D gera uma chamada NOVA (novo call_id,
    # nova cobrança real) -> total = 4.0 (reconciliado) + 1.0 (D nova) = 5.0.
    assert result2["execution"]["api_cost_budget_usd"] == 5.0
    rows_after = _rows(tmp_path)
    assert set(rows_after) == {"http://d/a", "http://d/b", "http://d/c", "http://d/d"}
    # nenhuma dupla contagem: cada URL aparece em exatamente 1 linha.
    with (tmp_path / [p.name for p in tmp_path.glob("decisions_*.jsonl")][0]).open(
            encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    urls_in_jsonl = [_json.loads(l)["url"] for l in lines]
    assert len(urls_in_jsonl) == len(set(urls_in_jsonl)) == 4


def test_orcamento_proximo_do_teto_apos_resume_pode_encerrar_de_imediato(tmp_path, monkeypatch):
    """Se o orçamento reconciliado no resume já está no/acima do teto, a
    execução deve encerrar por max_api_cost ANTES de iniciar qualquer nova
    visita (mesmo com fila não vazia)."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    ckpt = tmp_path / "ck.json"
    seeds = _seeds(5)
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in seeds}

    telemetry1 = TelemetryCollector()
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry1, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=2, expand_depth=0, save_pages=False, dry_run=False,   # só 2 de 5
        checkpoint_path=str(ckpt), checkpoint_every=1,
        telemetry=telemetry1,
    )
    result1 = pipe1.run(seeds)
    assert result1["processed"] == 2
    assert result1["execution"]["queue_remaining"] == 3

    telemetry2 = TelemetryCollector()
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry2, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
        max_api_cost_usd=2.0,   # já reconciliado em exatamente 2.0
        telemetry=telemetry2,
    )
    result2 = pipe2.run(seeds)
    assert result2["processed"] == 2                       # nenhuma nova visita
    assert result2["execution"]["stop_reason"] == "max_api_cost"
    assert result2["execution"]["queue_remaining"] == 3
