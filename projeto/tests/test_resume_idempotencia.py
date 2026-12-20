"""
Testes E2E-1B (item 1 e item 2): resume idempotente após crash ENTRE
checkpoints periódicos.

Reconstrói exatamente o cenário descrito no relatório E2E-1: checkpoint só é
salvo a cada checkpoint_every URLs; se o processo cai depois de processar
mais URLs do que o último checkpoint conhece, essas URLs ficavam "presas" na
fila salva (stale) e eram reprocessadas no resume — nova classificação, nova
"chamada LLM" (aqui simulada via contador), segunda linha experimental,
processed incoerente. Provamos que, após a correção (reconstrução a partir
de decisions_<rid>.jsonl/downloads_<rid>.jsonl, flush por linha), isso não
acontece mais.

Nenhuma rede ou chamada real de API é usada — downloader.download é
monkeypatchado para levantar RuntimeError na URL escolhida, simulando um
crash real (mesmo caminho sem try/except confirmado na E2E-0).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from focused_crawler.downloader import DownloadResult

import runner


class _URLScorer:
    def __init__(self):
        self.calls = []

    def classify_url(self, url, ctx):
        self.calls.append(url)
        return (0.9, "ACCEPT", "COMPLETED", "")


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _make_download(fail_on, final_url_map=None):
    def _dl(url, timeout_s=10.0):
        if url == fail_on:
            raise RuntimeError("crash simulado (conexão perdida)")
        final = (final_url_map or {}).get(url, url)
        return DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            final_url=final, content_type="text/html",
            html="<html><body>conteudo</body></html>",
        )
    return _dl


def test_resume_idempotente_apos_crash_entre_checkpoints(tmp_path, monkeypatch):
    """
    checkpoint_every=2: checkpoint salvo logo após A e B (fila salva=[C,D,E]).
    C é processada e persistida em seguida SEM novo checkpoint (processed=3
    não é múltiplo de 2) — exatamente a janela de inconsistência. D lança
    RuntimeError (crash simulado).
    """
    scorer = _URLScorer()
    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None), ("http://d/c", None),
             ("http://d/d", None), ("http://d/e", None)]

    monkeypatch.setattr(runner.downloader, "download", _make_download("http://d/d"))
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=2,
    )
    with pytest.raises(RuntimeError, match="crash simulado"):
        pipe1.run(seeds)

    # Checkpoint existe (foi salvo após A,B) mas está DEFASADO: ainda lista
    # C na fila salva, mesmo C já tendo sido concluída e persistida.
    assert ckpt.exists()
    snap = json.loads(ckpt.read_text(encoding="utf-8"))
    stale_queue_urls = {item[0] for item in snap["queue"]}
    assert "http://d/c" in stale_queue_urls  # prova A) a janela de inconsistência

    rows_before = _rows(tmp_path)
    assert set(rows_before) == {"http://d/a", "http://d/b", "http://d/c"}
    # A pré-classificação de D ocorre ANTES do download (que é onde o crash
    # simulado acontece) — D é classificada mas nunca persistida (o crash
    # interrompe antes de save_row), logo é CORRETO reclassificá-la no
    # resume. A garantia de idempotência é sobre unidades JÁ PERSISTIDAS
    # (A, B, C), não sobre D.
    assert scorer.calls == ["http://d/a", "http://d/b", "http://d/c", "http://d/d"]

    # Resume: SEM a correção, C seria reprocessada (2a chamada ao scorer,
    # 2a linha em decisions.csv). Com a correção, C é removida da fila
    # reconstruída a partir de decisions_<rid>.jsonl (fonte de verdade).
    monkeypatch.setattr(runner.downloader, "download", _make_download(None))
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=2, resume=True,
    )
    r2 = pipe2.run(seeds)
    assert r2["execution"]["stop_reason"] == "queue_empty"

    rows_after = _rows(tmp_path)
    assert set(rows_after) == {"http://d/a", "http://d/b", "http://d/c", "http://d/d", "http://d/e"}
    # B) idempotência: nenhuma URL CONCLUÍDA E PERSISTIDA antes do crash foi
    # reclassificada. D (classificada mas não persistida, pois seu download
    # crashou) É reprocessada — 2 chamadas ao todo, corretamente.
    assert scorer.calls.count("http://d/a") == 1
    assert scorer.calls.count("http://d/b") == 1
    assert scorer.calls.count("http://d/c") == 1  # CRÍTICO: sem a correção seria 2
    assert scorer.calls.count("http://d/d") == 2  # 1 antes do crash (não persistida) + 1 no resume
    assert scorer.calls.count("http://d/e") == 1
    # Nenhuma linha duplicada em decisions.csv (5 URLs -> 5 linhas, nunca 6).
    assert len(rows_after) == 5

    # processed final coerente com o nº real de linhas persistidas (5).
    assert r2["execution"]["urls_pre_classified"] == 5


def test_resume_reconstroi_descobertas_apos_ultimo_checkpoint(tmp_path, monkeypatch):
    """
    C descobre um link novo (child1) DEPOIS do último checkpoint salvo (que
    capturou o estado após A e B). D crash em seguida. Sem a reconciliação a
    partir de discoveries_<rid>.jsonl, child1 seria permanentemente perdido
    da fronteira no resume: não está na fila salva (stale) nem tem linha de
    decisão (nunca foi processado). Prova a propriedade "a frontier continua
    corretamente".
    """
    scorer = _URLScorer()
    html_com_link = '<html><body><p>x</p><a href="child1.html">c1</a></body></html>'
    html_sem_link = '<html><body><p>y</p></body></html>'

    def make_download(fail_on):
        def _dl(url, timeout_s=10.0):
            if url == fail_on:
                raise RuntimeError("crash simulado")
            html = html_com_link if url == "http://d/c" else html_sem_link
            return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                                  final_url=url, content_type="text/html", html=html)
        return _dl

    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None),
             ("http://d/c", None), ("http://d/d", None)]

    monkeypatch.setattr(runner.downloader, "download", make_download("http://d/d"))
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=20, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only",
        checkpoint_path=str(ckpt), checkpoint_every=2,
    )
    with pytest.raises(RuntimeError, match="crash simulado"):
        pipe1.run(seeds)

    snap = json.loads(ckpt.read_text(encoding="utf-8"))
    stale_queue_urls = {item[0] for item in snap["queue"]}
    assert "http://d/child1.html" not in stale_queue_urls  # ainda não descoberto no checkpoint

    monkeypatch.setattr(runner.downloader, "download", make_download(None))
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=20, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only",
        checkpoint_path=str(ckpt), checkpoint_every=2, resume=True,
    )
    r2 = pipe2.run(seeds)
    assert r2["execution"]["stop_reason"] == "queue_empty"

    rows_after = _rows(tmp_path)
    assert "http://d/child1.html" in rows_after  # reconstruído e processado
    assert scorer.calls.count("http://d/child1.html") == 1


def test_seen_final_urls_sobrevive_ao_resume(tmp_path, monkeypatch):
    """A->C processada e persistida ANTES do crash. Resume. B->C processada
    DEPOIS. Mesmo sem seen_final_urls em memória (perdida quando o processo
    morreu), B deve ficar marcada final_url_duplicate=True — reconstruído a
    partir de downloads_<rid>.jsonl no início do resume."""
    scorer = _URLScorer()
    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None)]

    monkeypatch.setattr(
        runner.downloader, "download",
        _make_download("http://d/b", final_url_map={"http://d/a": "http://d/final-c"}),
    )
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1,
    )
    with pytest.raises(RuntimeError, match="crash simulado"):
        pipe1.run(seeds)

    rows_before = _rows(tmp_path)
    assert rows_before["http://d/a"]["final_url_duplicate"] == "False"

    monkeypatch.setattr(
        runner.downloader, "download",
        _make_download(None, final_url_map={"http://d/b": "http://d/final-c"}),
    )
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=scorer, page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
    )
    pipe2.run(seeds)

    rows_after = _rows(tmp_path)
    assert rows_after["http://d/a"]["final_url_duplicate"] == "False"
    assert rows_after["http://d/b"]["final_url_duplicate"] == "True"  # CRÍTICO
    assert rows_after["http://d/a"]["canonical_final_url"] == "http://d/final-c"
    assert rows_after["http://d/b"]["canonical_final_url"] == "http://d/final-c"


def test_linha_truncada_e_ignorada_e_url_e_reprocessada(tmp_path):
    """Se uma linha de decisions_<rid>.jsonl ficar truncada (interrupção a
    meio da escrita), _read_completed_urls a ignora — a URL correspondente
    NÃO entra em already_done e será reprocessada no resume (mais seguro do
    que arriscar excluir uma URL cuja persistência não se confirma)."""
    jsonl_path = tmp_path / "decisions_123.jsonl"
    jsonl_path.write_text(
        '{"url": "http://d/a", "pre_decision": "ACCEPT"}\n'
        '{"url": "http://d/b", "pre_dec',  # linha truncada, sem \n final
        encoding="utf-8",
    )
    done = runner._read_completed_urls(jsonl_path)
    assert done == {"http://d/a"}


def test_read_completed_urls_arquivo_inexistente(tmp_path):
    assert runner._read_completed_urls(tmp_path / "nao_existe.jsonl") == set()


def test_read_seen_final_urls_arquivo_inexistente(tmp_path):
    assert runner._read_seen_final_urls(tmp_path / "nao_existe.jsonl") == set()
