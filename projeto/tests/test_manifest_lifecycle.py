"""
Testes E2E-1B (item 3): ciclo de vida do manifest em crawl_massive.py —
RUNNING antes de pipe.run(), COMPLETED/INTERRUPTED depois, FAILED em exceção
não tratada. Isola essa lógica de runner.build_pipeline/scorer/downloader
(já cobertos em outros arquivos) usando um stub de pipeline monkeypatchado
em runner.build_pipeline — nenhuma rede, nenhuma chamada real ao pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import crawl_massive
import runner as runner_module


class _StubPipeline:
    """Substitui CrawlerPipeline: só implementa o que crawl_massive.main()
    usa (atributos opt-in + _resolve_resume_and_rid + run)."""

    def __init__(self, run_id="STUBRID", on_run=None):
        self.rate_limiter = None
        self.robots = None
        self.checkpoint_path = None
        self.checkpoint_every = None
        self.max_runtime_s = None
        self.resume = None
        self.shutdown_check = None
        self._run_id = run_id
        self._on_run = on_run

    def _resolve_resume_and_rid(self):
        return (False, {}, self._run_id)

    def run(self, seeds, _resolved=None):
        if self._on_run:
            return self._on_run(seeds, _resolved)
        return {
            "run_id": self._run_id,
            "execution": {"stop_reason": "queue_empty", "urls_pre_classified": len(seeds)},
        }


def _argv(tmp_path, extra=None):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\n", encoding="utf-8")
    rep = tmp_path / "rep.txt"
    rep.write_text("x", encoding="utf-8")
    out = tmp_path / "out"
    argv = [
        "crawl_massive.py",
        "--mode", "llm", "--seeds", str(seeds), "--domain", "TEA",
        "--rep-file", str(rep), "--llm-provider", "ollama", "--llm-model", "m",
        "--output-dir", str(out),
    ]
    if extra:
        argv += extra
    return argv, out


def _manifest_path(out_dir: Path, run_id: str) -> Path:
    return out_dir / f"manifest_{run_id}.json"


def test_manifest_running_antes_de_run_e_completed_depois(tmp_path, monkeypatch):
    argv, out = _argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    seen_status_during_run = {}

    def on_run(seeds, resolved):
        # Lê o manifest DE DENTRO do "run" simulado — prova que ele já foi
        # escrito com status=RUNNING antes de pipe.run() ser chamado.
        mpath = _manifest_path(out, "RID_OK")
        seen_status_during_run["status"] = json.loads(mpath.read_text(encoding="utf-8"))["status"]
        return {"run_id": "RID_OK", "execution": {"stop_reason": "queue_empty", "urls_pre_classified": 1}}

    stub = _StubPipeline(run_id="RID_OK", on_run=on_run)
    monkeypatch.setattr(runner_module, "build_pipeline", lambda ns: stub)

    crawl_massive.main()

    assert seen_status_during_run["status"] == "RUNNING"
    man = json.loads(_manifest_path(out, "RID_OK").read_text(encoding="utf-8"))
    assert man["status"] == "COMPLETED"
    assert man["finished_at"] is not None
    assert man["execution_summary"]["stop_reason"] == "queue_empty"


@pytest.mark.parametrize("stop_reason,expected_status", [
    ("queue_empty", "COMPLETED"),
    # E2E-2C, item 2 (aprovado): max_urls é conclusão PLANEJADA do piloto/
    # execução (orçamento atingido), não uma interrupção -> COMPLETED.
    ("max_urls", "COMPLETED"),
    # Ambos continuam INTERRUPTED: trabalho pendente, resumível, motivo
    # externo (shutdown) ou de segurança (max_runtime), não um objetivo
    # atingido.
    ("max_runtime", "INTERRUPTED"),
    ("shutdown", "INTERRUPTED"),
])
def test_manifest_status_por_stop_reason(tmp_path, monkeypatch, stop_reason, expected_status):
    argv, out = _argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    run_id = f"RID_{stop_reason}"

    def on_run(seeds, resolved):
        return {"run_id": run_id, "execution": {"stop_reason": stop_reason, "urls_pre_classified": 1}}

    stub = _StubPipeline(run_id=run_id, on_run=on_run)
    monkeypatch.setattr(runner_module, "build_pipeline", lambda ns: stub)

    crawl_massive.main()

    man = json.loads(_manifest_path(out, run_id).read_text(encoding="utf-8"))
    assert man["status"] == expected_status


def test_manifest_failed_em_excecao_nao_tratada_e_reraise(tmp_path, monkeypatch):
    argv, out = _argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    def on_run(seeds, resolved):
        raise RuntimeError("crash simulado durante o crawl")

    stub = _StubPipeline(run_id="RID_FAIL", on_run=on_run)
    monkeypatch.setattr(runner_module, "build_pipeline", lambda ns: stub)

    with pytest.raises(RuntimeError, match="crash simulado"):
        crawl_massive.main()

    man = json.loads(_manifest_path(out, "RID_FAIL").read_text(encoding="utf-8"))
    assert man["status"] == "FAILED"
    assert man["error"]["type"] == "RuntimeError"
    assert "crash simulado" in man["error"]["message"]
    assert man["finished_at"] is not None


def test_manifest_running_existe_mesmo_se_run_nunca_retorna(tmp_path, monkeypatch):
    """Caso extremo: o processo é morto durante pipe.run() de um jeito que
    nem propaga exceção Python (ex.: kill -9 externo) — fora do alcance de
    qualquer try/except em Python. O que garantimos é que o manifest RUNNING
    já estava em disco ANTES dessa chamada, então mesmo nesse caso a
    execução não fica completamente sem registro."""
    argv, out = _argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    def on_run(seeds, resolved):
        # Simula o processo morrendo sem exceção Python capturável: os.kill
        # em si não é testável de forma segura aqui, então verificamos a
        # pré-condição que sustenta a garantia (manifest já escrito).
        mpath = _manifest_path(out, "RID_KILL")
        assert mpath.exists()
        assert json.loads(mpath.read_text(encoding="utf-8"))["status"] == "RUNNING"
        return {"run_id": "RID_KILL", "execution": {"stop_reason": "queue_empty", "urls_pre_classified": 0}}

    stub = _StubPipeline(run_id="RID_KILL", on_run=on_run)
    monkeypatch.setattr(runner_module, "build_pipeline", lambda ns: stub)
    crawl_massive.main()
