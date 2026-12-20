"""
Teste de integração da Etapa 0 — proveniência no orquestrador.

Executa run_experiments.main() com o subprocesso do crawler substituído por um
no-op (nenhuma chamada real a LLM/rede/modelo). Verifica que:
  - cada execução (onto, llm, emb) gera config.json;
  - os insumos utilizados são copiados para <run>/inputs/;
  - o manifesto registra experiment_run_id e um run_id único por execução;
  - execuções distintas não compartilham diretório nem se sobrescrevem.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

import run_experiments


@pytest.fixture
def insumos(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("https://exemplo.org/a\nhttps://exemplo.org/b\n", encoding="utf-8")
    owl = tmp_path / "dominio.owl"
    owl.write_text("<owl/>", encoding="utf-8")
    rep = tmp_path / "representativo_google_scholar.txt"
    rep.write_text("texto representativo do dominio TEA", encoding="utf-8")
    return {"seeds": seeds, "owl": owl, "rep": rep}


def test_provenance_gerada_para_todas_abordagens(tmp_path, insumos, monkeypatch):
    exp_dir = tmp_path / "experimento_teste"

    # Substitui a execução real do runner por um no-op.
    monkeypatch.setattr(
        run_experiments.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=0),
    )

    argv = [
        "run_experiments.py",
        "--seeds", str(insumos["seeds"]),
        "--domain", "Transtorno do Espectro Autista (TEA)",
        "--owl", str(insumos["owl"]),
        "--rep-files-llm", str(insumos["rep"]),
        "--rep-files-emb", str(insumos["rep"]),
        "--llm-providers", "gemini",
        "--max-urls", "10",
        "--expand-depth", "1",
        "--experiment-dir", str(exp_dir),
        "--skip-eval",
    ]
    monkeypatch.setattr(run_experiments.sys, "argv", argv)

    run_experiments.main()

    # Manifesto
    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experiment_run_id"]
    approaches = manifest["approaches"]
    assert set(approaches) == {"onto", "llm_gemini_representativo_google_scholar", "emb_representativo_google_scholar"}

    run_ids = []
    for key, info in approaches.items():
        run_dir = exp_dir / key
        # config.json existe e é coerente
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg["experiment_run_id"] == manifest["experiment_run_id"]
        assert cfg["run_id"] == info["run_id"]
        assert len(cfg["inputs"]) >= 2
        assert all(len(i["sha256"]) == 64 for i in cfg["inputs"])
        run_ids.append(info["run_id"])

        # insumos copiados
        assert (run_dir / "inputs" / "seeds.txt").exists()

    # onto copia a ontologia; llm/emb copiam o representativo
    assert (exp_dir / "onto" / "inputs" / "dominio.owl").exists()
    assert (exp_dir / "llm_gemini_representativo_google_scholar" / "inputs" / "representativo_google_scholar.txt").exists()
    assert (exp_dir / "emb_representativo_google_scholar" / "inputs" / "representativo_google_scholar.txt").exists()

    # run_id único por execução (isolamento)
    assert len(set(run_ids)) == len(run_ids)
