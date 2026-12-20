"""
Testes da Etapa 0 — identidade e proveniência das execuções.

Cobrem:
  - SHA-256 estável e correto;
  - validação de insumo ausente;
  - cópia dos insumos para o diretório da execução;
  - escrita de config.json com run_id, hashes e parâmetros;
  - unicidade de run_id.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from focused_crawler import provenance


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def test_sha256_matches_hashlib(tmp_path):
    f = _write(tmp_path / "a.txt", b"conteudo de teste TEA")
    esperado = hashlib.sha256(b"conteudo de teste TEA").hexdigest()
    assert provenance.sha256_file(f) == esperado


def test_hash_input_returns_metadata(tmp_path):
    f = _write(tmp_path / "seeds.txt", b"https://exemplo.org\n")
    meta = provenance.hash_input(str(f))
    assert meta["name"] == "seeds.txt"
    assert meta["size_bytes"] == len(b"https://exemplo.org\n")
    assert len(meta["sha256"]) == 64
    assert Path(meta["path"]).is_absolute()


def test_hash_input_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        provenance.hash_input(str(tmp_path / "nao_existe.txt"))


def test_hash_inputs_ignores_empty(tmp_path):
    f = _write(tmp_path / "rep.txt", b"texto representativo")
    metas = provenance.hash_inputs([str(f), "", None])  # type: ignore[list-item]
    assert len(metas) == 1
    assert metas[0]["name"] == "rep.txt"


def test_copy_inputs_into_creates_copies(tmp_path):
    seeds = _write(tmp_path / "seeds.txt", b"url1\nurl2\n")
    rep = _write(tmp_path / "rep.txt", b"dominio")
    run_dir = tmp_path / "run"
    copied = provenance.copy_inputs_into(run_dir, [str(seeds), str(rep)])
    assert (run_dir / "inputs" / "seeds.txt").exists()
    assert (run_dir / "inputs" / "rep.txt").exists()
    # conteúdo preservado
    assert (run_dir / "inputs" / "seeds.txt").read_bytes() == b"url1\nurl2\n"
    assert set(copied.keys()) == {"seeds.txt", "rep.txt"}


def test_new_run_id_unique():
    ids = {provenance.new_run_id() for _ in range(50)}
    assert len(ids) == 50


def test_record_run_provenance_writes_config(tmp_path):
    seeds = _write(tmp_path / "seeds.txt", b"https://a\nhttps://b\n")
    rep = _write(tmp_path / "representativo_google_scholar.txt", b"texto")
    run_dir = tmp_path / "exp" / "llm_gemini_representativo_google_scholar"

    config = provenance.record_run_provenance(
        run_dir,
        experiment_run_id="EXP-123",
        approach_id="llm_gemini_representativo_google_scholar",
        approach="llm",
        domain="Transtorno do Espectro Autista (TEA)",
        params={"max_urls": 500, "expand_depth": 1},
        input_paths=[str(seeds), str(rep)],
        provider="gemini",
        model="models/gemini-2.5-flash",
        representative_source="representativo_google_scholar.txt",
    )

    # config.json existe e é coerente
    cfg_path = run_dir / "config.json"
    assert cfg_path.exists()
    disk = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert disk["experiment_run_id"] == "EXP-123"
    assert disk["approach"] == "llm"
    assert disk["provider"] == "gemini"
    assert disk["representative_source"] == "representativo_google_scholar.txt"
    assert disk["params"]["max_urls"] == 500
    assert len(disk["inputs"]) == 2
    assert all(len(i["sha256"]) == 64 for i in disk["inputs"])

    # run_id presente e único a cada chamada
    assert disk["run_id"] == config["run_id"]
    segunda = provenance.record_run_provenance(
        run_dir,
        experiment_run_id="EXP-123",
        approach_id="x",
        approach="llm",
        domain="d",
        params={},
        input_paths=[str(seeds)],
    )
    assert segunda["run_id"] != config["run_id"]

    # insumos copiados
    assert (run_dir / "inputs" / "seeds.txt").exists()
    assert (run_dir / "inputs" / "representativo_google_scholar.txt").exists()
