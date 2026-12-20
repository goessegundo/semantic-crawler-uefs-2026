"""
Proveniência e identidade de execuções do focused crawler.

Responsável por:
  - gerar identificadores estáveis de execução (run_id) e de abordagem (approach_id);
  - validar a existência dos artefatos de entrada imutáveis;
  - calcular o SHA-256 de cada artefato (rastreabilidade/reprodutibilidade);
  - copiar os artefatos efetivamente utilizados para o diretório da execução;
  - escrever o config.json da execução.

Este módulo NÃO altera nenhuma decisão do crawler. Apenas registra e copia.
Os artefatos de entrada (seeds, textos representativos, ontologia) são tratados
como imutáveis: são lidos, validados e copiados, nunca modificados.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Calcula o SHA-256 de um arquivo, lendo em blocos (suporta arquivos grandes)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def new_run_id() -> str:
    """Identificador de execução legível e único: <timestamp>-<sufixo>."""
    return time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]


def hash_input(path_str: str) -> Dict[str, object]:
    """
    Valida a existência de um artefato de entrada e retorna seus metadados de
    proveniência (nome, caminho absoluto, sha256, tamanho).

    Levanta FileNotFoundError se o artefato não existir — a execução não deve
    prosseguir sobre um insumo ausente.
    """
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Artefato de entrada não encontrado: {p}")
    return {
        "name": p.name,
        "path": str(p.resolve()),
        "sha256": sha256_file(p),
        "size_bytes": p.stat().st_size,
    }


def hash_inputs(path_list: List[str]) -> List[Dict[str, object]]:
    """Calcula proveniência de uma lista de artefatos, ignorando entradas vazias."""
    out: List[Dict[str, object]] = []
    for ip in path_list:
        if ip:
            out.append(hash_input(ip))
    return out


def copy_inputs_into(run_dir: Path, path_list: List[str]) -> Dict[str, str]:
    """
    Copia os artefatos efetivamente utilizados para <run_dir>/inputs/,
    preservando metadados (copy2). Retorna {nome_original: caminho_copiado}.
    """
    dest = Path(run_dir) / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    for ip in path_list:
        if not ip:
            continue
        src = Path(ip)
        if not src.exists():
            continue
        target = dest / src.name
        shutil.copy2(src, target)
        copied[src.name] = str(target)
    return copied


def build_config(
    *,
    run_id: str,
    experiment_run_id: str,
    approach_id: str,
    approach: str,
    domain: str,
    params: Dict[str, object],
    inputs: List[Dict[str, object]],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    representative_source: Optional[str] = None,
) -> Dict[str, object]:
    """Monta o dicionário de configuração/proveniência de uma execução."""
    return {
        "run_id": run_id,
        "experiment_run_id": experiment_run_id,
        "approach_id": approach_id,
        "approach": approach,
        "provider": provider,
        "model": model,
        "representative_source": representative_source,
        "domain": domain,
        "params": params,
        "inputs": inputs,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def write_config(run_dir: Path, config: Dict[str, object]) -> Path:
    """Escreve o config.json na raiz do diretório da execução."""
    path = Path(run_dir) / "config.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def record_run_provenance(
    run_dir: Path,
    *,
    experiment_run_id: str,
    approach_id: str,
    approach: str,
    domain: str,
    params: Dict[str, object],
    input_paths: List[str],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    representative_source: Optional[str] = None,
    copy_inputs: bool = True,
) -> Dict[str, object]:
    """
    Fluxo completo de proveniência de uma execução:
      1. gera run_id;
      2. valida + hasheia os insumos;
      3. copia os insumos utilizados para <run_dir>/inputs/;
      4. escreve config.json.

    Retorna o dicionário de config (para agregação no manifesto do experimento).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    run_id = new_run_id()
    inputs = hash_inputs(input_paths)

    if copy_inputs:
        copy_inputs_into(run_dir, input_paths)

    config = build_config(
        run_id=run_id,
        experiment_run_id=experiment_run_id,
        approach_id=approach_id,
        approach=approach,
        domain=domain,
        params=params,
        inputs=inputs,
        provider=provider,
        model=model,
        representative_source=representative_source,
    )
    write_config(run_dir, config)
    return config
