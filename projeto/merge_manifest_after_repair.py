#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Recompõe o manifest.json de 13 abordagens depois de um reparo parcial —
substitui SOMENTE as abordagens reparadas (por falha de infraestrutura, ex.:
queda do Ollama), preservando intactas as demais entradas do manifest
original (backup pré-reparo).

Não recalcula nada, não roda evaluate_runs.py, não toca nos arquivos de
decisão — só combina dois arquivos manifest.json em um terceiro, e registra
um "repair_log" documentando o que foi substituído, quando e por quê.

Uso:
  python merge_manifest_after_repair.py \
    --backup-manifest experimento_04_pool_content_snapshot_sem_min_chars/_backup_before_rerun_<ts>/copias_seguranca/manifest_13_com_falha_ollama.json \
    --new-manifest experimento_04_pool_content_snapshot_sem_min_chars/manifest.json \
    --repaired-keys llm_ollama_gemma2_representativo_google_geral llm_ollama_gemma2_representativo_ontologia \
    --reason "Queda do servico Ollama (ollama.exe) durante a execucao original de 2026-07-24 -- ver investigacao na sessao" \
    --output experimento_04_pool_content_snapshot_sem_min_chars/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    p = argparse.ArgumentParser(description="Recompõe manifest.json de 13 abordagens após reparo parcial.")
    p.add_argument("--backup-manifest", required=True,
                   help="manifest.json original (13 abordagens, incluindo as com falha), preservado em backup.")
    p.add_argument("--new-manifest", required=True,
                   help="manifest.json recém-escrito pela reexecução parcial (só as abordagens reparadas).")
    p.add_argument("--repaired-keys", nargs="+", required=True,
                   help="Chaves de abordagem que foram reparadas (devem existir em --new-manifest).")
    p.add_argument("--reason", default="Reparo de execução com falha técnica.")
    p.add_argument("--output", required=True, help="Caminho de saída do manifest.json final (13 abordagens).")
    a = p.parse_args()

    backup = json.loads(Path(a.backup_manifest).read_text(encoding="utf-8"))
    new = json.loads(Path(a.new_manifest).read_text(encoding="utf-8"))

    backup_approaches = backup.get("approaches", {})
    new_approaches = new.get("approaches", {})

    missing = [k for k in a.repaired_keys if k not in new_approaches]
    if missing:
        raise SystemExit(f"[ERRO] Chaves em --repaired-keys ausentes de --new-manifest: {missing}")

    repair_log = []
    merged_approaches = dict(backup_approaches)
    for key in a.repaired_keys:
        old_info = backup_approaches.get(key)
        new_info = new_approaches[key]
        merged_approaches[key] = new_info
        repair_log.append({
            "approach_id": key,
            "reason": a.reason,
            "old_run_id": (old_info or {}).get("run_id"),
            "old_decisions_csv": (old_info or {}).get("decisions_csv"),
            "new_run_id": new_info.get("run_id"),
            "new_decisions_csv": new_info.get("decisions_csv"),
            "repaired_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

    final_manifest = dict(backup)  # preserva metadados originais (experiment_dir, snapshot_dir, started_at, etc.)
    final_manifest["approaches"] = merged_approaches
    final_manifest["repair_log"] = backup.get("repair_log", []) + repair_log
    final_manifest["repaired_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    out_path = Path(a.output)
    out_path.write_text(json.dumps(final_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[MERGE] Manifest final: {out_path}")
    print(f"[MERGE] Total de abordagens: {len(merged_approaches)}")
    print(f"[MERGE] Abordagens reparadas: {a.repaired_keys}")
    print(f"[MERGE] Abordagens preservadas do backup: "
          f"{[k for k in merged_approaches if k not in a.repaired_keys]}")


if __name__ == "__main__":
    main()
