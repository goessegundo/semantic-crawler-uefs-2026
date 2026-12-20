#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Forma o pool unificado de URLs para anotação manual (gold standard).

Coleta as URLs visitadas por qualquer abordagem dentro de um experimento e
classificadas como ACCEPT por pelo menos uma delas na etapa de classificação
de URL (pré-download) — REJECT por todas ou sem classificação válida em
nenhuma abordagem NÃO entram no pool temático (orientação de 2026-07-10; ver
NOTA_METODOLOGICA.md). Remove duplicidades e gera dois arquivos:

  pool_urls.csv        — pool completo com decisão de cada abordagem por URL
  pool_template.csv    — template para preenchimento pelos juízes (url, label)

Uso:
  python build_pool.py --experiment-dir experimento_01 --output out_eval/pool

  Com limite por abordagem (padrão: sem limite):
  python build_pool.py --experiment-dir experimento_01 --max-per-approach 500 --output out_eval/pool
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ── Leitura de decisions_*.csv ───────────────────────────────────────────────

def load_decisions_csv(path: Path, max_rows: Optional[int] = None) -> List[dict]:
    """Lê um decisions_*.csv e retorna lista de dicts normalizados."""
    rows = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("url") or "").strip()
            if not url:
                continue
            # Fora de escopo (idioma) não entra no pool de anotação.
            if (row.get("in_scope") or "").strip().lower() == "false":
                continue
            decision = (row.get("decision") or "").strip().upper()
            score = row.get("score") or row.get("score_url") or ""
            depth = row.get("depth") or "0"
            mode  = row.get("mode") or ""
            final_url = (row.get("final_url") or "").strip()
            rows.append({
                "url":       url,
                "decision":  decision,
                "score":     score,
                "depth":     depth,
                "mode":      mode,
                "final_url": final_url,
            })
            if max_rows and len(rows) >= max_rows:
                break
    return rows


def _find_latest_csv(directory: Path) -> Optional[Path]:
    csvs = sorted(directory.glob("decisions_*.csv"), key=lambda p: p.stat().st_mtime)
    return csvs[-1] if csvs else None


# ── Coleta de todas as abordagens ────────────────────────────────────────────

def collect_approaches(exp_dir: Path, max_per_approach: Optional[int]) -> Dict[str, List[dict]]:
    """
    Varre o experimento e retorna {label: [rows]} para cada abordagem encontrada.
    Detecta automaticamente subdirs onto/, llm_*/, emb_*/.
    """
    manifest_path = exp_dir / "manifest.json"
    approaches: Dict[str, List[dict]] = {}

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, info in manifest.get("approaches", {}).items():
            csv_path = info.get("decisions_csv")
            if csv_path and Path(csv_path).exists():
                rows = load_decisions_csv(Path(csv_path), max_per_approach)
                approaches[key] = rows
                print(f"[POOL]  {key:45s} {len(rows):5d} URLs")
    else:
        # Sem manifest: detecta subdirs automaticamente
        for subdir in sorted(exp_dir.iterdir()):
            if not subdir.is_dir():
                continue
            csv_path = _find_latest_csv(subdir)
            if csv_path:
                rows = load_decisions_csv(csv_path, max_per_approach)
                approaches[subdir.name] = rows
                print(f"[POOL]  {subdir.name:45s} {len(rows):5d} URLs")

    return approaches


# ── Formação do pool ─────────────────────────────────────────────────────────

def build_pool(approaches: Dict[str, List[dict]]) -> List[dict]:
    """
    Une todas as URLs de todas as abordagens, remove duplicatas e registra
    a decisão de cada abordagem para cada URL.

    Retorna lista de dicts com:
      url, <abordagem_1>, <abordagem_2>, ..., visited_by, n_approaches,
      any_accept, all_reject

    Filtro (orientação de 2026-07-10): o pool TEMÁTICO só contém URLs
    classificadas como ACCEPT por pelo menos uma abordagem, na etapa de
    CLASSIFICAÇÃO DE URL (pré-download) — não na classificação de conteúdo.
    URLs REJECT por todas as abordagens, ou sem classificação válida
    (falha técnica/PENDENTE em todas), NÃO entram no pool. Ver
    NOTA_METODOLOGICA.md.
    """
    approach_keys = list(approaches.keys())

    # url → {approach: decision}
    pool: Dict[str, Dict[str, str]] = {}
    # url → final_url mais recente observada (best-effort; pode ficar vazia se
    # a URL nunca foi baixada, ex.: REJECT em todas as abordagens na pré-classificação)
    final_url_by_url: Dict[str, str] = {}

    for key, rows in approaches.items():
        for row in rows:
            url = row["url"]
            if url not in pool:
                pool[url] = {}
            pool[url][key] = row["decision"]
            fu = row.get("final_url") or ""
            if fu and not final_url_by_url.get(url):
                final_url_by_url[url] = fu

    # Detecta URLs ORIGINAIS distintas que convergem para a MESMA final_url
    # (redirecionamento) — registrado, NUNCA mesclado silenciosamente (a
    # decisão de fundir ou não fica com o pesquisador na anotação).
    from collections import defaultdict
    urls_by_final: Dict[str, List[str]] = defaultdict(list)
    for url, fu in final_url_by_url.items():
        urls_by_final[fu].append(url)
    duplicate_groups = {fu: sorted(us) for fu, us in urls_by_final.items() if len(us) > 1}

    result = []
    for url, decisions in pool.items():
        visited_by = sorted(decisions.keys())
        any_accept  = any(d == "ACCEPT" for d in decisions.values())
        all_reject  = all(d == "REJECT" for d in decisions.values() if d)

        entry: dict = {"url": url}
        for key in approach_keys:
            entry[key] = decisions.get(key, "")
        entry["visited_by"]   = "|".join(visited_by)
        entry["n_approaches"] = len(visited_by)
        entry["any_accept"]   = "SIM" if any_accept  else "NAO"
        entry["all_reject"]   = "SIM" if all_reject  else "NAO"
        entry["final_url"]    = final_url_by_url.get(url, "")
        fu = final_url_by_url.get(url, "")
        entry["duplicate_final_url"] = "SIM" if fu and len(urls_by_final.get(fu, [])) > 1 else "NAO"
        result.append(entry)

    if duplicate_groups:
        print(f"\n[POOL] AVISO: {len(duplicate_groups)} final_url distintas alcançadas "
              f"por mais de uma URL original (redirecionamento convergente).")
        print("[POOL] Registrado em pool_urls.csv (coluna duplicate_final_url), "
              "NÃO mesclado automaticamente:")
        for fu, us in list(duplicate_groups.items())[:10]:
            print(f"[POOL]   final_url={fu}")
            for u in us:
                print(f"[POOL]     <- {u}")

    # Filtro do pool temático: apenas URLs ACCEPT por >= 1 abordagem na
    # classificação de URL. REJEITADAS por todas ou sem classificação válida
    # em nenhuma NÃO entram no pool de anotação (orientação de 2026-07-10).
    result = [r for r in result if r["any_accept"] == "SIM"]

    # Ordenação: por n_approaches desc (mais consenso primeiro).
    result.sort(key=lambda r: -r["n_approaches"])
    return result


# ── Relatório ────────────────────────────────────────────────────────────────

def print_report(pool: List[dict], approach_keys: List[str]) -> None:
    total     = len(pool)
    any_acc   = sum(1 for r in pool if r["any_accept"] == "SIM")
    all_rej   = sum(1 for r in pool if r["all_reject"] == "SIM")
    only_one  = sum(1 for r in pool if r["n_approaches"] == 1)

    print("\n" + "=" * 56)
    print("  POOL UNIFICADO DE URLs PARA ANOTAÇÃO")
    print("=" * 56)
    print(f"  Total de URLs únicas     : {total}")
    print(f"  Aceitas por >= 1 abordagem: {any_acc}")
    print(f"  Rejeitadas por todas     : {all_rej}")
    print(f"  Vistas por apenas 1      : {only_one}")
    print()
    print("  Por abordagem:")
    for key in approach_keys:
        acc = sum(1 for r in pool if r.get(key) == "ACCEPT")
        rej = sum(1 for r in pool if r.get(key) == "REJECT")
        tot = acc + rej
        print(f"    {key:45s}  total={tot:4d}  accept={acc:4d}  reject={rej:4d}")
    print("=" * 56)
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Forma o pool unificado de URLs para anotação manual."
    )
    p.add_argument("--experiment-dir", required=True,
                   help="Diretório do experimento (produzido por run_experiments.py).")
    p.add_argument("--max-per-approach", type=int, default=None,
                   help="Limite de URLs por abordagem antes da deduplicação. "
                        "Ex.: 500. Default: sem limite.")
    p.add_argument("--output", default="out_eval/pool",
                   help="Diretório de saída (default: out_eval/pool).")
    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    if not exp_dir.exists():
        raise SystemExit(f"[ERRO] Diretório não encontrado: {exp_dir}")

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[POOL] Experimento : {exp_dir.resolve()}")
    if a.max_per_approach:
        print(f"[POOL] Limite/abordagem: {a.max_per_approach} URLs")
    print()

    # Coleta
    approaches = collect_approaches(exp_dir, a.max_per_approach)
    if not approaches:
        raise SystemExit("[ERRO] Nenhuma abordagem encontrada no experimento.")

    # Pool
    pool = build_pool(approaches)
    approach_keys = list(approaches.keys())
    print_report(pool, approach_keys)

    # pool_urls.csv — completo com decisão de cada abordagem
    pool_csv = out_dir / "pool_urls.csv"
    fieldnames = ["url"] + approach_keys + ["visited_by", "n_approaches",
                                             "any_accept", "all_reject",
                                             "final_url", "duplicate_final_url"]
    with pool_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pool)
    print(f"[POOL] Pool completo salvo em : {pool_csv}  ({len(pool)} URLs)")

    # pool_template.csv — para preenchimento pelos juízes
    template_csv = out_dir / "pool_template.csv"
    with template_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["url", "label"])
        writer.writeheader()
        for row in pool:
            writer.writerow({"url": row["url"], "label": ""})
    print(f"[POOL] Template de anotacao  : {template_csv}")
    print(f"[POOL] Preencha 'label' com ACCEPT ou REJECT e use no build_gold.py.\n")


if __name__ == "__main__":
    main()
