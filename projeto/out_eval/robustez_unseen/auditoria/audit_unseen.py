#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 0 — auditoria e construção lógica do subconjunto UNSEEN.

Script somente-leitura em relação aos artefatos originais:
  - <WORKSPACE>/calibracao_piloto_multilingue.xlsx   (piloto original, 194 URLs)
  - refactor/pilot_gold.csv                     (166 URLs ACCEPT/REJECT do piloto)
  - refactor/out_eval/gold_humano/gold_final_pool_408.csv  (pool final, 408 URLs)

Gera artefatos exclusivamente em:
  refactor/out_eval/robustez_unseen/auditoria/

Não altera nenhum arquivo pré-existente.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urldefrag, urlparse, urlunparse

import openpyxl

# ---------------------------------------------------------------------------
# Canonicalização de URL — MESMA função usada pelo projeto
# (focused_crawler/discovery.py::canonicalize), reimplementada aqui de forma
# somente-leitura para não importar o pacote de execução do crawler.
# ---------------------------------------------------------------------------
def canonicalize(url: str) -> str:
    """
    Canonicaliza a URL de forma conservadora (não funde páginas distintas):
      - remove fragmento (#...)
      - minúsculas em esquema e host
      - remove portas padrão (:80 http, :443 https)
    Mantém path e query inalterados.
    """
    url, _ = urldefrag(url or "")
    p = urlparse(url)
    scheme = (p.scheme or "").lower()
    netloc = (p.netloc or "").lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    return urlunparse((scheme, netloc, p.path, p.params, p.query, ""))


REPO_ROOT = Path(__file__).resolve().parents[3]  # <PROJECT_ROOT>
PROJECT_ROOT = REPO_ROOT.parent  # <WORKSPACE>

PILOT_XLSX = PROJECT_ROOT / "calibracao_piloto_multilingue.xlsx"
PILOT_GOLD_CSV = REPO_ROOT / "pilot_gold.csv"
POOL_408_CSV = REPO_ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"

OUT_DIR = Path(__file__).resolve().parent
OUT_UNSEEN_194 = OUT_DIR / "unseen_194.csv"
OUT_UNSEEN_166 = OUT_DIR / "unseen_166.csv"
OUT_OVERLAP = OUT_DIR / "overlap_pilot_pool.csv"
OUT_SUMMARY = OUT_DIR / "audit_unseen_summary.json"


def load_pilot_194(path: Path) -> dict[str, str]:
    """Retorna {url_original: label} com label em {ACCEPT, REJECT, PENDENTE}."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Anotação"]
    rows = list(ws.iter_rows(values_only=True))[1:]  # pula header
    out: dict[str, str] = {}
    for r in rows:
        if not r or not r[0]:
            continue
        url = str(r[0]).strip()
        raw_label = str(r[1]).strip().upper() if len(r) > 1 and r[1] else ""
        label = raw_label if raw_label in ("ACCEPT", "REJECT") else "PENDENTE"
        out[url] = label
    return out


def load_pilot_gold_166(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["url"].strip(): row["final_label"].strip().upper() for row in reader}


def load_pool_408(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # 1-2. Carregar piloto canônico (194 URLs) e checar unicidade/labels
    # -----------------------------------------------------------------
    pilot194 = load_pilot_194(PILOT_XLSX)
    n_pilot_raw = len(pilot194)  # já deduplicado por dict; checar antes também
    wb = openpyxl.load_workbook(PILOT_XLSX, read_only=True, data_only=True)
    ws = wb["Anotação"]
    raw_rows = [r for r in list(ws.iter_rows(values_only=True))[1:] if r and r[0]]
    raw_urls = [str(r[0]).strip() for r in raw_rows]
    n_raw_rows = len(raw_urls)
    n_unique_raw = len(set(raw_urls))

    label_dist_194 = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
    for lbl in pilot194.values():
        label_dist_194[lbl] += 1

    # Relação com pilot_gold.csv (166 URLs ACCEPT/REJECT)
    pilot_gold_166 = load_pilot_gold_166(PILOT_GOLD_CSV)
    labeled_194 = {u: l for u, l in pilot194.items() if l in ("ACCEPT", "REJECT")}
    pg_diff_not_in_194 = set(pilot_gold_166) - set(labeled_194)
    labeled194_not_in_pg = set(labeled_194) - set(pilot_gold_166)
    label_mismatches = [
        u for u in (set(pilot_gold_166) & set(labeled_194))
        if pilot_gold_166[u] != labeled_194[u]
    ]

    # -----------------------------------------------------------------
    # 3-4. Canonicalizar e comparar piloto194 x pool408
    # -----------------------------------------------------------------
    pool_rows = load_pool_408(POOL_408_CSV)
    pool_urls_orig = [row["url"].strip() for row in pool_rows]
    n_pool_raw = len(pool_urls_orig)
    n_pool_unique_raw = len(set(pool_urls_orig))

    # canonical -> original (pool); detectar colisões de canonicalização
    pool_canon_to_orig: dict[str, list[str]] = {}
    for row in pool_rows:
        u = row["url"].strip()
        c = canonicalize(u)
        pool_canon_to_orig.setdefault(c, []).append(u)
    pool_canon_collisions = {c: v for c, v in pool_canon_to_orig.items() if len(v) > 1}

    pilot_canon_to_orig: dict[str, list[str]] = {}
    for u in pilot194:
        c = canonicalize(u)
        pilot_canon_to_orig.setdefault(c, []).append(u)
    pilot_canon_collisions = {c: v for c, v in pilot_canon_to_orig.items() if len(v) > 1}

    pool_canon_set = set(pool_canon_to_orig)
    pilot_canon_set = set(pilot_canon_to_orig)

    intersection_canon = pilot_canon_set & pool_canon_set
    pilot_not_in_pool_canon = pilot_canon_set - pool_canon_set
    pool_not_in_pilot_canon = pool_canon_set - pilot_canon_set

    pct_overlap_sobre_pool = 100.0 * len(intersection_canon) / n_pool_unique_raw
    pct_overlap_sobre_piloto = 100.0 * len(intersection_canon) / len(pilot_canon_set)

    # overlap detail csv
    with open(OUT_OVERLAP, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url_canonica", "em_piloto194", "em_pool408", "label_piloto194",
                    "urls_originais_piloto", "urls_originais_pool"])
        all_canon = sorted(pilot_canon_set | pool_canon_set)
        for c in all_canon:
            in_pilot = c in pilot_canon_set
            in_pool = c in pool_canon_set
            lbl = ""
            if in_pilot:
                # pode haver >1 original mapeando pro mesmo canonical; pega o label do primeiro
                orig = pilot_canon_to_orig[c][0]
                lbl = pilot194.get(orig, "")
            w.writerow([
                c, in_pilot, in_pool, lbl,
                "|".join(pilot_canon_to_orig.get(c, [])),
                "|".join(pool_canon_to_orig.get(c, [])),
            ])

    # -----------------------------------------------------------------
    # 6-7. UNSEEN_194 = pool408 cujo canonical não está no piloto194 (canonical)
    # -----------------------------------------------------------------
    unseen194_rows = [row for row in pool_rows if canonicalize(row["url"].strip()) not in pilot_canon_set]
    comp_194 = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "OUTRO": 0}
    for row in unseen194_rows:
        gf = (row.get("gold_final") or "").strip().upper()
        if gf in comp_194:
            comp_194[gf] += 1
        else:
            comp_194["OUTRO"] += 1
    comp_194["TOTAL"] = len(unseen194_rows)
    comp_194["ACCEPT_REJECT"] = comp_194["ACCEPT"] + comp_194["REJECT"]

    with open(OUT_UNSEEN_194, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(pool_rows[0].keys()) if pool_rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in unseen194_rows:
            w.writerow(row)

    # -----------------------------------------------------------------
    # 8. UNSEEN_166 = pool408 - URLs de pilot_gold.csv (canonicalizado)
    # -----------------------------------------------------------------
    pilot_gold_canon_set = {canonicalize(u) for u in pilot_gold_166}
    unseen166_rows = [row for row in pool_rows if canonicalize(row["url"].strip()) not in pilot_gold_canon_set]
    comp_166 = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "OUTRO": 0}
    for row in unseen166_rows:
        gf = (row.get("gold_final") or "").strip().upper()
        if gf in comp_166:
            comp_166[gf] += 1
        else:
            comp_166["OUTRO"] += 1
    comp_166["TOTAL"] = len(unseen166_rows)
    comp_166["ACCEPT_REJECT"] = comp_166["ACCEPT"] + comp_166["REJECT"]

    with open(OUT_UNSEEN_166, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(pool_rows[0].keys()) if pool_rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in unseen166_rows:
            w.writerow(row)

    # -----------------------------------------------------------------
    # 9. Diferença entre UNSEEN_194 e UNSEEN_166
    # -----------------------------------------------------------------
    unseen194_urls_canon = {canonicalize(r["url"].strip()) for r in unseen194_rows}
    unseen166_urls_canon = {canonicalize(r["url"].strip()) for r in unseen166_rows}

    # URLs que estão em 166 mas não em 194 (i.e. eram PENDENTE no piloto -> excluídas de 194, mantidas em 166)
    only_in_166 = unseen166_urls_canon - unseen194_urls_canon
    # URLs que estão em 194 mas não em 166 (não deveria ocorrer, pois 194 é subconjunto mais restritivo)
    only_in_194 = unseen194_urls_canon - unseen166_urls_canon

    diff_rows = []
    canon_to_pool_row = {canonicalize(r["url"].strip()): r for r in pool_rows}
    for c in sorted(only_in_166):
        pool_row = canon_to_pool_row.get(c, {})
        pilot_label = pilot194.get(pilot_canon_to_orig.get(c, [""])[0], "N/A") if c in pilot_canon_to_orig else "N/A"
        diff_rows.append({
            "url_canonica": c,
            "presente_em": "unseen166_apenas",
            "label_piloto194": pilot_label,
            "gold_final_pool408": pool_row.get("gold_final", ""),
        })
    for c in sorted(only_in_194):
        pool_row = canon_to_pool_row.get(c, {})
        diff_rows.append({
            "url_canonica": c,
            "presente_em": "unseen194_apenas",
            "label_piloto194": "N/A",
            "gold_final_pool408": pool_row.get("gold_final", ""),
        })

    OUT_DIFF = OUT_DIR / "diff_unseen194_vs_unseen166.csv"
    with open(OUT_DIFF, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url_canonica", "presente_em", "label_piloto194", "gold_final_pool408"])
        w.writeheader()
        for row in diff_rows:
            w.writerow(row)

    # -----------------------------------------------------------------
    # Resumo JSON
    # -----------------------------------------------------------------
    summary = {
        "arquivo_canonico_piloto": str(PILOT_XLSX),
        "piloto194": {
            "n_linhas_com_url_raw": n_raw_rows,
            "n_urls_unicas_raw": n_unique_raw,
            "n_urls_dict": n_pilot_raw,
            "duplicatas_url_exata": n_raw_rows - n_unique_raw,
            "distribuicao_labels": label_dist_194,
            "colisoes_canonicalizacao": pilot_canon_collisions,
        },
        "relacao_pilot_gold_csv": {
            "arquivo": str(PILOT_GOLD_CSV),
            "n_linhas": len(pilot_gold_166),
            "urls_em_pilot_gold_mas_nao_labeled_em_194": sorted(pg_diff_not_in_194),
            "urls_labeled_em_194_mas_nao_em_pilot_gold": sorted(labeled194_not_in_pg),
            "mismatches_de_label": sorted(label_mismatches),
            "conclusao": "pilot_gold.csv == subconjunto ACCEPT/REJECT de calibracao_piloto_multilingue.xlsx" if (
                not pg_diff_not_in_194 and not labeled194_not_in_pg and not label_mismatches
            ) else "DIVERGENCIA DETECTADA - revisar",
        },
        "pool408": {
            "arquivo": str(POOL_408_CSV),
            "n_linhas_raw": n_pool_raw,
            "n_urls_unicas_raw": n_pool_unique_raw,
            "duplicatas_url_exata": n_pool_raw - n_pool_unique_raw,
            "colisoes_canonicalizacao": pool_canon_collisions,
        },
        "overlap_piloto194_x_pool408": {
            "metodo_canonicalizacao": "focused_crawler.discovery.canonicalize (remove fragmento, lowercase scheme/host, remove porta padrao; mantem path/query)",
            "interseccao_canonica": len(intersection_canon),
            "piloto_nao_no_pool": len(pilot_not_in_pool_canon),
            "pool_nao_no_piloto": len(pool_not_in_pilot_canon),
            "pct_overlap_sobre_pool": round(pct_overlap_sobre_pool, 2),
            "pct_overlap_sobre_piloto": round(pct_overlap_sobre_piloto, 2),
        },
        "UNSEEN_194": {
            "definicao": "pool408 cujo canonical NAO esta entre as 194 URLs canonicas do piloto (inclui PENDENTE do piloto como 'visto')",
            **comp_194,
        },
        "UNSEEN_166": {
            "definicao": "pool408 cujo canonical NAO esta entre as 166 URLs canonicas de pilot_gold.csv (ACCEPT/REJECT apenas)",
            **comp_166,
        },
        "diferenca_194_vs_166": {
            "n_urls_apenas_em_unseen166": len(only_in_166),
            "n_urls_apenas_em_unseen194": len(only_in_194),
            "detalhe_csv": str(OUT_DIFF),
        },
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
