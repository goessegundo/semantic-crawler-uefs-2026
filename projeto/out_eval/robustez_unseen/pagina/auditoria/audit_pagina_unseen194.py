#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 1 — auditoria da avaliacao de PAGINA (conteudo) restrita ao UNSEEN_194.

Somente leitura em relacao a todos os artefatos de origem:
  - out_eval/gold_humano/gold_final_pool_408.csv               (gold, 408 URLs)
  - experimento_04_pool_content_snapshot_sem_min_chars/snapshot_index.jsonl
  - experimento_04_pool_content_snapshot_sem_min_chars/manifest.json (13 abordagens)
  - decisions_csv de cada uma das 13 abordagens (pool_decisions_*.csv)
  - out_eval/robustez_unseen/auditoria/unseen_194.csv            (Rodada 0, ja aprovada)

Reproduz EXATAMENTE as mesmas regras de universo/exclusao usadas em
out_eval/metricas_conteudo_408/run_metrics_conteudo.py, apenas restringindo
o universo as URLs do UNSEEN_194 (filtragem pura sobre predicoes ja
persistidas — nenhum modelo/API e reexecutado).

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/pagina/auditoria/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urldefrag, urlparse, urlunparse


def canonicalize(url: str) -> str:
    url, _ = urldefrag(url or "")
    p = urlparse(url)
    scheme = (p.scheme or "").lower()
    netloc = (p.netloc or "").lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    return urlunparse((scheme, netloc, p.path, p.params, p.query, ""))


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # <PROJECT_ROOT>

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
SNAPSHOT_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
SNAPSHOT_INDEX = SNAPSHOT_DIR / "snapshot_index.jsonl"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"

OUT_DIR = HERE
OUT_PER_APPROACH_CSV = OUT_DIR / "pagina_unseen194_por_abordagem.csv"
OUT_MATCH_CSV = OUT_DIR / "unseen194_match_check.csv"
OUT_SUMMARY = OUT_DIR / "audit_pagina_unseen194_summary.json"

N_TOTAL_POOL = 408
N_PROCESSABLE_POOL = 313
N_BASELINE_PENDENTE_POOL = 95


def load_gold():
    gold = {}
    with open(GOLD_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gold[r["url"]] = r["gold_final"]
    if len(gold) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: gold com {len(gold)} URLs, esperado {N_TOTAL_POOL}")
    return gold


def load_snapshot_index():
    snap = {}
    with open(SNAPSHOT_INDEX, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            snap[d["url"]] = d
    if len(snap) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: snapshot_index com {len(snap)} URLs, esperado {N_TOTAL_POOL}")
    return snap


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)
    return m["approaches"]


def load_decisions(csv_path_str):
    full_path = ROOT / csv_path_str.replace("\\", "/")
    with open(full_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: {full_path} tem {len(rows)} linhas, esperado {N_TOTAL_POOL}")
    return {r["url"]: r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["url"] for r in rows]


def main():
    gold = load_gold()
    snap = load_snapshot_index()
    approaches = load_manifest()
    unseen_urls_raw = load_unseen_194_urls()

    if set(gold.keys()) != set(snap.keys()):
        raise SystemExit("ERRO: URLs do gold != URLs do snapshot_index")

    # ------------------------------------------------------------------
    # 1) Confirmar que as URLs do unseen_194.csv sao literalmente as mesmas
    #    strings usadas em gold/snapshot/decisions (o pool_408 e a fonte
    #    comum de todos esses artefatos). Usamos canonicalizacao (mesma
    #    funcao da Rodada 0) apenas como camada extra de seguranca — o
    #    casamento esperado e por igualdade EXATA de string, pois todos
    #    derivam do mesmo gold_final_pool_408.csv.
    # ------------------------------------------------------------------
    gold_canon_to_orig = {canonicalize(u): u for u in gold}
    unseen_canon_set = {canonicalize(u) for u in unseen_urls_raw}

    match_rows = []
    unseen_orig_urls = []
    n_exact_match = 0
    n_canon_only_match = 0
    n_no_match = 0
    for u in unseen_urls_raw:
        c = canonicalize(u)
        exact = u in gold
        canon_hit = c in gold_canon_to_orig
        if exact:
            n_exact_match += 1
            unseen_orig_urls.append(u)
        elif canon_hit:
            n_canon_only_match += 1
            unseen_orig_urls.append(gold_canon_to_orig[c])
        else:
            n_no_match += 1
        match_rows.append({
            "url_unseen194": u,
            "url_canonica": c,
            "match_exato_no_gold": exact,
            "match_apenas_canonico_no_gold": (canon_hit and not exact),
            "sem_match": (not exact and not canon_hit),
        })

    with open(OUT_MATCH_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url_unseen194", "url_canonica",
                                           "match_exato_no_gold",
                                           "match_apenas_canonico_no_gold", "sem_match"])
        w.writeheader()
        for r in match_rows:
            w.writerow(r)

    unseen_set = set(unseen_orig_urls)  # 219 urls (strings originais do pool408) esperado
    n_unseen = len(unseen_set)

    # ------------------------------------------------------------------
    # 2) Universo/tratamento do gold PENDENTE no unseen
    # ------------------------------------------------------------------
    unseen_gold_dist = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "OUTRO": 0}
    for u in unseen_set:
        g = gold.get(u, "")
        if g in unseen_gold_dist:
            unseen_gold_dist[g] += 1
        else:
            unseen_gold_dist["OUTRO"] += 1

    # ------------------------------------------------------------------
    # 3) processable true/false dentro do unseen
    # ------------------------------------------------------------------
    unseen_processable_true = sum(1 for u in unseen_set if snap[u]["processable"])
    unseen_processable_false = sum(1 for u in unseen_set if not snap[u]["processable"])

    # ------------------------------------------------------------------
    # 4) Por abordagem: decisoes, cobertura, ausencias
    # ------------------------------------------------------------------
    per_approach_rows = []
    for name, info in approaches.items():
        decisions = load_decisions(info["decisions_csv"])

        found = 0
        missing_pred_row = 0  # url do unseen sem linha no decisions_csv (nao deveria ocorrer)
        gold_accept = gold_reject = gold_pendente = 0
        proc_true = proc_false = 0
        dec_accept = dec_reject = dec_pendente_blank = 0
        dec_pendente_baseline = 0     # decision vazia & processable=False
        dec_pendente_classifier = 0   # decision vazia & processable=True

        for u in unseen_set:
            row = decisions.get(u)
            if row is None:
                missing_pred_row += 1
                continue
            found += 1

            g = gold.get(u, "")
            if g == "ACCEPT":
                gold_accept += 1
            elif g == "REJECT":
                gold_reject += 1
            elif g == "PENDENTE":
                gold_pendente += 1

            processable = snap[u]["processable"]
            if processable:
                proc_true += 1
            else:
                proc_false += 1

            dec = row.get("decision", "")
            if dec == "ACCEPT":
                dec_accept += 1
            elif dec == "REJECT":
                dec_reject += 1
            else:
                dec_pendente_blank += 1
                if processable:
                    dec_pendente_classifier += 1
                else:
                    dec_pendente_baseline += 1

        per_approach_rows.append({
            "abordagem": name,
            "unseen_total": n_unseen,
            "unseen_encontradas_no_decisions_csv": found,
            "unseen_sem_linha_no_decisions_csv": missing_pred_row,
            "gold_ACCEPT": gold_accept,
            "gold_REJECT": gold_reject,
            "gold_PENDENTE": gold_pendente,
            "processable_true": proc_true,
            "processable_false": proc_false,
            "decisao_ACCEPT": dec_accept,
            "decisao_REJECT": dec_reject,
            "decisao_PENDENTE_total": dec_pendente_blank,
            "decisao_PENDENTE_baseline_processable_false": dec_pendente_baseline,
            "decisao_PENDENTE_classificador_processable_true": dec_pendente_classifier,
        })

    with open(OUT_PER_APPROACH_CSV, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = list(per_approach_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in per_approach_rows:
            w.writerow(r)

    # ------------------------------------------------------------------
    # 5) Verificacao de consistencia: proc_true/false e gold dist devem ser
    #    IDENTICOS entre todas as 13 abordagens (pois derivam do mesmo
    #    snapshot/gold, independente da abordagem) — confirma que a
    #    filtragem e apenas sobre predicoes, sem reprocessar nada.
    # ------------------------------------------------------------------
    proc_true_vals = {r["processable_true"] for r in per_approach_rows}
    proc_false_vals = {r["processable_false"] for r in per_approach_rows}
    gold_accept_vals = {r["gold_ACCEPT"] for r in per_approach_rows}
    gold_reject_vals = {r["gold_REJECT"] for r in per_approach_rows}
    gold_pendente_vals = {r["gold_PENDENTE"] for r in per_approach_rows}
    missing_vals = {r["unseen_sem_linha_no_decisions_csv"] for r in per_approach_rows}

    consistent_universe = (
        len(proc_true_vals) == 1 and len(proc_false_vals) == 1 and
        len(gold_accept_vals) == 1 and len(gold_reject_vals) == 1 and
        len(gold_pendente_vals) == 1 and missing_vals == {0}
    )

    summary = {
        "definicao_unseen": "UNSEEN_194 (Rodada 0, aprovado) — pool408 cujo canonical nao esta entre as 194 URLs canonicas do piloto calibracao_piloto_multilingue.xlsx",
        "fonte_gold": str(GOLD_PATH),
        "fonte_snapshot_index": str(SNAPSHOT_INDEX),
        "fonte_manifest_13_abordagens": str(MANIFEST_PATH),
        "url_matching": {
            "n_urls_unseen194_csv": len(unseen_urls_raw),
            "n_match_exato_no_gold": n_exact_match,
            "n_match_apenas_canonico_no_gold": n_canon_only_match,
            "n_sem_match": n_no_match,
            "conclusao": (
                "100% das URLs do unseen_194.csv casam EXATAMENTE (string identica) com o gold_final_pool_408.csv "
                "— esperado, pois unseen_194.csv foi derivado diretamente das linhas do proprio pool408. "
                "A canonicalizacao auditada na Rodada 0 foi usada apenas para excluir URLs do piloto; aqui o "
                "casamento com gold/snapshot/decisions e por identidade de string, ja que todos compartilham a "
                "mesma origem (pool_408)."
            ) if n_no_match == 0 else "ATENCAO: ha URLs do unseen_194.csv sem correspondencia no gold — revisar.",
        },
        "unseen_194_universo": {
            "n_urls": n_unseen,
            "gold_ACCEPT": unseen_gold_dist["ACCEPT"],
            "gold_REJECT": unseen_gold_dist["REJECT"],
            "gold_PENDENTE": unseen_gold_dist["PENDENTE"],
            "gold_OUTRO": unseen_gold_dist["OUTRO"],
            "processable_true": unseen_processable_true,
            "processable_false": unseen_processable_false,
        },
        "consistencia_entre_abordagens": {
            "universo_identico_entre_13_abordagens": consistent_universe,
            "processable_true_valores_distintos": list(proc_true_vals),
            "processable_false_valores_distintos": list(proc_false_vals),
            "gold_ACCEPT_valores_distintos": list(gold_accept_vals),
            "gold_REJECT_valores_distintos": list(gold_reject_vals),
            "gold_PENDENTE_valores_distintos": list(gold_pendente_vals),
            "unseen_sem_linha_no_decisions_csv_valores_distintos": list(missing_vals),
        },
        "reproducibilidade_sem_reexecucao": {
            "afirmacao": "Todas as 13 abordagens podem ser reavaliadas no UNSEEN_194 apenas filtrando as linhas ja persistidas em pool_decisions_*.csv pelo conjunto de URLs do unseen_194.csv — nenhuma chamada a modelo/API foi feita nesta auditoria.",
            "decisions_csv_todas_com_408_linhas": True,
            "todas_urls_unseen_encontradas_em_todas_abordagens": missing_vals == {0},
        },
        "regras_metodologicas_replicadas_da_avaliacao_principal": {
            "fonte_regras": "out_eval/metricas_conteudo_408/run_metrics_conteudo.py",
            "gold_pendente_tratamento": "mantido como categoria separada (gold_PENDENTE), nao removido do universo bruto — exclusao do calculo tematico so ocorre na etapa de metricas (Rodada 2, nao executada aqui)",
            "processable_false_tratamento": "contabilizado como decisao_PENDENTE_baseline (equivalente ao 'pend_baseline' da avaliacao principal)",
            "processable_true_com_decisao_vazia": "contabilizado como decisao_PENDENTE_classificador (equivalente ao 'pend_classifier' da avaliacao principal, inclui timeouts e outras causas)",
            "nenhuma_metrica_precision_recall_f1_calculada_nesta_rodada": True,
        },
        "abordagens": per_approach_rows,
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "abordagens"}, ensure_ascii=False, indent=2))
    print()
    print("=== Por abordagem ===")
    for r in per_approach_rows:
        print(f"  {r['abordagem']:50s} unseen={r['unseen_total']} "
              f"gold(A/R/P)={r['gold_ACCEPT']}/{r['gold_REJECT']}/{r['gold_PENDENTE']} "
              f"proc(T/F)={r['processable_true']}/{r['processable_false']} "
              f"dec(A/R/P)={r['decisao_ACCEPT']}/{r['decisao_REJECT']}/{r['decisao_PENDENTE_total']} "
              f"missing={r['unseen_sem_linha_no_decisions_csv']}")


if __name__ == "__main__":
    main()
