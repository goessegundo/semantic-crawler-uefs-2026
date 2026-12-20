#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 4 — auditoria da avaliacao de URL / pre-download restrita ao UNSEEN_194.

Somente leitura em relacao a todos os artefatos de origem:
  - out_eval/gold_humano/gold_final_pool_408.csv         (gold, 408 URLs)
  - experimento_04_pool_url/manifest.json                 (lista oficial das 13 abordagens)
  - experimento_04_pool_url/<approach_id>/decisions_pool_url.csv  (408 linhas cada)
  - out_eval/pool_url_metrics_r1/compute_metrics_r1.py    (script oficial de referencia)
  - out_eval/robustez_unseen/auditoria/unseen_194.csv     (Rodada 0, ja aprovado/congelado)

Reproduz EXATAMENTE as mesmas regras de universo/PENDENTE de
out_eval/pool_url_metrics_r1/compute_metrics_r1.py, restringindo o universo
as 219 URLs do UNSEEN_194. Nao altera thresholds (Ontologia=0.24,
Embedding=0.18), nao recalibra, nao reexecuta classificador/API, nao
calcula McNemar/bootstrap/comparacao full x unseen nesta rodada.

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/url/auditoria/
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # <PROJECT_ROOT>

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
EXP_DIR = ROOT / "experimento_04_pool_url"
MANIFEST_PATH = EXP_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"

OUT_PER_APPROACH_CSV = HERE / "url_unseen194_por_abordagem.csv"
OUT_MATCH_CSV = HERE / "unseen194_match_check_url.csv"
OUT_SUMMARY = HERE / "audit_url_unseen194_summary.json"

N_TOTAL_POOL = 408
N_THEMATIC_FULL = 309

# thresholds documentados (NAO alterados nesta rodada — apenas registrados)
THRESHOLDS_DOCUMENTADOS = {
    "url_ontologia": 0.24,
    "url_embedding": 0.18,
}


def load_gold():
    with GOLD_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_TOTAL_POOL, f"esperado {N_TOTAL_POOL}, obtido {len(rows)}"
    gold = {r["url"].strip(): r["gold_final"].strip().upper() for r in rows}
    assert len(gold) == N_TOTAL_POOL
    counts = Counter(gold.values())
    assert counts == {"ACCEPT": 129, "REJECT": 180, "PENDENTE": 99}, dict(counts)
    return gold


def load_manifest():
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    approaches = m["approaches"]
    assert len(approaches) == 13
    return approaches


def load_decisions(approach_id):
    csv_path = EXP_DIR / approach_id / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_TOTAL_POOL, f"{approach_id}: esperado {N_TOTAL_POOL}, obtido {len(rows)}"
    return {r["url"].strip(): r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        return [r["url"].strip() for r in csv.DictReader(f)]


def main():
    gold = load_gold()
    thematic_urls_full = {u for u, g in gold.items() if g in ("ACCEPT", "REJECT")}
    assert len(thematic_urls_full) == N_THEMATIC_FULL

    approaches = load_manifest()
    unseen_urls = load_unseen_194_urls()

    # ------------------------------------------------------------------
    # 4-5) Cruzar unseen_194.csv com o universo do gold usado pela
    #      avaliacao de URL (mesmo gold_final_pool_408.csv da pagina —
    #      match esperado por igualdade EXATA de string, pois todos
    #      artefatos derivam da mesma fonte).
    # ------------------------------------------------------------------
    match_rows = []
    n_match = n_no_match = 0
    for u in unseen_urls:
        ok = u in gold
        match_rows.append({"url_unseen194": u, "match_exato_no_gold": ok})
        if ok:
            n_match += 1
        else:
            n_no_match += 1

    with open(OUT_MATCH_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url_unseen194", "match_exato_no_gold"])
        w.writeheader()
        for r in match_rows:
            w.writerow(r)

    unseen_set = set(unseen_urls)
    n_unseen = len(unseen_set)

    unseen_gold_dist = Counter(gold[u] for u in unseen_set)
    unseen_thematic = {u for u in unseen_set if gold[u] in ("ACCEPT", "REJECT")}
    n_unseen_thematic = len(unseen_thematic)

    # ------------------------------------------------------------------
    # 6-7) Por abordagem: decisoes/PENDENTE/missing + N efetivo da matriz
    #      tematica restrita ao UNSEEN_194, seguindo exatamente a regra de
    #      compute_metrics_r1.py: gold in {ACCEPT,REJECT} AND pred in
    #      {ACCEPT,REJECT}.
    # ------------------------------------------------------------------
    per_approach_rows = []
    for aid in approaches:
        decisions = load_decisions(aid)
        urls_here = set(decisions.keys())
        assert urls_here == set(gold.keys()), f"{aid}: conjunto de URLs diverge do gold"

        found = 0
        missing = 0
        dec_accept = dec_reject = dec_pendente = 0
        pendente_reasons = Counter()

        n_tematico_efetivo = 0
        excluidos_pendente_urls = []

        for u in unseen_set:
            row = decisions.get(u)
            if row is None:
                missing += 1
                continue
            found += 1
            dec = row["decision"]
            if dec == "ACCEPT":
                dec_accept += 1
            elif dec == "REJECT":
                dec_reject += 1
            else:
                dec_pendente += 1
                reason = row.get("reason", "") or "(vazio)"
                pendente_reasons[reason] += 1

            if u in unseen_thematic:
                if dec in ("ACCEPT", "REJECT"):
                    n_tematico_efetivo += 1
                else:
                    excluidos_pendente_urls.append(u)

        per_approach_rows.append({
            "approach_id": aid,
            "unseen_total": n_unseen,
            "unseen_encontradas_no_decisions_csv": found,
            "unseen_sem_linha_no_decisions_csv": missing,
            "decisao_ACCEPT": dec_accept,
            "decisao_REJECT": dec_reject,
            "decisao_PENDENTE": dec_pendente,
            "pendente_reasons": dict(pendente_reasons),
            "N_tematico_unseen_esperado": n_unseen_thematic,
            "N_tematico_unseen_efetivo": n_tematico_efetivo,
            "excluidos_do_tematico_por_pred_pendente": len(excluidos_pendente_urls),
            "urls_excluidas_por_pred_pendente": excluidos_pendente_urls,
        })

    with open(OUT_PER_APPROACH_CSV, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["approach_id", "unseen_total", "unseen_encontradas_no_decisions_csv",
                      "unseen_sem_linha_no_decisions_csv", "decisao_ACCEPT", "decisao_REJECT",
                      "decisao_PENDENTE", "pendente_reasons", "N_tematico_unseen_esperado",
                      "N_tematico_unseen_efetivo", "excluidos_do_tematico_por_pred_pendente",
                      "urls_excluidas_por_pred_pendente"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in per_approach_rows:
            r2 = dict(r)
            r2["pendente_reasons"] = json.dumps(r["pendente_reasons"], ensure_ascii=False)
            r2["urls_excluidas_por_pred_pendente"] = "|".join(r["urls_excluidas_por_pred_pendente"])
            w.writerow(r2)

    # ------------------------------------------------------------------
    # 8) Consistencia entre abordagens (universo gold/processavel independe
    #    da abordagem no nivel de URL — nao ha conceito de processable=false
    #    aqui, apenas pred PENDENTE do proprio classificador)
    # ------------------------------------------------------------------
    n_tem_efetivo_vals = {r["N_tematico_unseen_efetivo"] for r in per_approach_rows}
    missing_vals = {r["unseen_sem_linha_no_decisions_csv"] for r in per_approach_rows}
    todas_reavaliaveis_por_filtragem = (missing_vals == {0})

    summary = {
        "definicao_unseen": "UNSEEN_194 (Rodada 0, congelado/aprovado)",
        "arquivo_canonico_url_gold": str(GOLD_PATH),
        "script_oficial_referencia": str(ROOT / "out_eval" / "pool_url_metrics_r1" / "compute_metrics_r1.py"),
        "manifest_13_abordagens": str(MANIFEST_PATH),
        "regras_universo_avaliacao_principal_url": {
            "gold_counts_full_408": {"ACCEPT": 129, "REJECT": 180, "PENDENTE": 99},
            "n_tematico_full_esperado": N_THEMATIC_FULL,
            "regra_n_tematico": "gold in {ACCEPT,REJECT} AND pred in {ACCEPT,REJECT} (pred = decisions_pool_url.csv coluna 'decision', valores possiveis: ACCEPT/REJECT/PENDENTE explicito, sem valores vazios)",
            "resultado_avaliacao_principal": "as 13 abordagens de URL avaliaram TODAS as 309 URLs tematicas (N_tematico=309/309 em todas), confirmado em out_eval/pool_url_metrics_r1/confirmacao_n_tematico.txt — houve apenas 1 PENDENTE isolado (llm_gemini_representativo_google_scholar) e essa URL nao pertencia ao subconjunto tematico, logo nao reduziu o denominador",
            "tratamento_pendente_classificador": "quando ocorre, PENDENTE de predicao em URL tematica seria excluido do N_tematico (mesma regra de pagina) — mas na pratica isso quase nao ocorreu na avaliacao principal de URL, ao contrario da pagina onde ha exclusao substancial por processable=false e timeouts",
        },
        "url_matching": {
            "n_urls_unseen194_csv": len(unseen_urls),
            "n_match_exato_no_gold": n_match,
            "n_sem_match": n_no_match,
        },
        "unseen_194_universo_url": {
            "n_urls": n_unseen,
            "gold_ACCEPT": unseen_gold_dist.get("ACCEPT", 0),
            "gold_REJECT": unseen_gold_dist.get("REJECT", 0),
            "gold_PENDENTE": unseen_gold_dist.get("PENDENTE", 0),
            "gold_tematico_total": n_unseen_thematic,
        },
        "consistencia_entre_abordagens": {
            "N_tematico_unseen_efetivo_valores_distintos": sorted(n_tem_efetivo_vals),
            "todas_abordagens_sem_ausencias_missing_0": todas_reavaliaveis_por_filtragem,
        },
        "reproducibilidade_sem_reexecucao": {
            "afirmacao": "Todas as 13 abordagens de URL podem ser reavaliadas no UNSEEN_194 apenas filtrando as linhas ja persistidas em decisions_pool_url.csv pelo conjunto de 219 URLs do unseen_194.csv — nenhuma chamada a modelo/API foi feita nesta auditoria.",
            "decisions_csv_todas_com_408_linhas": True,
        },
        "thresholds_documentados_nao_alterados": THRESHOLDS_DOCUMENTADOS,
        "abordagens": per_approach_rows,
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "abordagens"}, ensure_ascii=False, indent=2))
    print()
    print("=== Por abordagem (UNSEEN_194, URL/pre-download) ===")
    for r in per_approach_rows:
        print(f"  {r['approach_id']:50s} unseen={r['unseen_total']} "
              f"dec(A/R/P)={r['decisao_ACCEPT']}/{r['decisao_REJECT']}/{r['decisao_PENDENTE']} "
              f"N_tem_efetivo={r['N_tematico_unseen_efetivo']}/{r['N_tematico_unseen_esperado']} "
              f"missing={r['unseen_sem_linha_no_decisions_csv']}")


if __name__ == "__main__":
    main()
