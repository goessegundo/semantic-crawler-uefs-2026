#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 3 — estabilidade FULL x UNSEEN e inferencia seletiva da
classificacao de PAGINA no UNSEEN_194.

Somente leitura em relacao a todos os artefatos de origem. Reaplica as
MESMAS regras de universo/exclusao de
out_eval/metricas_conteudo_408/run_metrics_conteudo.py (via os artefatos
ja persistidos nas Rodadas 1-2). Nenhum modelo/API e reexecutado, nenhum
threshold e alterado, nenhuma regra de PENDENTE e modificada.

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/pagina/inferencia/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # <PROJECT_ROOT>

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
SNAPSHOT_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
SNAPSHOT_INDEX = SNAPSHOT_DIR / "snapshot_index.jsonl"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"
FULL_THEMATIC_PATH = ROOT / "out_eval" / "metricas_conteudo_408" / "thematic_metrics.csv"
FULL_VS_UNSEEN_PATH = ROOT / "out_eval" / "robustez_unseen" / "pagina" / "metricas" / "full_vs_unseen194.csv"

OUT_DIR = HERE
BOOTSTRAP_SEED = 20260807  # data da sessao (AAAAMMDD), documentada e fixa
N_BOOTSTRAP = 10000
N_TOTAL_POOL = 408

FAMILY_MAP = {
    "onto": "Ontologia",
    "llm_gemini_representativo_google_scholar": "Gemini",
    "llm_gemini_representativo_google_geral": "Gemini",
    "llm_gemini_representativo_ontologia": "Gemini",
    "llm_deepseek_representativo_google_scholar": "DeepSeek",
    "llm_deepseek_representativo_google_geral": "DeepSeek",
    "llm_deepseek_representativo_ontologia": "DeepSeek",
    "llm_ollama_gemma2_representativo_google_scholar": "Gemma",
    "llm_ollama_gemma2_representativo_google_geral": "Gemma",
    "llm_ollama_gemma2_representativo_ontologia": "Gemma",
    "emb_representativo_google_scholar": "Embedding",
    "emb_representativo_google_geral": "Embedding",
    "emb_representativo_ontologia": "Embedding",
}


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def load_gold():
    gold = {}
    with open(GOLD_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gold[r["url"]] = r["gold_final"]
    return gold


def load_snapshot_index():
    snap = {}
    with open(SNAPSHOT_INDEX, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            snap[d["url"]] = d
    return snap


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)
    return m["approaches"]


def load_decisions(csv_path_str):
    full_path = ROOT / csv_path_str.replace("\\", "/")
    with open(full_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return {r["url"]: r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        return [r["url"] for r in csv.DictReader(f)]


def load_full_thematic():
    with open(FULL_THEMATIC_PATH, encoding="utf-8-sig") as f:
        return {r["abordagem"]: r for r in csv.DictReader(f)}


def load_full_vs_unseen():
    with open(FULL_VS_UNSEEN_PATH, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    gold = load_gold()
    snap = load_snapshot_index()
    approaches = load_manifest()
    unseen_urls = load_unseen_194_urls()
    unseen_set = set(unseen_urls)
    full_thematic = load_full_thematic()
    full_vs_unseen_rows = load_full_vs_unseen()

    decisions_by_approach = {name: load_decisions(info["decisions_csv"])
                              for name, info in approaches.items()}

    report = {}

    # =====================================================================
    # A) Tabela FULL x UNSEEN completa (ja persistida — apenas exibida/copiada)
    # =====================================================================
    out_a = OUT_DIR / "A_full_vs_unseen194_completa.csv"
    with open(out_a, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(full_vs_unseen_rows[0].keys()))
        w.writeheader()
        for r in full_vs_unseen_rows:
            w.writerow(r)
    report["A_full_vs_unseen"] = full_vs_unseen_rows

    # =====================================================================
    # B) Ranking descritivo FULL e UNSEEN por F1 + estabilidade
    # =====================================================================
    def ffloat(v):
        return float(v) if v not in ("", None) else None

    rank_rows = []
    for r in full_vs_unseen_rows:
        rank_rows.append({
            "abordagem": r["abordagem"],
            "familia": FAMILY_MAP[r["abordagem"]],
            "F1_full": ffloat(r["F1_full"]),
            "F1_unseen": ffloat(r["F1_unseen"]),
        })

    ranking_full = sorted(rank_rows, key=lambda x: (x["F1_full"] is None, -(x["F1_full"] or -1)))
    ranking_unseen = sorted(rank_rows, key=lambda x: (x["F1_unseen"] is None, -(x["F1_unseen"] or -1)))

    pos_full = {r["abordagem"]: i + 1 for i, r in enumerate(ranking_full)}
    pos_unseen = {r["abordagem"]: i + 1 for i, r in enumerate(ranking_unseen)}

    out_b = OUT_DIR / "B_ranking_full_vs_unseen.csv"
    with open(out_b, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["abordagem", "familia", "F1_full", "posicao_full",
                      "F1_unseen", "posicao_unseen", "delta_posicao_unseen_menos_full"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rank_rows:
            ap = r["abordagem"]
            w.writerow({
                "abordagem": ap, "familia": r["familia"],
                "F1_full": r["F1_full"], "posicao_full": pos_full[ap],
                "F1_unseen": r["F1_unseen"], "posicao_unseen": pos_unseen[ap],
                "delta_posicao_unseen_menos_full": pos_unseen[ap] - pos_full[ap],
            })

    # estrutura por familia: media de F1 e "top family" por rodada
    from collections import defaultdict
    fam_full = defaultdict(list)
    fam_unseen = defaultdict(list)
    for r in rank_rows:
        fam_full[r["familia"]].append(r["F1_full"])
        fam_unseen[r["familia"]].append(r["F1_unseen"])
    fam_summary = []
    for fam in sorted(fam_full):
        f_full = [v for v in fam_full[fam] if v is not None]
        f_unseen = [v for v in fam_unseen[fam] if v is not None]
        fam_summary.append({
            "familia": fam,
            "F1_medio_full": round(sum(f_full) / len(f_full), 4) if f_full else None,
            "F1_medio_unseen": round(sum(f_unseen) / len(f_unseen), 4) if f_unseen else None,
        })
    out_b2 = OUT_DIR / "B_ranking_familias.csv"
    with open(out_b2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["familia", "F1_medio_full", "F1_medio_unseen"])
        w.writeheader()
        for r in fam_summary:
            w.writerow(r)

    report["B_ranking_full"] = [r["abordagem"] for r in ranking_full]
    report["B_ranking_unseen"] = [r["abordagem"] for r in ranking_unseen]
    report["B_familias"] = fam_summary

    # =====================================================================
    # C) Identidade/divergencia entre as 3 variantes DeepSeek no UNSEEN
    # =====================================================================
    ds_scholar = decisions_by_approach["llm_deepseek_representativo_google_scholar"]
    ds_geral = decisions_by_approach["llm_deepseek_representativo_google_geral"]
    ds_onto = decisions_by_approach["llm_deepseek_representativo_ontologia"]

    def diff_decisions(a, b):
        diffs = []
        for u in unseen_set:
            da = a.get(u, {}).get("decision", "")
            db = b.get(u, {}).get("decision", "")
            if da != db:
                diffs.append({"url": u, "gold": gold.get(u, ""), "decision_A": da, "decision_B": db})
        return diffs

    diff_scholar_geral = diff_decisions(ds_scholar, ds_geral)
    diff_scholar_onto = diff_decisions(ds_scholar, ds_onto)
    diff_geral_onto = diff_decisions(ds_geral, ds_onto)

    out_c = OUT_DIR / "C_deepseek_divergencias_unseen194.csv"
    with open(out_c, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["par", "url", "gold", "decision_A", "decision_B"])
        w.writeheader()
        for label, diffs in (("Scholar_x_Geral", diff_scholar_geral),
                              ("Scholar_x_Ontologia", diff_scholar_onto),
                              ("Geral_x_Ontologia", diff_geral_onto)):
            for d in diffs:
                w.writerow({"par": label, **d})

    report["C_deepseek"] = {
        "n_diferentes_Scholar_x_Geral": len(diff_scholar_geral),
        "n_diferentes_Scholar_x_Ontologia": len(diff_scholar_onto),
        "n_diferentes_Geral_x_Ontologia": len(diff_geral_onto),
        "n_urls_unseen_total": len(unseen_set),
    }

    # =====================================================================
    # D-E) McNemar exato + bootstrap pareado estratificado:
    #        DeepSeek Scholar x Gemini Scholar
    # =====================================================================
    gm_scholar = decisions_by_approach["llm_gemini_representativo_google_scholar"]

    # universo elegivel: gold in {ACCEPT,REJECT} E pred de AMBOS in {ACCEPT,REJECT}
    eligible = []
    for u in unseen_set:
        g = gold.get(u, "")
        if g not in ("ACCEPT", "REJECT"):
            continue
        pa = ds_scholar.get(u, {}).get("decision", "")
        pb = gm_scholar.get(u, {}).get("decision", "")
        if pa not in ("ACCEPT", "REJECT") or pb not in ("ACCEPT", "REJECT"):
            continue
        eligible.append({"url": u, "gold": g, "pred_deepseek": pa, "pred_gemini": pb})

    n_eligible_pair = len(eligible)

    both_correct = ds_correct_gm_wrong = ds_wrong_gm_correct = both_wrong = 0
    for e in eligible:
        ok_ds = (e["pred_deepseek"] == e["gold"])
        ok_gm = (e["pred_gemini"] == e["gold"])
        if ok_ds and ok_gm:
            both_correct += 1
        elif ok_ds and not ok_gm:
            ds_correct_gm_wrong += 1
        elif (not ok_ds) and ok_gm:
            ds_wrong_gm_correct += 1
        else:
            both_wrong += 1

    b = ds_correct_gm_wrong
    c = ds_wrong_gm_correct
    n_discordant = b + c
    if n_discordant > 0:
        res = binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided")
        p_exact = res.pvalue
    else:
        p_exact = 1.0

    # decomposicao das discordancias por gold
    disc_by_gold = {"ACCEPT": {"b_ds_correto_gm_incorreto": 0, "c_ds_incorreto_gm_correto": 0},
                     "REJECT": {"b_ds_correto_gm_incorreto": 0, "c_ds_incorreto_gm_correto": 0}}
    for e in eligible:
        ok_ds = (e["pred_deepseek"] == e["gold"])
        ok_gm = (e["pred_gemini"] == e["gold"])
        if ok_ds and not ok_gm:
            disc_by_gold[e["gold"]]["b_ds_correto_gm_incorreto"] += 1
        elif (not ok_ds) and ok_gm:
            disc_by_gold[e["gold"]]["c_ds_incorreto_gm_correto"] += 1

    mcnemar_summary = {
        "par": "DeepSeek Scholar x Gemini Scholar",
        "universo": "URLs do UNSEEN_194 com gold em {ACCEPT,REJECT} e predicao valida (ACCEPT/REJECT) em AMBAS as abordagens",
        "n_eligivel_ambas_matrizes": n_eligible_pair,
        "ambos_corretos": both_correct,
        "b_deepseek_correto_gemini_incorreto": ds_correct_gm_wrong,
        "c_deepseek_incorreto_gemini_correto": ds_wrong_gm_correct,
        "ambos_incorretos": both_wrong,
        "n_discordante_b_mais_c": n_discordant,
        "p_bilateral_exato_binomial": round(p_exact, 6),
        "discordancias_por_gold": disc_by_gold,
    }

    with open(OUT_DIR / "D_mcnemar_deepseek_scholar_x_gemini_scholar.json", "w", encoding="utf-8") as f:
        json.dump(mcnemar_summary, f, ensure_ascii=False, indent=2)

    out_eligible_csv = OUT_DIR / "D_par_deepseek_scholar_x_gemini_scholar_urls.csv"
    with open(out_eligible_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["url", "gold", "pred_deepseek", "pred_gemini"])
        w.writeheader()
        for e in eligible:
            w.writerow(e)

    report["D_mcnemar"] = mcnemar_summary

    # ---------------------------------------------------------------
    # E) Bootstrap pareado ESTRATIFICADO por gold, B=10000, seed fixa
    # ---------------------------------------------------------------
    accept_idx = [i for i, e in enumerate(eligible) if e["gold"] == "ACCEPT"]
    reject_idx = [i for i, e in enumerate(eligible) if e["gold"] == "REJECT"]
    n_accept = len(accept_idx)
    n_reject = len(reject_idx)

    gold_arr = np.array([1 if e["gold"] == "ACCEPT" else 0 for e in eligible])
    pred_ds_arr = np.array([1 if e["pred_deepseek"] == "ACCEPT" else 0 for e in eligible])
    pred_gm_arr = np.array([1 if e["pred_gemini"] == "ACCEPT" else 0 for e in eligible])

    def prf(gold_bin, pred_bin):
        tp = int(np.sum((pred_bin == 1) & (gold_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (gold_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (gold_bin == 1)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = (2 * precision * recall / (precision + recall)
              if not np.isnan(precision) and not np.isnan(recall) and (precision + recall) > 0
              else np.nan)
        return precision, recall, f1

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas_p, deltas_r, deltas_f1 = [], [], []

    for _ in range(N_BOOTSTRAP):
        samp_accept = rng.choice(accept_idx, size=n_accept, replace=True) if n_accept > 0 else np.array([], dtype=int)
        samp_reject = rng.choice(reject_idx, size=n_reject, replace=True) if n_reject > 0 else np.array([], dtype=int)
        samp_idx = np.concatenate([samp_accept, samp_reject]).astype(int)

        g_s = gold_arr[samp_idx]
        ds_s = pred_ds_arr[samp_idx]
        gm_s = pred_gm_arr[samp_idx]

        p_ds, r_ds, f1_ds = prf(g_s, ds_s)
        p_gm, r_gm, f1_gm = prf(g_s, gm_s)

        deltas_p.append(p_ds - p_gm)
        deltas_r.append(r_ds - r_gm)
        deltas_f1.append(f1_ds - f1_gm)

    def ci(arr):
        arr = np.array(arr, dtype=float)
        arr = arr[~np.isnan(arr)]
        return {
            "mean_delta": round(float(np.mean(arr)), 4) if len(arr) else None,
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4) if len(arr) else None,
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4) if len(arr) else None,
            "n_replicas_validas": int(len(arr)),
        }

    p_obs, r_obs, f1_obs_ds = prf(gold_arr, pred_ds_arr)
    p_obs_gm, r_obs_gm, f1_obs_gm = prf(gold_arr, pred_gm_arr)

    bootstrap_summary = {
        "par": "DeepSeek Scholar - Gemini Scholar",
        "metodo": "bootstrap pareado estratificado por gold (ACCEPT/REJECT), reamostragem independente dentro de cada estrato preservando n_accept e n_reject observados",
        "B": N_BOOTSTRAP,
        "seed": BOOTSTRAP_SEED,
        "n_eligivel_ambas_matrizes": n_eligible_pair,
        "n_accept_estrato": n_accept,
        "n_reject_estrato": n_reject,
        "delta_observado_Precision_deepseek_menos_gemini": round(p_obs - p_obs_gm, 4),
        "delta_observado_Recall_deepseek_menos_gemini": round(r_obs - r_obs_gm, 4),
        "delta_observado_F1_deepseek_menos_gemini": round(f1_obs_ds - f1_obs_gm, 4),
        "bootstrap_delta_Precision": ci(deltas_p),
        "bootstrap_delta_Recall": ci(deltas_r),
        "bootstrap_delta_F1": ci(deltas_f1),
    }

    with open(OUT_DIR / "E_bootstrap_deepseek_scholar_x_gemini_scholar.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_summary, f, ensure_ascii=False, indent=2)

    report["E_bootstrap"] = bootstrap_summary

    # =====================================================================
    # F) Composicao dos timeouts/PENDENTE-classificador das 3 variantes Gemma
    #    (entre os 43 ACCEPT / 114 REJECT tematicos processaveis do UNSEEN)
    # =====================================================================
    gemma_names = [n for n, f in FAMILY_MAP.items() if f == "Gemma"]

    # universo base: gold in {ACCEPT,REJECT} AND processable=True (independe da abordagem)
    base_accept = [u for u in unseen_set if gold.get(u) == "ACCEPT" and snap[u]["processable"]]
    base_reject = [u for u in unseen_set if gold.get(u) == "REJECT" and snap[u]["processable"]]
    n_base_accept = len(base_accept)
    n_base_reject = len(base_reject)

    gemma_rows = []
    for name in gemma_names:
        dec = decisions_by_approach[name]
        pend_accept = sum(1 for u in base_accept if dec.get(u, {}).get("decision", "") not in ("ACCEPT", "REJECT"))
        pend_reject = sum(1 for u in base_reject if dec.get(u, {}).get("decision", "") not in ("ACCEPT", "REJECT"))
        gemma_rows.append({
            "abordagem": name,
            "n_ACCEPT_tematico_processavel_base": n_base_accept,
            "ACCEPT_excluidos_PENDENTE_classificador": pend_accept,
            "ACCEPT_restantes_para_recall": n_base_accept - pend_accept,
            "n_REJECT_tematico_processavel_base": n_base_reject,
            "REJECT_excluidos_PENDENTE_classificador": pend_reject,
            "REJECT_restantes_para_recall": n_base_reject - pend_reject,
        })

    out_f = OUT_DIR / "F_gemma_composicao_timeouts_unseen194.csv"
    with open(out_f, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(gemma_rows[0].keys()))
        w.writeheader()
        for r in gemma_rows:
            w.writerow(r)

    report["F_gemma"] = gemma_rows

    # =====================================================================
    # grava resumo consolidado
    # =====================================================================
    with open(OUT_DIR / "resumo_rodada3.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ------------------------- impressao no console -------------------------
    print("=== A) Ranking FULL por F1 ===")
    for i, r in enumerate(ranking_full, 1):
        print(f"  {i:2d}. {r['abordagem']:50s} F1_full={r['F1_full']}")
    print()
    print("=== B) Ranking UNSEEN por F1 ===")
    for i, r in enumerate(ranking_unseen, 1):
        print(f"  {i:2d}. {r['abordagem']:50s} F1_unseen={r['F1_unseen']}")
    print()
    print("=== B) Familias (F1 medio) ===")
    for r in fam_summary:
        print(f"  {r['familia']:12s} full={r['F1_medio_full']} unseen={r['F1_medio_unseen']}")
    print()
    print("=== C) Divergencias DeepSeek (contagem de decisoes diferentes no UNSEEN) ===")
    print(f"  Scholar x Geral:     {len(diff_scholar_geral)}")
    print(f"  Scholar x Ontologia: {len(diff_scholar_onto)}")
    print(f"  Geral x Ontologia:   {len(diff_geral_onto)}")
    print()
    print("=== D) McNemar DeepSeek Scholar x Gemini Scholar ===")
    print(json.dumps(mcnemar_summary, ensure_ascii=False, indent=2))
    print()
    print("=== E) Bootstrap pareado estratificado ===")
    print(json.dumps(bootstrap_summary, ensure_ascii=False, indent=2))
    print()
    print("=== F) Gemma - composicao PENDENTE-classificador ===")
    for r in gemma_rows:
        print(f"  {r['abordagem']:50s} ACCEPT excl={r['ACCEPT_excluidos_PENDENTE_classificador']}/{r['n_ACCEPT_tematico_processavel_base']}  "
              f"REJECT excl={r['REJECT_excluidos_PENDENTE_classificador']}/{r['n_REJECT_tematico_processavel_base']}")


if __name__ == "__main__":
    main()
