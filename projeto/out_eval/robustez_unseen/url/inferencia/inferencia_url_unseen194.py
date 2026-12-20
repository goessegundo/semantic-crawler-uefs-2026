#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 6 — inferencia seletiva de URL/pre-download no UNSEEN_194.

Somente leitura. Reaplica as mesmas regras de universo de
out_eval/pool_url_metrics_r1/compute_metrics_r1.py, restrito as 165 URLs
tematicas do UNSEEN_194, e repete EXATAMENTE os mesmos dois pares
decisivos da avaliacao principal (out_eval/pool_url_metrics_r2 e
out_eval/pool_url_metrics_r3):

  A) DeepSeek Geral x Gemini Ontologia
  B) DeepSeek Geral x Gemma(ollama2) Ontologia

Recupera os resultados FULL ja persistidos (nao recalcula):
  - out_eval/pool_url_metrics_r2/mcnemar_r2.json
  - out_eval/pool_url_metrics_r3/bootstrap_r3.json

Nenhum modelo/API e reexecutado; nenhum threshold e alterado; nenhuma
recalibracao e feita.

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/url/inferencia/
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
EXP_DIR = ROOT / "experimento_04_pool_url"
MANIFEST_PATH = EXP_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"
FULL_MCNEMAR_PATH = ROOT / "out_eval" / "pool_url_metrics_r2" / "mcnemar_r2.json"
FULL_BOOTSTRAP_PATH = ROOT / "out_eval" / "pool_url_metrics_r3" / "bootstrap_r3.json"

OUT_DIR = HERE
BOOTSTRAP_SEED = 20260807  # mesma seed-base documentada usada no FULL (pool_url_metrics_r3)
N_BOOTSTRAP = 10000
N_TOTAL_POOL = 408

DS_SCHOLAR = "llm_deepseek_representativo_google_scholar"
DS_GERAL = "llm_deepseek_representativo_google_geral"
DS_ONTO = "llm_deepseek_representativo_ontologia"
GM_ONTO = "llm_gemini_representativo_ontologia"
GEMMA_ONTO = "llm_ollama_gemma2_representativo_ontologia"


def load_gold():
    with GOLD_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["url"].strip(): r["gold_final"].strip().upper() for r in rows}


def load_decisions(approach_id):
    csv_path = EXP_DIR / approach_id / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_TOTAL_POOL
    return {r["url"].strip(): r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        return [r["url"].strip() for r in csv.DictReader(f)]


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


def mcnemar_pair(eligible, name_a, name_b):
    both_correct = a_correct_b_wrong = a_wrong_b_correct = both_wrong = 0
    for e in eligible:
        ok_a = (e["pred_a"] == e["gold"])
        ok_b = (e["pred_b"] == e["gold"])
        if ok_a and ok_b:
            both_correct += 1
        elif ok_a and not ok_b:
            a_correct_b_wrong += 1
        elif (not ok_a) and ok_b:
            a_wrong_b_correct += 1
        else:
            both_wrong += 1

    b = a_correct_b_wrong
    c = a_wrong_b_correct
    n_disc = b + c
    p_exact = binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue if n_disc > 0 else 1.0

    disc_by_gold = {"ACCEPT": {"b": 0, "c": 0}, "REJECT": {"b": 0, "c": 0}}
    for e in eligible:
        ok_a = (e["pred_a"] == e["gold"])
        ok_b = (e["pred_b"] == e["gold"])
        if ok_a and not ok_b:
            disc_by_gold[e["gold"]]["b"] += 1
        elif (not ok_a) and ok_b:
            disc_by_gold[e["gold"]]["c"] += 1

    return {
        "par": f"{name_a} x {name_b}",
        "n_eligivel": len(eligible),
        "ambos_corretos": both_correct,
        "b_primeiro_correto_segundo_incorreto": a_correct_b_wrong,
        "c_primeiro_incorreto_segundo_correto": a_wrong_b_correct,
        "ambos_incorretos": both_wrong,
        "n_discordante": n_disc,
        "p_bilateral_exato": round(p_exact, 8),
        "discordancias_por_gold": disc_by_gold,
    }


def bootstrap_pair(eligible, name_a, name_b, seed_offset):
    accept_idx = [i for i, e in enumerate(eligible) if e["gold"] == "ACCEPT"]
    reject_idx = [i for i, e in enumerate(eligible) if e["gold"] == "REJECT"]
    n_accept, n_reject = len(accept_idx), len(reject_idx)

    gold_arr = np.array([1 if e["gold"] == "ACCEPT" else 0 for e in eligible])
    pred_a_arr = np.array([1 if e["pred_a"] == "ACCEPT" else 0 for e in eligible])
    pred_b_arr = np.array([1 if e["pred_b"] == "ACCEPT" else 0 for e in eligible])

    rng = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED).spawn(2)[seed_offset])

    deltas_p, deltas_r, deltas_f1 = [], [], []
    for _ in range(N_BOOTSTRAP):
        samp_accept = rng.choice(accept_idx, size=n_accept, replace=True) if n_accept > 0 else np.array([], dtype=int)
        samp_reject = rng.choice(reject_idx, size=n_reject, replace=True) if n_reject > 0 else np.array([], dtype=int)
        samp_idx = np.concatenate([samp_accept, samp_reject]).astype(int)

        g_s = gold_arr[samp_idx]
        a_s = pred_a_arr[samp_idx]
        b_s = pred_b_arr[samp_idx]

        p_a, r_a, f1_a = prf(g_s, a_s)
        p_b, r_b, f1_b = prf(g_s, b_s)
        deltas_p.append(p_a - p_b)
        deltas_r.append(r_a - r_b)
        deltas_f1.append(f1_a - f1_b)

    def ci(arr):
        arr = np.array(arr, dtype=float)
        arr = arr[~np.isnan(arr)]
        return {
            "mean_delta": round(float(np.mean(arr)), 4) if len(arr) else None,
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4) if len(arr) else None,
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4) if len(arr) else None,
            "ic95_inclui_zero": bool(np.percentile(arr, 2.5) <= 0 <= np.percentile(arr, 97.5)) if len(arr) else None,
            "n_replicas_validas": int(len(arr)),
        }

    p_obs_a, r_obs_a, f1_obs_a = prf(gold_arr, pred_a_arr)
    p_obs_b, r_obs_b, f1_obs_b = prf(gold_arr, pred_b_arr)

    return {
        "par": f"{name_a} - {name_b}",
        "seed_base": BOOTSTRAP_SEED,
        "seed_scheme": "np.random.SeedSequence(20260807).spawn(2) -> streams independentes por comparacao (mesmo esquema do FULL, pool_url_metrics_r3)",
        "B": N_BOOTSTRAP,
        "n_accept_estrato": n_accept,
        "n_reject_estrato": n_reject,
        "delta_observado_Precision": round(p_obs_a - p_obs_b, 4),
        "delta_observado_Recall": round(r_obs_a - r_obs_b, 4),
        "delta_observado_F1": round(f1_obs_a - f1_obs_b, 4),
        "bootstrap_delta_Precision": ci(deltas_p),
        "bootstrap_delta_Recall": ci(deltas_r),
        "bootstrap_delta_F1": ci(deltas_f1),
    }


def main():
    gold = load_gold()
    unseen_urls = load_unseen_194_urls()
    unseen_set = set(unseen_urls)
    assert len(unseen_set) == 219
    thematic_unseen = {u for u in unseen_set if gold[u] in ("ACCEPT", "REJECT")}
    assert len(thematic_unseen) == 165

    ds_scholar = load_decisions(DS_SCHOLAR)
    ds_geral = load_decisions(DS_GERAL)
    ds_onto = load_decisions(DS_ONTO)
    gm_onto = load_decisions(GM_ONTO)
    gemma_onto = load_decisions(GEMMA_ONTO)

    report = {}

    # =====================================================================
    # B) Divergencias intrafamilia DeepSeek (decisoes tematicas diferentes,
    #    restrito as 165 URLs tematicas do UNSEEN_194)
    # =====================================================================
    def diff_decisions(a, b):
        diffs = []
        for u in thematic_unseen:
            da = a[u]["decision"]
            db = b[u]["decision"]
            if da != db:
                diffs.append({"url": u, "gold": gold[u], "decision_A": da, "decision_B": db})
        return diffs

    diff_scholar_geral = diff_decisions(ds_scholar, ds_geral)
    diff_scholar_onto = diff_decisions(ds_scholar, ds_onto)
    diff_geral_onto = diff_decisions(ds_geral, ds_onto)

    out_b = OUT_DIR / "B_deepseek_divergencias_tematicas_unseen194_url.csv"
    with open(out_b, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["par", "url", "gold", "decision_A", "decision_B"])
        w.writeheader()
        for label, diffs in (("Scholar_x_Geral", diff_scholar_geral),
                              ("Scholar_x_Ontologia", diff_scholar_onto),
                              ("Geral_x_Ontologia", diff_geral_onto)):
            for d in diffs:
                w.writerow({"par": label, **d})

    report["B_deepseek_divergencias"] = {
        "n_tematicas_unseen": len(thematic_unseen),
        "n_diferentes_Scholar_x_Geral": len(diff_scholar_geral),
        "n_diferentes_Scholar_x_Ontologia": len(diff_scholar_onto),
        "n_diferentes_Geral_x_Ontologia": len(diff_geral_onto),
    }

    # =====================================================================
    # C-D) McNemar + bootstrap dos dois pares decisivos, restrito ao
    #      UNSEEN_194 tematico (165 URLs), usando SOMENTE URLs com predicao
    #      valida (ACCEPT/REJECT) em ambos os classificadores do par.
    # =====================================================================
    def build_eligible(dec_a, dec_b):
        eligible = []
        for u in thematic_unseen:
            g = gold[u]
            pa = dec_a[u]["decision"]
            pb = dec_b[u]["decision"]
            if pa not in ("ACCEPT", "REJECT") or pb not in ("ACCEPT", "REJECT"):
                continue
            eligible.append({"url": u, "gold": g, "pred_a": pa, "pred_b": pb})
        return eligible

    pares = [
        ("DeepSeek_Geral", "Gemini_Ontologia", ds_geral, gm_onto, DS_GERAL, GM_ONTO, "A"),
        ("DeepSeek_Geral", "Gemma_Ontologia", ds_geral, gemma_onto, DS_GERAL, GEMMA_ONTO, "B"),
    ]

    mcnemar_results = {}
    bootstrap_results = {}
    for label_a, label_b, dec_a, dec_b, name_a, name_b, tag in pares:
        eligible = build_eligible(dec_a, dec_b)
        mc = mcnemar_pair(eligible, name_a, name_b)
        mc["par_label"] = f"{label_a} x {label_b}"
        mcnemar_results[f"{label_a}_x_{label_b}"] = mc

        bs = bootstrap_pair(eligible, name_a, name_b, seed_offset=0 if tag == "A" else 1)
        bs["par_label"] = f"{label_a} - {label_b}"
        bootstrap_results[f"{label_a}_x_{label_b}"] = bs

        out_pair_csv = OUT_DIR / f"C_par_{label_a}_x_{label_b}_urls.csv"
        with open(out_pair_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["url", "gold", "pred_a", "pred_b"])
            w.writeheader()
            for e in eligible:
                w.writerow(e)

    with open(OUT_DIR / "C_mcnemar_pares_unseen194_url.json", "w", encoding="utf-8") as f:
        json.dump(mcnemar_results, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "D_bootstrap_pares_unseen194_url.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_results, f, ensure_ascii=False, indent=2)

    report["C_mcnemar"] = mcnemar_results
    report["D_bootstrap"] = bootstrap_results

    # =====================================================================
    # E) Comparacao inferencial FULL x UNSEEN (recupera FULL persistido)
    # =====================================================================
    full_mcnemar = json.loads(FULL_MCNEMAR_PATH.read_text(encoding="utf-8"))
    full_bootstrap = json.loads(FULL_BOOTSTRAP_PATH.read_text(encoding="utf-8"))

    full_mc_by_label = {c["label"]: c for c in full_mcnemar["comparisons"]}
    full_mc_ds_gm = full_mc_by_label["deepseek_geral_x_gemini_ontologia"]
    full_mc_ds_gemma = full_mc_by_label["deepseek_geral_x_ollama_ontologia"]

    full_bs_ds_gm = full_bootstrap["comparisons"]["deepseek_geral_x_gemini_ontologia"]
    full_bs_ds_gemma = full_bootstrap["comparisons"]["deepseek_geral_x_ollama_ontologia"]

    comparacao_full_unseen = {
        "DeepSeek_Geral_x_Gemini_Ontologia": {
            "FULL": {
                "n": full_mcnemar["n_tematico"],
                "n_discordante": full_mc_ds_gm["n_discordante"],
                "b": full_mc_ds_gm["b_A_correto_B_incorreto"],
                "c": full_mc_ds_gm["c_A_incorreto_B_correto"],
                "p_bilateral_exato": full_mc_ds_gm["p_valor_exato_bilateral"],
                "bootstrap_delta_Precision_ic95": [full_bs_ds_gm["diffs_summary"]["precision"]["ic95_lo"],
                                                     full_bs_ds_gm["diffs_summary"]["precision"]["ic95_hi"]],
                "bootstrap_delta_Recall_ic95": [full_bs_ds_gm["diffs_summary"]["recall"]["ic95_lo"],
                                                  full_bs_ds_gm["diffs_summary"]["recall"]["ic95_hi"]],
                "bootstrap_delta_F1_ic95": [full_bs_ds_gm["diffs_summary"]["f1"]["ic95_lo"],
                                              full_bs_ds_gm["diffs_summary"]["f1"]["ic95_hi"]],
            },
            "UNSEEN": {
                "n": mcnemar_results["DeepSeek_Geral_x_Gemini_Ontologia"]["n_eligivel"],
                "n_discordante": mcnemar_results["DeepSeek_Geral_x_Gemini_Ontologia"]["n_discordante"],
                "b": mcnemar_results["DeepSeek_Geral_x_Gemini_Ontologia"]["b_primeiro_correto_segundo_incorreto"],
                "c": mcnemar_results["DeepSeek_Geral_x_Gemini_Ontologia"]["c_primeiro_incorreto_segundo_correto"],
                "p_bilateral_exato": mcnemar_results["DeepSeek_Geral_x_Gemini_Ontologia"]["p_bilateral_exato"],
                "bootstrap_delta_Precision_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_Precision"]["ci95_low"],
                                                     bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_Precision"]["ci95_high"]],
                "bootstrap_delta_Recall_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_Recall"]["ci95_low"],
                                                  bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_Recall"]["ci95_high"]],
                "bootstrap_delta_F1_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_F1"]["ci95_low"],
                                              bootstrap_results["DeepSeek_Geral_x_Gemini_Ontologia"]["bootstrap_delta_F1"]["ci95_high"]],
            },
        },
        "DeepSeek_Geral_x_Gemma_Ontologia": {
            "FULL": {
                "n": full_mcnemar["n_tematico"],
                "n_discordante": full_mc_ds_gemma["n_discordante"],
                "b": full_mc_ds_gemma["b_A_correto_B_incorreto"],
                "c": full_mc_ds_gemma["c_A_incorreto_B_correto"],
                "p_bilateral_exato": full_mc_ds_gemma["p_valor_exato_bilateral"],
                "bootstrap_delta_Precision_ic95": [full_bs_ds_gemma["diffs_summary"]["precision"]["ic95_lo"],
                                                     full_bs_ds_gemma["diffs_summary"]["precision"]["ic95_hi"]],
                "bootstrap_delta_Recall_ic95": [full_bs_ds_gemma["diffs_summary"]["recall"]["ic95_lo"],
                                                  full_bs_ds_gemma["diffs_summary"]["recall"]["ic95_hi"]],
                "bootstrap_delta_F1_ic95": [full_bs_ds_gemma["diffs_summary"]["f1"]["ic95_lo"],
                                              full_bs_ds_gemma["diffs_summary"]["f1"]["ic95_hi"]],
            },
            "UNSEEN": {
                "n": mcnemar_results["DeepSeek_Geral_x_Gemma_Ontologia"]["n_eligivel"],
                "n_discordante": mcnemar_results["DeepSeek_Geral_x_Gemma_Ontologia"]["n_discordante"],
                "b": mcnemar_results["DeepSeek_Geral_x_Gemma_Ontologia"]["b_primeiro_correto_segundo_incorreto"],
                "c": mcnemar_results["DeepSeek_Geral_x_Gemma_Ontologia"]["c_primeiro_incorreto_segundo_correto"],
                "p_bilateral_exato": mcnemar_results["DeepSeek_Geral_x_Gemma_Ontologia"]["p_bilateral_exato"],
                "bootstrap_delta_Precision_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_Precision"]["ci95_low"],
                                                     bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_Precision"]["ci95_high"]],
                "bootstrap_delta_Recall_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_Recall"]["ci95_low"],
                                                  bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_Recall"]["ci95_high"]],
                "bootstrap_delta_F1_ic95": [bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_F1"]["ci95_low"],
                                              bootstrap_results["DeepSeek_Geral_x_Gemma_Ontologia"]["bootstrap_delta_F1"]["ci95_high"]],
            },
        },
    }

    with open(OUT_DIR / "E_comparacao_inferencial_full_x_unseen.json", "w", encoding="utf-8") as f:
        json.dump(comparacao_full_unseen, f, ensure_ascii=False, indent=2)

    report["E_comparacao_full_unseen"] = comparacao_full_unseen

    with open(OUT_DIR / "resumo_rodada6.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ------------------------- impressao no console -------------------------
    print("=== B) Divergencias intrafamilia DeepSeek (tematicas, UNSEEN_194) ===")
    print(json.dumps(report["B_deepseek_divergencias"], ensure_ascii=False, indent=2))
    print()
    print("=== C) McNemar (UNSEEN_194) ===")
    print(json.dumps(mcnemar_results, ensure_ascii=False, indent=2))
    print()
    print("=== D) Bootstrap (UNSEEN_194) ===")
    print(json.dumps(bootstrap_results, ensure_ascii=False, indent=2))
    print()
    print("=== E) FULL x UNSEEN (inferencia) ===")
    print(json.dumps(comparacao_full_unseen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
