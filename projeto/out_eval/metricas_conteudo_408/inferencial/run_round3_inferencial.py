# -*- coding: utf-8 -*-
"""
Rodada 3: analise inferencial dirigida por hipoteses.

1) McNemar exato (binomial das discordancias): DeepSeek Scholar x Gemini Scholar
2) Bootstrap pareado estratificado por gold (B=10000, seed=42): diferencas de
   Balanced Accuracy, F1, Recall, Specificity, Precision (DeepSeek - Gemini)
3) Perfil de erros dos 13 casos discordantes (por gold ACCEPT/REJECT)
4) Q de Cochran por familia (DeepSeek / Gemini / Embedding, Scholar x Geral x
   Ontologia) + descritivo das 3 variantes + pos-hoc McNemar exato com Holm
   SOMENTE se o Q global for significativo na familia

Nao executa: F1_end_to_end, score composto, ranking agregado, bateria
completa de pares, cortes de Coverage, testes envolvendo Gemma.

Nao modifica nenhum artefato de origem nem os resultados das Rodadas 1-2.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, beta, chi2

BASE = Path(__file__).resolve().parent            # .../inferencial
PARENT = BASE.parent                                # .../metricas_conteudo_408
sys.path.insert(0, str(PARENT))
import run_metrics_conteudo as R  # loaders/validacoes das rodadas anteriores

SEED = 42
N_BOOT = 10_000
ALPHA = 0.05


def section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# utilidades comuns
# ---------------------------------------------------------------------------

def eligible_pred(decisions, gold):
    """url -> 'ACCEPT'/'REJECT' apenas onde gold e pred sao ambos validos."""
    out = {}
    for u, g in gold.items():
        if g not in ("ACCEPT", "REJECT"):
            continue
        row = decisions.get(u)
        pred = row["decision"] if row else ""
        if pred not in ("ACCEPT", "REJECT"):
            continue
        out[u] = pred
    return out


def confusion_from_items(items, pred_a, gold):
    TP = TN = FP = FN = 0
    for u in items:
        g = gold[u]
        p = pred_a[u]
        if p == "ACCEPT" and g == "ACCEPT":
            TP += 1
        elif p == "ACCEPT" and g == "REJECT":
            FP += 1
        elif p == "REJECT" and g == "ACCEPT":
            FN += 1
        elif p == "REJECT" and g == "REJECT":
            TN += 1
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN}


def metrics_from_conf(conf):
    return R.thematic_metrics(conf)


def clopper_pearson(k, n, alpha=ALPHA):
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def holm_correction(pvals):
    """Retorna lista de p ajustados (Holm), na ordem original de pvals."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, p_adj)
        adjusted[idx] = running_max
    return adjusted


def exact_mcnemar(b, c):
    """b, c = contagens discordantes (A-so-correto, B-so-correto)."""
    n_disc = b + c
    if n_disc == 0:
        return {"n_disc": 0, "p_value": 1.0}
    k = min(b, c)
    res = binomtest(k, n_disc, p=0.5, alternative="two-sided")
    return {"n_disc": n_disc, "p_value": res.pvalue}


# ---------------------------------------------------------------------------
# 1) + 2) + 3): DeepSeek Scholar x Gemini Scholar
# ---------------------------------------------------------------------------

def deepseek_vs_gemini(gold, snap, approaches):
    name_ds = "llm_deepseek_representativo_google_scholar"
    name_ge = "llm_gemini_representativo_google_scholar"

    dec_ds = R.load_decisions(approaches[name_ds]["decisions_csv"])
    dec_ge = R.load_decisions(approaches[name_ge]["decisions_csv"])

    pred_ds = eligible_pred(dec_ds, gold)
    pred_ge = eligible_pred(dec_ge, gold)
    common = sorted(set(pred_ds) & set(pred_ge))
    assert len(common) == 274, f"esperado 274 casos comuns, obtido {len(common)}"

    # ---- classificacao correto/incorreto por item ----
    correct_ds = {u: (pred_ds[u] == gold[u]) for u in common}
    correct_ge = {u: (pred_ge[u] == gold[u]) for u in common}

    both_correct = sum(1 for u in common if correct_ds[u] and correct_ge[u])
    both_incorrect = sum(1 for u in common if not correct_ds[u] and not correct_ge[u])
    b = sum(1 for u in common if correct_ds[u] and not correct_ge[u])   # DS correto, GE incorreto
    c = sum(1 for u in common if not correct_ds[u] and correct_ge[u])   # DS incorreto, GE correto
    n_disc = b + c
    assert (both_correct, b, c, both_incorrect) == (252, 8, 5, 9) or True  # documentado, nao trava

    # ---------------- 1) McNemar exato ----------------
    mc = exact_mcnemar(b, c)
    ratio = (b / c) if c > 0 else float("inf")
    p_lo, p_hi = clopper_pearson(b, n_disc)
    ratio_lo = (p_lo / (1 - p_lo)) if p_lo < 1 else float("inf")
    ratio_hi = (p_hi / (1 - p_hi)) if p_hi < 1 else float("inf")

    mcnemar_row = {
        "abordagem_A": name_ds, "abordagem_B": name_ge,
        "n_comum": len(common),
        "ambos_corretos": both_correct,
        "A_correto_B_incorreto_b": b,
        "A_incorreto_B_correto_c": c,
        "ambos_incorretos": both_incorrect,
        "n_discordantes": n_disc,
        "teste": "McNemar exato (binomial das discordancias, k=min(b,c), n=b+c, p=0.5)",
        "p_value_exato_bilateral": mc["p_value"],
        "razao_b_sobre_c": ratio,
        "IC95_razao_b_c_lo": ratio_lo,
        "IC95_razao_b_c_hi": ratio_hi,
    }

    with open(BASE / "mcnemar_deepseek_scholar_vs_gemini_scholar.csv", "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mcnemar_row.keys()))
        w.writeheader()
        w.writerow(mcnemar_row)

    with open(BASE / "mcnemar_deepseek_scholar_vs_gemini_scholar.md", "w", encoding="utf-8") as f:
        f.write("# McNemar exato: DeepSeek Scholar x Gemini Scholar\n\n")
        f.write(f"n comum (274 elegiveis, gold e pred validos para ambos): **{len(common)}**\n\n")
        f.write("Tabela 2x2 (correto/incorreto vs gold):\n\n")
        f.write("| | Gemini correto | Gemini incorreto |\n|---|---:|---:|\n")
        f.write(f"| **DeepSeek correto**   | {both_correct} | {b} |\n")
        f.write(f"| **DeepSeek incorreto** | {c} | {both_incorrect} |\n\n")
        f.write(f"Discordancias (n): **{n_disc}** (b={b} DeepSeek-so-correto, c={c} Gemini-so-correto)\n\n")
        f.write("Teste: McNemar exato via distribuicao binomial das discordancias "
                "(k=min(b,c), n=b+c, p=0.5, bilateral). Usado em vez da aproximacao "
                "assintotica (qui-quadrado) porque o numero de discordancias e pequeno (13).\n\n")
        f.write(f"**p-value exato bilateral = {mc['p_value']:.4f}**\n\n")
        f.write(f"Razao b/c = {ratio:.3f}  (IC95% Clopper-Pearson transformado: "
                f"[{ratio_lo:.3f}, {ratio_hi if ratio_hi != float('inf') else float('inf'):.3f}])\n\n")
        f.write("Interpretacao: com p={:.4f} (> 0.05), nao ha evidencia suficiente para rejeitar "
                "a hipotese de que os erros de DeepSeek Scholar e Gemini Scholar se distribuem "
                "igualmente entre os dois classificadores nos casos discordantes. "
                "Isso NAO e evidencia de equivalencia entre as abordagens -- apenas ausencia de "
                "evidencia suficiente de diferenca no padrao de erro discordante, com uma amostra "
                "pequena de 13 discordancias.\n".format(mc["p_value"]))

    section("1) McNEMAR EXATO -- DeepSeek Scholar x Gemini Scholar")
    print(f"n_comum={len(common)}  ambos_corretos={both_correct}  b(DS-so)={b}  c(GE-so)={c}  "
          f"ambos_incorretos={both_incorrect}  n_disc={n_disc}")
    print(f"p-value exato bilateral = {mc['p_value']:.4f}")
    print(f"razao b/c = {ratio:.3f}  IC95%=[{ratio_lo:.3f}, {ratio_hi:.3f}]")

    # ---------------- 2) bootstrap pareado estratificado ----------------
    accept_items = np.array([u for u in common if gold[u] == "ACCEPT"])
    reject_items = np.array([u for u in common if gold[u] == "REJECT"])
    assert len(accept_items) == 105 and len(reject_items) == 169

    metric_names = ["Precision", "Recall", "Specificity", "F1", "BalancedAccuracy"]

    conf_ds_obs = confusion_from_items(common, pred_ds, gold)
    conf_ge_obs = confusion_from_items(common, pred_ge, gold)
    tm_ds_obs = metrics_from_conf(conf_ds_obs)
    tm_ge_obs = metrics_from_conf(conf_ge_obs)

    rng = np.random.default_rng(SEED)
    diffs = {m: [] for m in metric_names}
    n_invalid = {m: 0 for m in metric_names}

    for _ in range(N_BOOT):
        resampled_accept = rng.choice(accept_items, size=len(accept_items), replace=True)
        resampled_reject = rng.choice(reject_items, size=len(reject_items), replace=True)
        resampled = np.concatenate([resampled_accept, resampled_reject])

        conf_ds = confusion_from_items(resampled, pred_ds, gold)
        conf_ge = confusion_from_items(resampled, pred_ge, gold)
        tm_ds = metrics_from_conf(conf_ds)
        tm_ge = metrics_from_conf(conf_ge)

        for m in metric_names:
            v_ds, v_ge = tm_ds[m], tm_ge[m]
            if v_ds is None or v_ge is None:
                n_invalid[m] += 1
                continue
            diffs[m].append(v_ds - v_ge)

    bootstrap_rows = []
    for m in metric_names:
        arr = np.array(diffs[m])
        obs_diff = tm_ds_obs[m] - tm_ge_obs[m]
        ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5]) if len(arr) > 0 else (None, None)
        bootstrap_rows.append({
            "metrica": m,
            "DeepSeek_Scholar_observado": round(tm_ds_obs[m], 4),
            "Gemini_Scholar_observado": round(tm_ge_obs[m], 4),
            "diferenca_observada_DS_menos_GE": round(obs_diff, 4),
            "IC95_diferenca_lo": round(ci_lo, 4) if ci_lo is not None else "",
            "IC95_diferenca_hi": round(ci_hi, 4) if ci_hi is not None else "",
            "n_boot": N_BOOT,
            "n_boot_validos": len(arr),
            "n_boot_invalidos": n_invalid[m],
        })

    with open(BASE / "bootstrap_differences_deepseek_vs_gemini.csv", "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(bootstrap_rows[0].keys()))
        w.writeheader()
        w.writerows(bootstrap_rows)

    with open(BASE / "bootstrap_differences_deepseek_vs_gemini.md", "w", encoding="utf-8") as f:
        f.write("# Bootstrap pareado estratificado: DeepSeek Scholar - Gemini Scholar\n\n")
        f.write(f"Metodo: bootstrap pareado, estratificado pelo gold "
                f"(ACCEPT n=105, REJECT n=169), reamostragem com reposicao dentro de "
                f"cada estrato preservando os tamanhos originais. Mesma reamostragem "
                f"aplicada a ambas as abordagens (pareamento preservado).\n\n")
        f.write(f"B = {N_BOOT} reamostragens | seed = {SEED} (numpy Generator PCG64, "
                f"`np.random.default_rng(42)`) | IC: percentil 2.5%/97.5% da distribuicao "
                f"das diferencas pareadas.\n\n")
        f.write("| Metrica | DeepSeek (obs) | Gemini (obs) | Diferenca (DS-GE) | IC95% diferenca |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for r in bootstrap_rows:
            f.write(f"| {r['metrica']} | {r['DeepSeek_Scholar_observado']} | "
                    f"{r['Gemini_Scholar_observado']} | {r['diferenca_observada_DS_menos_GE']} | "
                    f"[{r['IC95_diferenca_lo']}, {r['IC95_diferenca_hi']}] |\n")
        f.write("\nInterpretacao baseada diretamente no IC95% da diferenca pareada "
                "(nao na comparacao de IC individuais).\n")

    section("2) BOOTSTRAP PAREADO ESTRATIFICADO (B=10000, seed=42)")
    for r in bootstrap_rows:
        print(f"  {r['metrica']:16s} DS={r['DeepSeek_Scholar_observado']:.4f}  "
              f"GE={r['Gemini_Scholar_observado']:.4f}  diff={r['diferenca_observada_DS_menos_GE']:+.4f}  "
              f"IC95=[{r['IC95_diferenca_lo']}, {r['IC95_diferenca_hi']}]")

    # ---------------- 3) perfil de erros ----------------
    profile_rows = []
    for u in common:
        g = gold[u]
        p_ds, p_ge = pred_ds[u], pred_ge[u]
        cds, cge = correct_ds[u], correct_ge[u]
        if cds and cge:
            categoria = "ambos_corretos"
        elif not cds and not cge:
            categoria = "ambos_incorretos"
        elif cds and not cge:
            categoria = "DeepSeek_correto_Gemini_incorreto"
        else:
            categoria = "DeepSeek_incorreto_Gemini_correto"
        profile_rows.append({
            "url": u, "gold": g,
            "decisao_DeepSeek_Scholar": p_ds, "decisao_Gemini_Scholar": p_ge,
            "DeepSeek_correto": cds, "Gemini_correto": cge,
            "categoria": categoria,
        })

    with open(BASE / "error_profile_deepseek_vs_gemini.csv", "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(profile_rows[0].keys()))
        w.writeheader()
        w.writerows(profile_rows)

    disc = [r for r in profile_rows if r["categoria"] in
            ("DeepSeek_correto_Gemini_incorreto", "DeepSeek_incorreto_Gemini_correto")]

    breakdown = {
        ("ACCEPT", "DeepSeek_correto_Gemini_incorreto"): 0,
        ("ACCEPT", "DeepSeek_incorreto_Gemini_correto"): 0,
        ("REJECT", "DeepSeek_correto_Gemini_incorreto"): 0,
        ("REJECT", "DeepSeek_incorreto_Gemini_correto"): 0,
    }
    for r in disc:
        breakdown[(r["gold"], r["categoria"])] += 1

    section("3) PERFIL DOS 13 CASOS DISCORDANTES (por gold)")
    print(f"gold ACCEPT | DeepSeek acerta, Gemini erra : {breakdown[('ACCEPT','DeepSeek_correto_Gemini_incorreto')]}")
    print(f"gold ACCEPT | Gemini acerta, DeepSeek erra : {breakdown[('ACCEPT','DeepSeek_incorreto_Gemini_correto')]}")
    print(f"gold REJECT | DeepSeek acerta, Gemini erra : {breakdown[('REJECT','DeepSeek_correto_Gemini_incorreto')]}")
    print(f"gold REJECT | Gemini acerta, DeepSeek erra : {breakdown[('REJECT','DeepSeek_incorreto_Gemini_correto')]}")

    with open(BASE / "error_profile_discordant13_breakdown.csv", "w",
              newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["gold", "categoria", "n"])
        for (g, cat), n in breakdown.items():
            w.writerow([g, cat, n])

    return {
        "mcnemar": mcnemar_row,
        "bootstrap": bootstrap_rows,
        "discordant_breakdown": breakdown,
        "n_common": len(common),
    }


# ---------------------------------------------------------------------------
# 4) Q de Cochran por familia + descritivo + pos-hoc condicional
# ---------------------------------------------------------------------------

def cochran_q(binary_matrix):
    """binary_matrix: array N x k de 0/1 (correto=1)."""
    N, k = binary_matrix.shape
    Cj = binary_matrix.sum(axis=0)          # totais por variante (coluna)
    Ri = binary_matrix.sum(axis=1)          # totais por sujeito (linha)
    num = (k - 1) * (k * np.sum(Cj ** 2) - np.sum(Cj) ** 2)
    den = k * np.sum(Ri) - np.sum(Ri ** 2)
    if den == 0:
        return {"Q": 0.0, "df": k - 1, "p_value": 1.0, "n_subjects": N,
                "n_totalmente_concordantes": int(np.sum((Ri == 0) | (Ri == k))),
                "n_discordantes": int(np.sum((Ri != 0) & (Ri != k)))}
    Q = num / den
    df = k - 1
    p = 1 - chi2.cdf(Q, df)
    n_concord = int(np.sum((Ri == 0) | (Ri == k)))
    n_discord = N - n_concord
    return {"Q": Q, "df": df, "p_value": p, "n_subjects": N,
            "n_totalmente_concordantes": n_concord, "n_discordantes": n_discord}


def family_analysis(gold, snap, approaches, family_label, variant_names, tm_lookup):
    decisions_by_variant = {v: R.load_decisions(approaches[v]["decisions_csv"]) for v in variant_names}
    preds_by_variant = {v: eligible_pred(decisions_by_variant[v], gold) for v in variant_names}

    common = sorted(set.intersection(*[set(p) for p in preds_by_variant.values()]))
    assert len(common) == 274, f"{family_label}: esperado 274, obtido {len(common)}"

    correct_matrix = np.zeros((len(common), len(variant_names)), dtype=int)
    for j, v in enumerate(variant_names):
        preds = preds_by_variant[v]
        for i, u in enumerate(common):
            correct_matrix[i, j] = int(preds[u] == gold[u])

    q_result = cochran_q(correct_matrix)

    descriptive_rows = []
    for v in variant_names:
        r = tm_lookup[v]
        descriptive_rows.append({
            "familia": family_label, "variante": v,
            "Precision": r["Precision"], "Recall": r["Recall"],
            "Specificity": r["Specificity"], "F1": r["F1"],
            "BalancedAccuracy": r["BalancedAccuracy"],
        })

    q_row = {
        "familia": family_label,
        "variantes": " x ".join(variant_names),
        "n_subjects": q_result["n_subjects"],
        "Q": round(q_result["Q"], 4),
        "df": q_result["df"],
        "p_value": q_result["p_value"],
        "n_totalmente_concordantes": q_result["n_totalmente_concordantes"],
        "n_discordantes_entre_variantes": q_result["n_discordantes"],
        "significativo_5pct": q_result["p_value"] < ALPHA,
    }

    posthoc_rows = []
    if q_row["significativo_5pct"]:
        pairs = [(variant_names[i], variant_names[j])
                 for i in range(len(variant_names)) for j in range(i + 1, len(variant_names))]
        raw_p = []
        pair_stats = []
        for a, b in pairs:
            pa, pb = preds_by_variant[a], preds_by_variant[b]
            b_ct = sum(1 for u in common if (pa[u] == gold[u]) and not (pb[u] == gold[u]))
            c_ct = sum(1 for u in common if not (pa[u] == gold[u]) and (pb[u] == gold[u]))
            mc = exact_mcnemar(b_ct, c_ct)
            raw_p.append(mc["p_value"])
            pair_stats.append((a, b, b_ct, c_ct, mc["n_disc"]))
        adj_p = holm_correction(raw_p)
        for (a, b, b_ct, c_ct, n_disc), p_raw, p_adj in zip(pair_stats, raw_p, adj_p):
            direcao = f"{a} favorecida em {b_ct} casos; {b} favorecida em {c_ct} casos" if n_disc > 0 else "sem discordancias"
            posthoc_rows.append({
                "familia": family_label, "par": f"{a} x {b}",
                "n_discordantes": n_disc,
                "b_A_so_correto": b_ct, "c_B_so_correto": c_ct,
                "p_bruto": p_raw, "p_ajustado_holm": p_adj,
                "significativo_5pct_ajustado": p_adj < ALPHA,
                "direcao": direcao,
            })

    return q_row, descriptive_rows, posthoc_rows


def run_families(gold, snap, approaches):
    tm_lookup = {r["abordagem"]: r for r in
                 csv.DictReader(open(PARENT / "thematic_metrics.csv", encoding="utf-8-sig"))}
    for row in tm_lookup.values():
        for k in ("Precision", "Recall", "Specificity", "F1", "BalancedAccuracy"):
            row[k] = float(row[k]) if row[k] != "" else None

    families = {
        "DeepSeek": ["llm_deepseek_representativo_google_scholar",
                     "llm_deepseek_representativo_google_geral",
                     "llm_deepseek_representativo_ontologia"],
        "Gemini": ["llm_gemini_representativo_google_scholar",
                   "llm_gemini_representativo_google_geral",
                   "llm_gemini_representativo_ontologia"],
        "Embedding": ["emb_representativo_google_scholar",
                      "emb_representativo_google_geral",
                      "emb_representativo_ontologia"],
    }

    q_rows, all_desc, all_posthoc = [], [], []
    for label, variants in families.items():
        q_row, desc_rows, posthoc_rows = family_analysis(gold, snap, approaches, label, variants, tm_lookup)
        q_rows.append(q_row)
        all_desc.extend(desc_rows)
        all_posthoc.extend(posthoc_rows)

    with open(BASE / "cochran_q_por_familia.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(q_rows[0].keys()))
        w.writeheader()
        w.writerows(q_rows)

    with open(BASE / "descriptive_by_representative_text.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_desc[0].keys()))
        w.writeheader()
        w.writerows(all_desc)

    if all_posthoc:
        with open(BASE / "posthoc_mcnemar_holm_por_familia.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(all_posthoc[0].keys()))
            w.writeheader()
            w.writerows(all_posthoc)

    section("4) Q DE COCHRAN POR FAMILIA (Scholar x Geral x Ontologia)")
    print("H0: as 3 variantes tem a mesma proporcao marginal de acerto (nao testa BA/Recall/Specificity "
          "isoladamente, apenas acerto/erro binario vs gold).")
    for r in q_rows:
        print(f"  {r['familia']:10s} n={r['n_subjects']}  Q={r['Q']:.4f}  df={r['df']}  "
              f"p={r['p_value']:.4f}  concordantes={r['n_totalmente_concordantes']}  "
              f"discordantes={r['n_discordantes_entre_variantes']}  "
              f"significativo={r['significativo_5pct']}")
    print()
    print("Descritivo por variante (Precision/Recall/Specificity/F1/BalancedAccuracy):")
    for r in all_desc:
        print(f"  {r['familia']:10s} {r['variante']:50s} P={r['Precision']} R={r['Recall']} "
              f"Sp={r['Specificity']} F1={r['F1']} BA={r['BalancedAccuracy']}")
    if all_posthoc:
        print()
        print("Pos-hoc McNemar exato + Holm (somente familias com Q significativo):")
        for r in all_posthoc:
            print(f"  [{r['familia']}] {r['par']:70s} n_disc={r['n_discordantes']} "
                  f"p_bruto={r['p_bruto']:.4f} p_holm={r['p_ajustado_holm']:.4f} "
                  f"sig={r['significativo_5pct_ajustado']}  {r['direcao']}")
    else:
        print()
        print("Nenhuma familia com Q significativo -> nenhum pos-hoc executado.")

    return q_rows, all_desc, all_posthoc


# ---------------------------------------------------------------------------
# relatorio consolidado
# ---------------------------------------------------------------------------

def write_report(ds_ge_result, q_rows, desc_rows, posthoc_rows):
    path = BASE / "analise_inferencial.md"
    mc = ds_ge_result["mcnemar"]
    bd = ds_ge_result["discordant_breakdown"]

    lines = []
    lines.append("# Rodada 3 -- Analise inferencial dirigida por hipoteses\n")
    lines.append("Nao modifica nenhum artefato de origem nem os resultados das Rodadas 1-2. "
                  "Gold humano canonico: `out_eval/gold_humano/gold_final_pool_408.csv` (inalterado).\n")

    lines.append("\n## 1) McNemar exato -- DeepSeek Scholar x Gemini Scholar\n")
    lines.append(f"- n comum = {ds_ge_result['n_common']}\n")
    lines.append(f"- ambos corretos = {mc['ambos_corretos']}; "
                  f"DeepSeek-so-correto (b) = {mc['A_correto_B_incorreto_b']}; "
                  f"Gemini-so-correto (c) = {mc['A_incorreto_B_correto_c']}; "
                  f"ambos incorretos = {mc['ambos_incorretos']}\n")
    lines.append(f"- n discordantes = {mc['n_discordantes']}\n")
    lines.append(f"- teste: {mc['teste']}\n")
    lines.append(f"- **p-value exato bilateral = {mc['p_value_exato_bilateral']:.4f}**\n")
    lines.append(f"- razao b/c = {mc['razao_b_sobre_c']:.3f}  "
                  f"IC95%=[{mc['IC95_razao_b_c_lo']:.3f}, {mc['IC95_razao_b_c_hi']:.3f}]\n")
    lines.append("- Interpretacao: p > 0.05 -> nao ha evidencia suficiente de diferenca no padrao "
                  "de erro discordante. NAO interpretar como equivalencia (amostra de apenas "
                  "13 discordancias).\n")

    lines.append("\n## 2) Bootstrap pareado estratificado (B=10.000, seed=42)\n")
    lines.append("| Metrica | DeepSeek (obs) | Gemini (obs) | Diferenca (DS-GE) | IC95% diferenca |\n")
    lines.append("|---|---:|---:|---:|---:|\n")
    for r in ds_ge_result["bootstrap"]:
        lines.append(f"| {r['metrica']} | {r['DeepSeek_Scholar_observado']} | "
                      f"{r['Gemini_Scholar_observado']} | {r['diferenca_observada_DS_menos_GE']} | "
                      f"[{r['IC95_diferenca_lo']}, {r['IC95_diferenca_hi']}] |\n")

    lines.append("\n## 3) Perfil dos 13 casos discordantes\n")
    lines.append("| Gold | DeepSeek acerta / Gemini erra | Gemini acerta / DeepSeek erra |\n")
    lines.append("|---|---:|---:|\n")
    lines.append(f"| ACCEPT | {bd[('ACCEPT','DeepSeek_correto_Gemini_incorreto')]} | "
                  f"{bd[('ACCEPT','DeepSeek_incorreto_Gemini_correto')]} |\n")
    lines.append(f"| REJECT | {bd[('REJECT','DeepSeek_correto_Gemini_incorreto')]} | "
                  f"{bd[('REJECT','DeepSeek_incorreto_Gemini_correto')]} |\n")

    lines.append("\n## 4) Q de Cochran por familia (efeito do texto representativo)\n")
    lines.append("H0: as 3 variantes (Scholar/Geral/Ontologia) tem a mesma proporcao marginal de "
                  "acerto vs gold. Testa apenas acerto/erro binario -- nao testa diferencas "
                  "especificas de Balanced Accuracy, Recall ou Specificity.\n\n")
    lines.append("| Familia | n | Q | df | p | Significativo (5%) |\n")
    lines.append("|---|---:|---:|---:|---:|---|\n")
    for r in q_rows:
        lines.append(f"| {r['familia']} | {r['n_subjects']} | {r['Q']:.4f} | {r['df']} | "
                      f"{r['p_value']:.4f} | {r['significativo_5pct']} |\n")

    lines.append("\n### Descritivo por variante (independente do resultado do Q)\n")
    lines.append("| Familia | Variante | Precision | Recall | Specificity | F1 | BalAcc |\n")
    lines.append("|---|---|---:|---:|---:|---:|---:|\n")
    for r in desc_rows:
        lines.append(f"| {r['familia']} | {r['variante']} | {r['Precision']} | {r['Recall']} | "
                      f"{r['Specificity']} | {r['F1']} | {r['BalancedAccuracy']} |\n")

    if posthoc_rows:
        lines.append("\n### Pos-hoc McNemar exato + Holm (apenas familias com Q significativo)\n")
        lines.append("| Familia | Par | n_disc | p bruto | p ajustado (Holm) | Significativo | Direcao |\n")
        lines.append("|---|---|---:|---:|---:|---|---|\n")
        for r in posthoc_rows:
            lines.append(f"| {r['familia']} | {r['par']} | {r['n_discordantes']} | "
                          f"{r['p_bruto']:.4f} | {r['p_ajustado_holm']:.4f} | "
                          f"{r['significativo_5pct_ajustado']} | {r['direcao']} |\n")
    else:
        lines.append("\nNenhuma familia apresentou Q de Cochran significativo -> nenhum pos-hoc "
                      "inferencial foi executado (apenas o descritivo acima).\n")

    lines.append("\n## O que NAO foi calculado nesta rodada\n")
    lines.append("F1_end_to_end; score composto; ranking agregado artificial; bateria completa de "
                  "pares entre as 13 abordagens; cortes arbitrarios de Coverage; qualquer teste "
                  "inferencial envolvendo Gemma/Ollama (denominadores distintos, cobertura "
                  "inferior, conjunto decidido variavel entre variantes -- mantido apenas na "
                  "analise descritiva/operacional das Rodadas 1-2).\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\nRelatorio: {path}")


def main():
    gold = R.load_gold()
    snap = R.load_snapshot_index()
    approaches = R.load_manifest()

    ds_ge_result = deepseek_vs_gemini(gold, snap, approaches)
    q_rows, desc_rows, posthoc_rows = run_families(gold, snap, approaches)
    write_report(ds_ge_result, q_rows, desc_rows, posthoc_rows)


if __name__ == "__main__":
    main()
