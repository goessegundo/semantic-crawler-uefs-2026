# -*- coding: utf-8 -*-
"""
Rodada 2: decomposicao dos denominadores, analise de Pareto,
cenario de viabilidade operacional (cobertura processable=100%) e
comparacao pareada descritiva (concordancia/discordancia).

Depende dos artefatos da Rodada 1 (run_metrics_conteudo.py) e do mesmo
gold_final_pool_408.csv / snapshot_index.jsonl / manifest.json.
Nao modifica nenhum artefato de origem. NAO executa testes estatisticos
formais (McNemar, significancia) nem F1_end_to_end nem score composto.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_metrics_conteudo as R  # reaproveita loaders/validacoes da Rodada 1

N_TOTAL = 408
N_PROCESSABLE = 313
N_BASELINE = 95


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1) Decomposicao dos denominadores
# ---------------------------------------------------------------------------

def denominator_decomposition(gold, snap, approaches):
    gold_dist = Counter(gold.values())
    baseline_urls = [u for u, s in snap.items() if not s["processable"]]
    proc_urls = [u for u, s in snap.items() if s["processable"]]

    gold_in_baseline = Counter(gold[u] for u in baseline_urls)
    gold_in_proc = Counter(gold[u] for u in proc_urls)

    n_gold_valid = gold_dist["ACCEPT"] + gold_dist["REJECT"]
    n_gold_valid_baseline = gold_in_baseline["ACCEPT"] + gold_in_baseline["REJECT"]
    n_gold_valid_proc = gold_in_proc["ACCEPT"] + gold_in_proc["REJECT"]

    rows = [
        {"etapa": "1. Total do pool", "n": N_TOTAL,
         "detalhe": "408 URLs/paginas do experimento_04_pool_content_snapshot_sem_min_chars"},
        {"etapa": "   gold ACCEPT", "n": gold_dist["ACCEPT"], "detalhe": ""},
        {"etapa": "   gold REJECT", "n": gold_dist["REJECT"], "detalhe": ""},
        {"etapa": "   gold PENDENTE", "n": gold_dist["PENDENTE"], "detalhe": "excluido das metricas tematicas"},
        {"etapa": "2. gold tematico valido (ACCEPT+REJECT)", "n": n_gold_valid, "detalhe": "129+180=309"},
        {"etapa": "   desses: processable=false (baseline, nunca chegam ao classificador)",
         "n": n_gold_valid_baseline,
         "detalhe": f"ACCEPT={gold_in_baseline['ACCEPT']} REJECT={gold_in_baseline['REJECT']} (perdidos por indisponibilidade de entrada, nao por falha do classificador)"},
        {"etapa": "   desses: processable=true (potencialmente decidiveis)",
         "n": n_gold_valid_proc,
         "detalhe": f"ACCEPT={gold_in_proc['ACCEPT']} REJECT={gold_in_proc['REJECT']} -> este e o n_eleg=274 das 10 abordagens com cobertura 100%"},
        {"etapa": "3. n_eligible efetivo por abordagem", "n": None,
         "detalhe": "274 para as 10 abordagens sem PENDENTE do classificador; 274 - timeouts_com_gold_valido para as 3 Gemma"},
    ]

    # decomposicao do PROPRIO 95 processable=false (todas as 3 categorias de gold)
    baseline_rows = [
        {"etapa": "95 processable=false, por gold", "n": None, "detalhe": ""},
        {"etapa": "   processable=false & gold ACCEPT", "n": gold_in_baseline["ACCEPT"], "detalhe": ""},
        {"etapa": "   processable=false & gold REJECT", "n": gold_in_baseline["REJECT"], "detalhe": ""},
        {"etapa": "   processable=false & gold PENDENTE", "n": gold_in_baseline["PENDENTE"], "detalhe": ""},
        {"etapa": "   soma", "n": sum(gold_in_baseline.values()), "detalhe": "deve ser 95"},
    ]

    proc_rows = [
        {"etapa": "313 processable=true, por gold", "n": None, "detalhe": ""},
        {"etapa": "   processable=true & gold ACCEPT", "n": gold_in_proc["ACCEPT"], "detalhe": ""},
        {"etapa": "   processable=true & gold REJECT", "n": gold_in_proc["REJECT"], "detalhe": ""},
        {"etapa": "   processable=true & gold PENDENTE", "n": gold_in_proc["PENDENTE"], "detalhe": "excluido mesmo com entrada disponivel"},
        {"etapa": "   soma", "n": sum(gold_in_proc.values()), "detalhe": "deve ser 313"},
    ]

    all_rows = rows + baseline_rows + proc_rows

    with open(BASE / "denominator_decomposition.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["etapa", "n", "detalhe"])
        w.writeheader()
        w.writerows(all_rows)

    # ---- reducao adicional do Gemma: dos 274, quantos timeout, por gold ----
    gemma_names = [n for n in approaches if "ollama" in n]
    gemma_rows = []
    for name in gemma_names:
        decisions = R.load_decisions(approaches[name]["decisions_csv"])
        timeouts_in_274 = []
        for u, s in snap.items():
            if not s["processable"] or gold[u] not in ("ACCEPT", "REJECT"):
                continue
            row = decisions.get(u)
            if row["decision"] == "" and row.get("post_reason") == "llm_timeout":
                timeouts_in_274.append(u)
        dist = Counter(gold[u] for u in timeouts_in_274)

        # timeouts totais (incluindo os que caem sobre gold PENDENTE, para conferencia)
        all_timeouts = [u for u, r in decisions.items()
                         if r["decision"] == "" and r.get("post_reason") == "llm_timeout"]
        dist_all = Counter(gold[u] for u in all_timeouts)

        gemma_rows.append({
            "abordagem": name,
            "n_potencialmente_elegivel_274": 274,
            "timeouts_dentro_dos_274": len(timeouts_in_274),
            "timeouts_gold_ACCEPT": dist["ACCEPT"],
            "timeouts_gold_REJECT": dist["REJECT"],
            "n_eligible_final": 274 - len(timeouts_in_274),
            "timeouts_totais_todas_categorias_gold": len(all_timeouts),
            "timeouts_totais_gold_PENDENTE": dist_all["PENDENTE"],
            "obs": ("nenhum timeout recaiu sobre gold PENDENTE"
                    if dist_all["PENDENTE"] == 0 else
                    f"{dist_all['PENDENTE']} timeouts recairam sobre gold PENDENTE (fora dos 274)"),
        })

    with open(BASE / "gemma_timeout_reduction.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(gemma_rows[0].keys()))
        w.writeheader()
        w.writerows(gemma_rows)

    section("1) DECOMPOSICAO DOS DENOMINADORES (408 -> 309 -> 274)")
    print(f"408 total")
    print(f"  gold ACCEPT={gold_dist['ACCEPT']}  REJECT={gold_dist['REJECT']}  PENDENTE={gold_dist['PENDENTE']}")
    print(f"-> 309 com gold tematico valido (ACCEPT+REJECT)")
    print(f"     processable=false (perdidos por entrada indisponivel): {n_gold_valid_baseline} "
          f"(ACCEPT={gold_in_baseline['ACCEPT']}, REJECT={gold_in_baseline['REJECT']})")
    print(f"     processable=true (potencialmente decidiveis): {n_gold_valid_proc} "
          f"(ACCEPT={gold_in_proc['ACCEPT']}, REJECT={gold_in_proc['REJECT']})")
    print(f"-> 274 = n_eligible das 10 abordagens com cobertura processable 100%")
    print()
    print("95 processable=false por gold:", dict(gold_in_baseline))
    print("313 processable=true por gold:", dict(gold_in_proc))
    print()
    print("Reducao adicional por timeout (Gemma), dentro dos 274 potencialmente elegiveis:")
    for r in gemma_rows:
        print(f"  {r['abordagem']:55s} timeouts={r['timeouts_dentro_dos_274']:3d} "
              f"(ACCEPT={r['timeouts_gold_ACCEPT']}, REJECT={r['timeouts_gold_REJECT']}) "
              f"-> n_eligible_final={r['n_eligible_final']}  | {r['obs']}")

    return {
        "gold_dist": gold_dist,
        "gold_in_baseline": gold_in_baseline,
        "gold_in_proc": gold_in_proc,
        "gemma_rows": gemma_rows,
    }


# ---------------------------------------------------------------------------
# 2) Pareto
# ---------------------------------------------------------------------------

def pareto_analysis(integrated_rows):
    """
    Analise multidimensional OPERACIONAL (nao uma comparacao de qualidade em
    condicoes estritamente identicas: ver nota sobre denominadores abaixo).

    Dimensoes: BalancedAccuracy (maior melhor; calculada sobre n_eligible
    proprio de cada abordagem -- 274 para as 10 sem PENDENTE do classificador,
    227/226/231 para as 3 variantes Gemma), coverage_processable (maior
    melhor), tempo_medio_todas_tentativas_ms (menor melhor),
    api_monetary_cost_observed (menor melhor).

    api_monetary_cost_observed = custo de API efetivamente cobrado e
    registrado nos artefatos (llm_calls_*.jsonl / post_cost). Para
    Ontologia, Embeddings e Ollama/Gemma esse valor e 0 porque nao ha
    cobranca de API (processamento local) -- NAO significa custo
    computacional total igual a zero. Custos de processamento local,
    infraestrutura e energia nao foram mensurados monetariamente nestes
    artefatos; isso e reportado como limitacao, nao como equivalencia de
    custo. O tempo computacional (tempo_medio_todas_tentativas_ms) e a
    dimensao que efetivamente captura o custo operacional dessas abordagens
    e continua sendo analisado separadamente, com valores muito distintos
    entre Ontologia/Embedding (dezenas de ms) e Ollama/Gemma (~150-240 mil ms).

    A dominado por B se B.BA>=A.BA and B.cov>=A.cov and B.time<=A.time and
    B.api_cost<=A.api_cost, com pelo menos uma desigualdade estrita.
    """
    data = []
    for r in integrated_rows:
        cost = r["custo_total"]
        cost = float(cost) if cost not in ("", None) else 0.0
        data.append({
            "abordagem": r["abordagem"],
            "BA": float(r["BalancedAccuracy"]),
            "n_eligible": int(r["n_eligible_tematico"]),
            "cov": float(r["coverage_processable"]),
            "time": float(r["tempo_medio_todas_tentativas_ms"]),
            "cost": cost,
        })

    dominance = {d["abordagem"]: [] for d in data}
    for a in data:
        for b in data:
            if a["abordagem"] == b["abordagem"]:
                continue
            ge = (b["BA"] >= a["BA"] and b["cov"] >= a["cov"]
                  and b["time"] <= a["time"] and b["cost"] <= a["cost"])
            strict = (b["BA"] > a["BA"] or b["cov"] > a["cov"]
                      or b["time"] < a["time"] or b["cost"] < a["cost"])
            if ge and strict:
                dominance[a["abordagem"]].append(b["abordagem"])

    rows = []
    for d in data:
        dominators = [x for x in dominance[d["abordagem"]] if x != d["abordagem"]]
        rows.append({
            "abordagem": d["abordagem"],
            "n_eligible_tematico": d["n_eligible"],
            "BalancedAccuracy": round(d["BA"], 4),
            "coverage_processable": round(d["cov"], 4),
            "tempo_medio_todas_tentativas_ms": round(d["time"], 1),
            "api_monetary_cost_observed": round(d["cost"], 6),
            "dominado": bool(dominators),
            "dominado_por": "; ".join(dominators) if dominators else "",
            "status": "DOMINADA" if dominators else "NAO-DOMINADA (fronteira de Pareto)",
        })

    rows.sort(key=lambda r: (r["dominado"], -r["BalancedAccuracy"]))

    with open(BASE / "pareto_dominance.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    section("2) ANALISE MULTIDIMENSIONAL OPERACIONAL (Pareto) -- BalancedAccuracy, "
             "coverage_processable, tempo_medio_todas_tentativas_ms, api_monetary_cost_observed")
    print("AVISO: BalancedAccuracy nao e calculada sobre o mesmo n_eligible em todas as linhas.")
    print("  10 abordagens (sem PENDENTE do classificador): n_eligible=274 (mesmo conjunto).")
    print("  Gemma Scholar: n_eligible=227 | Gemma Geral: n_eligible=226 | Gemma Ontologia: n_eligible=231")
    print("  -> BA do Gemma e desempenho CONDICIONAL sobre subconjunto proprio, reduzido por timeout.")
    print("  Esta tabela e uma analise multidimensional operacional, nao uma comparacao de qualidade")
    print("  tematica estritamente sobre o mesmo conjunto de itens para todas as 13 linhas.")
    print()
    print("api_monetary_cost_observed=0 (Ontologia/Embedding/Ollama) significa APENAS ausencia de")
    print("cobranca de API observada nos artefatos -- NAO equivale a custo computacional total zero")
    print("(processamento local/infraestrutura/energia nao mensurados monetariamente; ver tempo).")
    print("Criterio: A dominada por B se B tem BA>=, coverage>=, tempo<=, api_cost<= que A, "
          "com pelo menos uma desigualdade estrita (e B != A).")
    for r in rows:
        print(f"  {r['abordagem']:55s} n_eleg={r['n_eligible_tematico']:3d}  {r['status']:32s} "
              + (f"dominada por: {r['dominado_por']}" if r["dominado"] else ""))

    return rows


# ---------------------------------------------------------------------------
# 3) Cenario de viabilidade operacional (cobertura processable = 100%)
# ---------------------------------------------------------------------------

def operational_viability_scenario(integrated_rows):
    full_cov = [r for r in integrated_rows if float(r["coverage_processable"]) == 1.0]
    gemma = [r for r in integrated_rows if r not in full_cov]

    with open(BASE / "operational_viability_full_coverage.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(full_cov[0].keys()))
        w.writeheader()
        w.writerows(full_cov)

    section("3) CENARIO DE VIABILIDADE OPERACIONAL "
             "(abordagens com coverage_processable = 313/313 = 100%)")
    print(f"{len(full_cov)} abordagens com cobertura processavel integral "
          f"(Ontologia, Embedding x3, Gemini x3, DeepSeek x3):")
    for r in sorted(full_cov, key=lambda r: -float(r["BalancedAccuracy"])):
        print(f"  {r['abordagem']:45s} BA={r['BalancedAccuracy']}  F1={r['F1']}  "
              f"MCC={r['MCC']}  custo_total={r['custo_total']}")
    print()
    print(f"Registrado para as {len(gemma)} variantes Gemma (nao excluidas da analise principal, "
          f"apenas fora deste subconjunto de cobertura integral):")
    for r in gemma:
        print(f"  {r['abordagem']:55s} coverage_processable={r['coverage_processable']} "
              f"pending_rate={r['classifier_pending_rate']} timeout_rate={r['timeout_rate']} "
              f"Specificity: ver thematic_metrics.csv")

    return full_cov, gemma


# ---------------------------------------------------------------------------
# 4) Comparacao pareada descritiva
# ---------------------------------------------------------------------------

def eligible_correctness(decisions, gold, snap):
    """
    Retorna dict url -> 'correct' | 'incorrect' | None, apenas para
    url com gold in {ACCEPT,REJECT} e decisao in {ACCEPT,REJECT}.
    Restrito implicitamente a processable=true (decisao so existe se atendido).
    """
    out = {}
    for u, g in gold.items():
        if g not in ("ACCEPT", "REJECT"):
            continue
        row = decisions.get(u)
        pred = row["decision"] if row else ""
        if pred not in ("ACCEPT", "REJECT"):
            continue
        out[u] = "correct" if pred == g else "incorrect"
    return out


def pairwise_compare(name_a, dec_a, name_b, dec_b, gold, snap):
    corr_a = eligible_correctness(dec_a, gold, snap)
    corr_b = eligible_correctness(dec_b, gold, snap)
    common = sorted(set(corr_a) & set(corr_b))

    both_correct = both_incorrect = a_only = b_only = 0
    for u in common:
        ca, cb = corr_a[u], corr_b[u]
        if ca == "correct" and cb == "correct":
            both_correct += 1
        elif ca == "incorrect" and cb == "incorrect":
            both_incorrect += 1
        elif ca == "correct" and cb == "incorrect":
            a_only += 1
        elif ca == "incorrect" and cb == "correct":
            b_only += 1

    return {
        "abordagem_A": name_a,
        "abordagem_B": name_b,
        "n_comuns_elegiveis": len(common),
        "ambos_corretos": both_correct,
        "A_correto_B_incorreto": a_only,
        "A_incorreto_B_correto": b_only,
        "ambos_incorretos": both_incorrect,
        "discordancias_totais": a_only + b_only,
    }


def paired_discordance(gold, snap, approaches):
    decisions_cache = {name: R.load_decisions(info["decisions_csv"])
                        for name, info in approaches.items()}

    # identifica "melhor" de cada familia por BalancedAccuracy (a partir do
    # arquivo ja calculado na Rodada 1 - apenas para escolher os pares a
    # comparar, sem introduzir nenhuma metrica nova)
    tm = {r["abordagem"]: r for r in
          csv.DictReader(open(BASE / "thematic_metrics.csv", encoding="utf-8-sig"))}

    def best_of(prefix):
        cands = [n for n in approaches if n.startswith(prefix)]
        return max(cands, key=lambda n: float(tm[n]["BalancedAccuracy"]))

    best_deepseek = best_of("llm_deepseek")
    best_gemini = best_of("llm_gemini")
    best_emb = best_of("emb_representativo")
    onto = "onto"

    pairs_between_families = [
        (best_deepseek, best_gemini, "melhor DeepSeek x melhor Gemini"),
        (best_deepseek if float(tm[best_deepseek]["BalancedAccuracy"]) >= float(tm[best_gemini]["BalancedAccuracy"]) else best_gemini,
         best_emb, "melhor LLM x melhor Embedding"),
        (best_deepseek if float(tm[best_deepseek]["BalancedAccuracy"]) >= float(tm[best_gemini]["BalancedAccuracy"]) else best_gemini,
         onto, "melhor LLM x Ontologia"),
    ]

    within_family_prefixes = {
        "DeepSeek": [n for n in approaches if n.startswith("llm_deepseek")],
        "Gemini": [n for n in approaches if n.startswith("llm_gemini")],
        "Embedding": [n for n in approaches if n.startswith("emb_representativo")],
        "Ollama_gemma2": [n for n in approaches if n.startswith("llm_ollama")],
    }

    rows = []
    labels = []
    for a, b, label in pairs_between_families:
        r = pairwise_compare(a, decisions_cache[a], b, decisions_cache[b], gold, snap)
        r["grupo"] = "entre_familias"
        r["rotulo"] = label
        rows.append(r)
        labels.append((label, a, b))

    for fam, names in within_family_prefixes.items():
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                r = pairwise_compare(a, decisions_cache[a], b, decisions_cache[b], gold, snap)
                r["grupo"] = f"dentro_familia_{fam}"
                r["rotulo"] = f"{fam}: {a} x {b}"
                rows.append(r)

    with open(BASE / "pairwise_discordance.csv", "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["grupo", "rotulo", "abordagem_A", "abordagem_B", "n_comuns_elegiveis",
                      "ambos_corretos", "A_correto_B_incorreto", "A_incorreto_B_correto",
                      "ambos_incorretos", "discordancias_totais"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    section("4) COMPARACAO PAREADA DESCRITIVA (concordancia/discordancia, sem teste estatistico)")
    print(f"Melhor DeepSeek (por BA): {best_deepseek}")
    print(f"Melhor Gemini   (por BA): {best_gemini}")
    print(f"Melhor Embedding(por BA): {best_emb}")
    print()
    for r in rows:
        print(f"[{r['grupo']:25s}] {r['rotulo']}")
        print(f"    n_comum={r['n_comuns_elegiveis']}  ambos_corretos={r['ambos_corretos']}  "
              f"A_so={r['A_correto_B_incorreto']}  B_so={r['A_incorreto_B_correto']}  "
              f"ambos_incorretos={r['ambos_incorretos']}  discordancias={r['discordancias_totais']}")

    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    gold = R.load_gold()
    snap = R.load_snapshot_index()
    approaches = R.load_manifest()

    integrated_rows = list(csv.DictReader(
        open(BASE / "integrated_multidimensional.csv", encoding="utf-8-sig")))

    denom = denominator_decomposition(gold, snap, approaches)
    pareto_rows = pareto_analysis(integrated_rows)
    full_cov, gemma_rows = operational_viability_scenario(integrated_rows)
    pair_rows = paired_discordance(gold, snap, approaches)

    section("ARQUIVOS GERADOS")
    for fname in ["denominator_decomposition.csv", "gemma_timeout_reduction.csv",
                  "pareto_dominance.csv", "operational_viability_full_coverage.csv",
                  "pairwise_discordance.csv"]:
        print(" -", BASE / fname)


if __name__ == "__main__":
    main()
