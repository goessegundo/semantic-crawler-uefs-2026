"""
Rodada 2 -- Comparacao pareada (McNemar exato bilateral) dos principais
classificadores de URL, sobre as mesmas 309 URLs tematicas da Rodada 1.

SOMENTE LEITURA. Nao reexecuta classificadores, nao altera gold nem
experimento_04_pool_url. Le exclusivamente:
  - out_eval/gold_humano/gold_final_pool_408.csv
  - experimento_04_pool_url/<approach>/decisions_pool_url.csv

Gera, dentro desta pasta (out_eval/pool_url_metrics_r2/):
  - mcnemar_r2.csv        (tabela dos 5 testes)
  - mcnemar_r2.json        (mesmo conteudo + decomposicao por classe + Holm)
  - discordancias_deepseek_geral_x_gemini_ontologia.csv  (URLs discordantes, com gold)
  - discordancias_deepseek_geral_x_ollama_ontologia.csv  (URLs discordantes, com gold)

Nao calcula bootstrap, Pareto, HR/IR, nem qualquer nova metrica de qualidade.
"""
import csv
import json
from pathlib import Path
from scipy.stats import binom

ROOT = Path(r"<PROJECT_ROOT>")
GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
EXP_DIR = ROOT / "experimento_04_pool_url"
OUT_DIR = ROOT / "out_eval" / "pool_url_metrics_r2"

# ---------------------------------------------------------------------------
# 1. Gold + conjunto tematico (309), igual a Rodada 1
# ---------------------------------------------------------------------------
with GOLD_PATH.open(encoding="utf-8") as f:
    gold_rows = list(csv.DictReader(f))
assert len(gold_rows) == 408
gold_by_url = {r["url"].strip(): r["gold_final"].strip().upper() for r in gold_rows}
thematic_urls = sorted(u for u, g in gold_by_url.items() if g in ("ACCEPT", "REJECT"))
assert len(thematic_urls) == 309

# ---------------------------------------------------------------------------
# 2. Predicoes por abordagem (apenas as necessarias nesta rodada)
# ---------------------------------------------------------------------------
NEEDED = [
    "llm_deepseek_representativo_google_geral",
    "llm_deepseek_representativo_google_scholar",
    "llm_deepseek_representativo_ontologia",
    "llm_gemini_representativo_ontologia",
    "llm_ollama_gemma2_representativo_ontologia",
]

pred_by_approach = {}
for aid in NEEDED:
    csv_path = EXP_DIR / aid / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 408, f"{aid}: esperado 408, obtido {len(rows)}"
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    # confere que todas as 309 URLs tematicas tem predicao binaria (igual Rodada 1)
    for u in thematic_urls:
        assert by_url[u] in ("ACCEPT", "REJECT"), f"{aid}: predicao nao-binaria em {u}"
    pred_by_approach[aid] = by_url

def correct(aid, url):
    return pred_by_approach[aid][url] == gold_by_url[url]

# ---------------------------------------------------------------------------
# 3. McNemar exato bilateral
# ---------------------------------------------------------------------------
def mcnemar_exact(aid_a, aid_b, urls):
    """Retorna dict com a,b,c,d, n_discordante, p-valor exato bilateral,
    diferenca de acertos (acertos_A - acertos_B), lado da assimetria."""
    a = b = c = d = 0  # a=ambos corretos, b=A correto/B incorreto, c=A incorreto/B correto, d=ambos incorretos
    acertos_a = acertos_b = 0
    for u in urls:
        ca = correct(aid_a, u)
        cb = correct(aid_b, u)
        acertos_a += int(ca)
        acertos_b += int(cb)
        if ca and cb:
            a += 1
        elif ca and not cb:
            b += 1
        elif (not ca) and cb:
            c += 1
        else:
            d += 1
    n_disc = b + c
    if n_disc == 0:
        p_exact = 1.0
    else:
        k = min(b, c)
        p_exact = float(min(1.0, 2.0 * binom.cdf(k, n_disc, 0.5)))
    diff_acertos = acertos_a - acertos_b  # == b - c
    assert diff_acertos == (b - c)
    if b == c:
        favor = "empate (sem assimetria)"
    elif b > c:
        favor = aid_a
    else:
        favor = aid_b
    return {
        "A": aid_a, "B": aid_b,
        "ambos_corretos": a, "b_A_correto_B_incorreto": b, "c_A_incorreto_B_correto": c,
        "ambos_incorretos": d,
        "n_discordante": n_disc,
        "acertos_A": acertos_a, "acertos_B": acertos_b,
        "diff_absoluta_acertos": abs(diff_acertos),
        "p_valor_exato_bilateral": p_exact,
        "assimetria_favorece": favor,
    }

comparisons = [
    ("llm_deepseek_representativo_google_geral", "llm_deepseek_representativo_google_scholar", "deepseek_geral_x_deepseek_scholar"),
    ("llm_deepseek_representativo_google_geral", "llm_deepseek_representativo_ontologia", "deepseek_geral_x_deepseek_ontologia"),
    ("llm_deepseek_representativo_google_scholar", "llm_deepseek_representativo_ontologia", "deepseek_scholar_x_deepseek_ontologia"),
    ("llm_deepseek_representativo_google_geral", "llm_gemini_representativo_ontologia", "deepseek_geral_x_gemini_ontologia"),
    ("llm_deepseek_representativo_google_geral", "llm_ollama_gemma2_representativo_ontologia", "deepseek_geral_x_ollama_ontologia"),
]

results = []
for aid_a, aid_b, label in comparisons:
    r = mcnemar_exact(aid_a, aid_b, thematic_urls)
    r["label"] = label
    results.append(r)

# ---------------------------------------------------------------------------
# 4. Sensibilidade Holm (informativa, NAO usada para alterar resultados)
# ---------------------------------------------------------------------------
pvals = [(r["label"], r["p_valor_exato_bilateral"]) for r in results]
order = sorted(range(len(pvals)), key=lambda i: pvals[i][1])
m = len(pvals)
holm_sig = {}
holm_threshold_at_step = {}
propagate_reject = True
for rank, idx in enumerate(order):
    label, p = pvals[idx]
    alpha_adj = 0.05 / (m - rank)
    holm_threshold_at_step[label] = alpha_adj
    if propagate_reject and p < alpha_adj:
        holm_sig[label] = True
    else:
        holm_sig[label] = False
        propagate_reject = False  # Holm: uma vez que falha, os seguintes (p mais altos) tambem falham

for r in results:
    r["holm_alpha_ajustado"] = float(holm_threshold_at_step[r["label"]])
    r["holm_significativo_0_05"] = bool(holm_sig[r["label"]])
    r["bruto_significativo_0_05"] = bool(r["p_valor_exato_bilateral"] < 0.05)

# ---------------------------------------------------------------------------
# 5. Decomposicao das discordancias por classe (gold ACCEPT vs REJECT)
#    para as duas comparacoes entre familias
# ---------------------------------------------------------------------------
def decompose_by_class(aid_a, aid_b, urls):
    """Para cada classe do gold, conta quantas vezes A acerta e B erra, e vice-versa."""
    out = {"ACCEPT": {"A_certo_B_errado": 0, "B_certo_A_errado": 0, "ambos_certos": 0, "ambos_errados": 0},
           "REJECT": {"A_certo_B_errado": 0, "B_certo_A_errado": 0, "ambos_certos": 0, "ambos_errados": 0}}
    discordant_rows = []
    for u in urls:
        g = gold_by_url[u]
        ca = correct(aid_a, u)
        cb = correct(aid_b, u)
        if ca and not cb:
            out[g]["A_certo_B_errado"] += 1
            discordant_rows.append((u, g, pred_by_approach[aid_a][u], pred_by_approach[aid_b][u], "A_certo_B_errado"))
        elif cb and not ca:
            out[g]["B_certo_A_errado"] += 1
            discordant_rows.append((u, g, pred_by_approach[aid_a][u], pred_by_approach[aid_b][u], "B_certo_A_errado"))
        elif ca and cb:
            out[g]["ambos_certos"] += 1
        else:
            out[g]["ambos_errados"] += 1
    return out, discordant_rows

decomp_dg_gemini, disc_dg_gemini = decompose_by_class(
    "llm_deepseek_representativo_google_geral", "llm_gemini_representativo_ontologia", thematic_urls)
decomp_dg_ollama, disc_dg_ollama = decompose_by_class(
    "llm_deepseek_representativo_google_geral", "llm_ollama_gemma2_representativo_ontologia", thematic_urls)

# ---------------------------------------------------------------------------
# 6. Persistencia
# ---------------------------------------------------------------------------
csv_fields = [
    "label", "A", "B", "ambos_corretos", "b_A_correto_B_incorreto", "c_A_incorreto_B_correto",
    "ambos_incorretos", "n_discordante", "acertos_A", "acertos_B", "diff_absoluta_acertos",
    "p_valor_exato_bilateral", "assimetria_favorece",
    "bruto_significativo_0_05", "holm_alpha_ajustado", "holm_significativo_0_05",
]
with (OUT_DIR / "mcnemar_r2.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    for r in results:
        row = {k: r[k] for k in csv_fields if k in r}
        row["p_valor_exato_bilateral"] = round(r["p_valor_exato_bilateral"], 6)
        row["holm_alpha_ajustado"] = round(r["holm_alpha_ajustado"], 6)
        w.writerow(row)

with (OUT_DIR / "mcnemar_r2.json").open("w", encoding="utf-8") as f:
    json.dump({
        "n_tematico": 309,
        "comparisons": results,
        "decomposicao_por_classe": {
            "deepseek_geral_x_gemini_ontologia": decomp_dg_gemini,
            "deepseek_geral_x_ollama_ontologia": decomp_dg_ollama,
        },
    }, f, ensure_ascii=False, indent=2)

for fname, disc_rows in (
    ("discordancias_deepseek_geral_x_gemini_ontologia.csv", disc_dg_gemini),
    ("discordancias_deepseek_geral_x_ollama_ontologia.csv", disc_dg_ollama),
):
    with (OUT_DIR / fname).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "gold", "pred_A_deepseek_geral", "pred_B", "quem_acerta"])
        for row in disc_rows:
            w.writerow(row)

# ---------------------------------------------------------------------------
# 7. Impressao no console
# ---------------------------------------------------------------------------
print("=== McNemar exato bilateral (N=309 tematico) ===\n")
for r in results:
    print(f"{r['label']}")
    print(f"  ambos_corretos={r['ambos_corretos']}  b(A_certo/B_errado)={r['b_A_correto_B_incorreto']}  "
          f"c(A_errado/B_certo)={r['c_A_incorreto_B_correto']}  ambos_incorretos={r['ambos_incorretos']}")
    print(f"  n_discordante={r['n_discordante']}  acertos_A={r['acertos_A']}  acertos_B={r['acertos_B']}  "
          f"diff_abs={r['diff_absoluta_acertos']}")
    print(f"  p_exato_bilateral={r['p_valor_exato_bilateral']:.6f}  assimetria_favorece={r['assimetria_favorece']}")
    print(f"  Holm: alpha_ajustado={r['holm_alpha_ajustado']:.6f}  significativo_Holm={r['holm_significativo_0_05']}  "
          f"significativo_bruto_0.05={r['bruto_significativo_0_05']}")
    print()

print("=== Decomposicao por classe: deepseek_geral x gemini_ontologia ===")
print(json.dumps(decomp_dg_gemini, indent=2, ensure_ascii=False))
print()
print("=== Decomposicao por classe: deepseek_geral x ollama_ontologia ===")
print(json.dumps(decomp_dg_ollama, indent=2, ensure_ascii=False))

print("\nArquivos gerados em:", OUT_DIR)
for p in ("mcnemar_r2.csv", "mcnemar_r2.json",
          "discordancias_deepseek_geral_x_gemini_ontologia.csv",
          "discordancias_deepseek_geral_x_ollama_ontologia.csv"):
    print(" -", OUT_DIR / p)
