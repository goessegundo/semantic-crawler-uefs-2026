"""Fase 7 -- recalculo independente de McNemar (exato binomial bilateral)
para os 3 pares citados, diretamente das decisoes individuais. Leitura
apenas; nenhum artefato alterado."""
import csv, json
from pathlib import Path
from scipy.stats import binom

ROOT = Path(r"<PROJECT_ROOT>")
GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
URL_DIR = ROOT / "experimento_04_pool_url"
PAG_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
UNSEEN_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"

with GOLD_PATH.open(encoding="utf-8-sig") as f:
    gold = {r["url"].strip(): r["gold_final"].strip().upper() for r in csv.DictReader(f)}
thematic_full = {u for u, g in gold.items() if g in ("ACCEPT", "REJECT")}
with UNSEEN_PATH.open(encoding="utf-8-sig") as f:
    unseen_urls = {r["url"].strip() for r in csv.DictReader(f)}
thematic_unseen = thematic_full & unseen_urls

def load_url_pred(aid):
    with (URL_DIR / aid / "decisions_pool_url.csv").open(encoding="utf-8") as f:
        return {r["url"].strip(): r["decision"] for r in csv.DictReader(f)}

manifest_pag = json.loads((PAG_DIR / "manifest.json").read_text(encoding="utf-8"))
def load_pag_pred(aid):
    p = ROOT / manifest_pag["approaches"][aid]["decisions_csv"].replace("\\", "/")
    with p.open(encoding="utf-8", errors="replace") as f:
        return {r["url"].strip(): r["post_decision"] for r in csv.DictReader(f)}

def mcnemar(pred_a, pred_b, universe):
    b = c = a_ok = d_no = 0
    for u in universe:
        g = gold[u]
        pa, pb = pred_a.get(u), pred_b.get(u)
        if pa not in ("ACCEPT","REJECT") or pb not in ("ACCEPT","REJECT"):
            continue
        ca, cb = (pa == g), (pb == g)
        if ca and cb: a_ok += 1
        elif ca and not cb: b += 1
        elif (not ca) and cb: c += 1
        else: d_no += 1
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = float(min(1.0, 2.0 * binom.cdf(k, n, 0.5)))
    return {"n_eleg": a_ok+b+c+d_no, "ambos_corretos": a_ok, "b": b, "c": c, "ambos_incorretos": d_no,
            "n_discordante": n, "p_exato_bilateral": p}

print("=== URL FULL (universo=309 tematico) ===")
pa = load_url_pred("llm_deepseek_representativo_google_geral")
pb = load_url_pred("llm_gemini_representativo_ontologia")
r1 = mcnemar(pa, pb, thematic_full)
print("DeepSeek Geral x Gemini Ontologia:", r1)

pc = load_url_pred("llm_ollama_gemma2_representativo_ontologia")
r2 = mcnemar(pa, pc, thematic_full)
print("DeepSeek Geral x Gemma Ontologia:", r2)

print("\n=== URL UNSEEN (universo=165 tematico) ===")
r3 = mcnemar(pa, pb, thematic_unseen)
print("DeepSeek Geral x Gemini Ontologia (UNSEEN):", r3)
r4 = mcnemar(pa, pc, thematic_unseen)
print("DeepSeek Geral x Gemma Ontologia (UNSEEN):", r4)

print("\n=== PAGINA FULL (universo=274 tematico) ===")
pd_ = load_pag_pred("llm_deepseek_representativo_google_scholar")
pg = load_pag_pred("llm_gemini_representativo_google_scholar")
r5 = mcnemar(pd_, pg, thematic_full)
print("DeepSeek Scholar x Gemini Scholar:", r5)
