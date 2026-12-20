"""
Fase 6 -- Recalculo independente das metricas dos 13 cenarios (URL e Pagina,
FULL e UNSEEN), diretamente a partir das decisoes individuais preservadas.

NAO usa summary_metrics.csv nem qualquer metrica ja agregada como fonte.
NAO altera nenhum artefato. Apenas leitura + calculo proprio.

Fontes primarias:
  FULL URL  : experimento_04_pool_url/<approach>/decisions_pool_url.csv
  FULL PAG  : experimento_04_pool_content_snapshot_sem_min_chars/<approach>/pool_decisions_*.csv
  GOLD      : out_eval/gold_humano/gold_final_pool_408.csv (408 URLs)
  UNSEEN    : out_eval/robustez_unseen/auditoria/unseen_194.csv (219 URLs; a
              interseccao com o gold_final_pool_408 e feita por URL canonica-
              -- aqui usamos igualdade direta de string, como os scripts
              historicos de referencia tambem fazem)
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(r"<PROJECT_ROOT>")
OUT = Path(r"<PROJECT_ROOT>\recalibracao_minilm_complementar_2026-08-29\fase6_saida")
OUT.mkdir(exist_ok=True)

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
URL_DIR = ROOT / "experimento_04_pool_url"
PAG_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
UNSEEN_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"

# ---------------------------------------------------------------------
# 1. Gold (408) e universo UNSEEN (219)
# ---------------------------------------------------------------------
with GOLD_PATH.open(encoding="utf-8-sig") as f:
    gold_rows = list(csv.DictReader(f))
assert len(gold_rows) == 408, len(gold_rows)
gold = {r["url"].strip(): r["gold_final"].strip().upper() for r in gold_rows}
gold_counts_full = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
for g in gold.values():
    gold_counts_full[g] += 1

with UNSEEN_PATH.open(encoding="utf-8-sig") as f:
    unseen_rows = list(csv.DictReader(f))
unseen_urls = {r["url"].strip() for r in unseen_rows}
assert len(unseen_urls) == len(unseen_rows), "duplicidade em unseen_194.csv"

thematic_full = {u for u, g in gold.items() if g in ("ACCEPT", "REJECT")}
thematic_unseen = {u for u in thematic_full if u in unseen_urls}

report_lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    report_lines.append(s)

log("=== 1. GOLD E UNIVERSOS ===")
log(f"Gold 408: ACCEPT={gold_counts_full['ACCEPT']} REJECT={gold_counts_full['REJECT']} PENDENTE={gold_counts_full['PENDENTE']}")
log(f"Tematico FULL (ACCEPT+REJECT) = {len(thematic_full)} (esperado 309)")
log(f"UNSEEN_194.csv: {len(unseen_rows)} linhas / {len(unseen_urls)} URLs unicas (esperado 219)")
log(f"Tematico UNSEEN (interseccao com thematic_full) = {len(thematic_unseen)} (esperado 165)")
acc_u = sum(1 for u in thematic_unseen if gold[u] == "ACCEPT")
rej_u = sum(1 for u in thematic_unseen if gold[u] == "REJECT")
log(f"UNSEEN tematico: ACCEPT={acc_u} REJECT={rej_u} (esperado 46/119)")
acc_f = sum(1 for u in thematic_full if gold[u] == "ACCEPT")
rej_f = sum(1 for u in thematic_full if gold[u] == "REJECT")
log(f"FULL tematico: ACCEPT={acc_f} REJECT={rej_f} (esperado 129/180)")
log("")

# ---------------------------------------------------------------------
# 2. Metricas
# ---------------------------------------------------------------------
def confusion(urls, pred_by_url):
    tp=fp=fn=tn=0
    excl_pred_invalido = 0
    for u in urls:
        g = gold[u]
        p = pred_by_url.get(u)
        if p not in ("ACCEPT", "REJECT"):
            excl_pred_invalido += 1
            continue
        if g == "ACCEPT" and p == "ACCEPT": tp += 1
        elif g == "REJECT" and p == "ACCEPT": fp += 1
        elif g == "ACCEPT" and p == "REJECT": fn += 1
        elif g == "REJECT" and p == "REJECT": tn += 1
    n = tp+fp+fn+tn
    prec = tp/(tp+fp) if (tp+fp) else None
    rec = tp/(tp+fn) if (tp+fn) else None
    f1 = (2*prec*rec/(prec+rec)) if (prec is not None and rec is not None and (prec+rec)>0) else None
    return {"n": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": prec, "recall": rec, "f1": f1,
            "excluidos_pred_invalido": excl_pred_invalido}

# ---------------------------------------------------------------------
# 3. FULL URL
# ---------------------------------------------------------------------
manifest_url = json.loads((URL_DIR / "manifest.json").read_text(encoding="utf-8"))
approaches = manifest_url["approaches"]
assert len(approaches) == 13

full_url_results = {}
prov_full_url = {}
for aid in approaches:
    p = URL_DIR / aid / "decisions_pool_url.csv"
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n_bruto = len(rows)
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    urls_no_gold = set(by_url) - set(gold)
    res = confusion(thematic_full, by_url)
    full_url_results[aid] = res
    prov_full_url[aid] = {"arquivo": str(p), "n_bruto": n_bruto, "urls_sem_gold": len(urls_no_gold)}

log("=== 2. FULL URL (309 tematicas) ===")
for aid in approaches:
    r_ = full_url_results[aid]
    log(f"{aid:50s} N={r_['n']:3d} TP={r_['TP']:3d} FP={r_['FP']:3d} FN={r_['FN']:3d} TN={r_['TN']:3d} "
        f"P={r_['precision']:.4f} R={r_['recall']:.4f} F1={r_['f1']:.4f} excl_pred_invalido={r_['excluidos_pred_invalido']}")
log("")

# ---------------------------------------------------------------------
# 4. FULL PAGINA
# ---------------------------------------------------------------------
manifest_pag = json.loads((PAG_DIR / "manifest.json").read_text(encoding="utf-8"))
pag_approaches = list(manifest_pag["approaches"].keys())
assert set(pag_approaches) == set(approaches), "conjunto de approach_id diverge entre URL e Pagina"

full_pag_results = {}
prov_full_pag = {}
for aid in approaches:
    csv_path = ROOT / manifest_pag["approaches"][aid]["decisions_csv"].replace("\\", "/")
    with csv_path.open(encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    n_bruto = len(rows)
    by_url = {r["url"].strip(): r["post_decision"] for r in rows}
    res = confusion(thematic_full, by_url)
    full_pag_results[aid] = res
    prov_full_pag[aid] = {"arquivo": str(csv_path), "n_bruto": n_bruto}

log("=== 3. FULL PAGINA (ate 274 tematicas, menos p/ Gemma) ===")
for aid in approaches:
    r_ = full_pag_results[aid]
    log(f"{aid:50s} N={r_['n']:3d} TP={r_['TP']:3d} FP={r_['FP']:3d} FN={r_['FN']:3d} TN={r_['TN']:3d} "
        f"P={r_['precision']:.4f} R={r_['recall']:.4f} F1={r_['f1']:.4f} excl_pred_invalido={r_['excluidos_pred_invalido']}")
log("")

# ---------------------------------------------------------------------
# 5. UNSEEN URL
# ---------------------------------------------------------------------
unseen_url_results = {}
for aid in approaches:
    p = URL_DIR / aid / "decisions_pool_url.csv"
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    res = confusion(thematic_unseen, by_url)
    unseen_url_results[aid] = res

log("=== 4. UNSEEN URL (165 tematicas) ===")
for aid in approaches:
    r_ = unseen_url_results[aid]
    log(f"{aid:50s} N={r_['n']:3d} TP={r_['TP']:3d} FP={r_['FP']:3d} FN={r_['FN']:3d} TN={r_['TN']:3d} "
        f"P={r_['precision']:.4f} R={r_['recall']:.4f} F1={r_['f1']:.4f}")
log("")

# ---------------------------------------------------------------------
# 6. UNSEEN PAGINA
# ---------------------------------------------------------------------
unseen_pag_results = {}
for aid in approaches:
    csv_path = ROOT / manifest_pag["approaches"][aid]["decisions_csv"].replace("\\", "/")
    with csv_path.open(encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    by_url = {r["url"].strip(): r["post_decision"] for r in rows}
    res = confusion(thematic_unseen, by_url)
    unseen_pag_results[aid] = res

log("=== 5. UNSEEN PAGINA (ate 165 tematicas, menos p/ falhas tecnicas) ===")
for aid in approaches:
    r_ = unseen_pag_results[aid]
    log(f"{aid:50s} N={r_['n']:3d} TP={r_['TP']:3d} FP={r_['FP']:3d} FN={r_['FN']:3d} TN={r_['TN']:3d} "
        f"P={r_['precision']:.4f} R={r_['recall']:.4f} F1={r_['f1']:.4f}")
log("")

# ---------------------------------------------------------------------
# 7. Persistencia
# ---------------------------------------------------------------------
def dump_csv(name, results_dict):
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["approach_id","N","TP","FP","FN","TN","precision","recall","f1"])
        for aid in approaches:
            r_ = results_dict[aid]
            w.writerow([aid, r_["n"], r_["TP"], r_["FP"], r_["FN"], r_["TN"],
                        f"{r_['precision']:.6f}" if r_['precision'] is not None else "",
                        f"{r_['recall']:.6f}" if r_['recall'] is not None else "",
                        f"{r_['f1']:.6f}" if r_['f1'] is not None else ""])
    log(f"salvo: {path}")

dump_csv("full_url_recalculo.csv", full_url_results)
dump_csv("full_pagina_recalculo.csv", full_pag_results)
dump_csv("unseen_url_recalculo.csv", unseen_url_results)
dump_csv("unseen_pagina_recalculo.csv", unseen_pag_results)

(OUT / "provenance_full_url.json").write_text(json.dumps(prov_full_url, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "provenance_full_pagina.json").write_text(json.dumps(prov_full_pag, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "log_execucao.txt").write_text("\n".join(report_lines), encoding="utf-8")
log("\nConcluido.")
