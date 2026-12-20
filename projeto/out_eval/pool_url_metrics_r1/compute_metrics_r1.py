"""
Rodada 1 -- Metricas descritivas oficiais do classificador de URL / pre-download.

SOMENTE LEITURA. Nao altera experimento_04_pool_url nem gold_humano.
Le:
  - <PROJECT_ROOT>\\out_eval\\gold_humano\\gold_final_pool_408.csv
  - <PROJECT_ROOT>\\experimento_04_pool_url\\<approach>\\decisions_pool_url.csv (x13)
  - <PROJECT_ROOT>\\experimento_04_pool_url\\manifest.json (para lista oficial de approach_id, ordem)

Gera, dentro desta mesma pasta (out_eval/pool_url_metrics_r1/):
  - metrics_r1_full.csv     (tabela completa, uma linha por abordagem, ordem = manifest)
  - metrics_r1_full.json    (mesmo conteudo, machine-readable, com metadados)
  - rankings_r1.json        (rankings separados por F1/Precision/Recall/BA/MCC/tempo)
  - confirmacao_n_tematico.txt (checagem explicita de N tematico por abordagem)

Nao calcula Harvest Rate, Irrelevance Ratio, tokens, custo, McNemar, bootstrap,
nem Pareto -- fora do escopo desta rodada.
"""
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(r"<PROJECT_ROOT>")
GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
EXP_DIR = ROOT / "experimento_04_pool_url"
OUT_DIR = ROOT / "out_eval" / "pool_url_metrics_r1"

# ---------------------------------------------------------------------------
# 1. Gold
# ---------------------------------------------------------------------------
with GOLD_PATH.open(encoding="utf-8") as f:
    gold_rows = list(csv.DictReader(f))
assert len(gold_rows) == 408, f"esperado 408, obtido {len(gold_rows)}"

gold_by_url = {r["url"].strip(): r["gold_final"].strip().upper() for r in gold_rows}
assert len(gold_by_url) == 408

gold_counts = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
for g in gold_by_url.values():
    gold_counts[g] += 1
assert gold_counts == {"ACCEPT": 129, "REJECT": 180, "PENDENTE": 99}, gold_counts

thematic_urls = {u for u, g in gold_by_url.items() if g in ("ACCEPT", "REJECT")}
assert len(thematic_urls) == 309

# ---------------------------------------------------------------------------
# 2. Manifest / lista oficial de abordagens
# ---------------------------------------------------------------------------
manifest = json.loads((EXP_DIR / "manifest.json").read_text(encoding="utf-8"))
approaches = manifest["approaches"]
assert len(approaches) == 13

# ---------------------------------------------------------------------------
# 3. Confirmacao explicita do N tematico por abordagem
# ---------------------------------------------------------------------------
confirmacao_lines = []
confirmacao_lines.append("Confirmacao do N tematico por abordagem (Rodada 1)")
confirmacao_lines.append("=" * 70)
confirmacao_lines.append(
    f"Gold: ACCEPT={gold_counts['ACCEPT']} REJECT={gold_counts['REJECT']} "
    f"PENDENTE={gold_counts['PENDENTE']} total={sum(gold_counts.values())} "
    f"| tematico(ACCEPT+REJECT)={len(thematic_urls)}"
)
confirmacao_lines.append("")

all_rows_by_approach = {}
op_counts_by_approach = {}
n_tematico_by_approach = {}
n_tematico_excluido_por_pendente_tecnico = {}

for aid in approaches:
    csv_path = EXP_DIR / aid / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 408, f"{aid}: esperado 408 linhas, obtido {len(rows)}"
    urls_here = {r["url"].strip() for r in rows}
    assert urls_here == set(gold_by_url.keys()), f"{aid}: conjunto de URLs diverge do gold"

    all_rows_by_approach[aid] = rows

    op_counts = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
    for r in rows:
        op_counts[r["decision"]] += 1
    op_counts_by_approach[aid] = op_counts

    # N tematico efetivamente avaliavel: gold in {ACCEPT,REJECT} AND pred in {ACCEPT,REJECT}
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    n_tematico = 0
    excluidos_pred_pendente = []
    for u in thematic_urls:
        pred = by_url[u]
        if pred in ("ACCEPT", "REJECT"):
            n_tematico += 1
        else:
            excluidos_pred_pendente.append(u)
    n_tematico_by_approach[aid] = n_tematico
    n_tematico_excluido_por_pendente_tecnico[aid] = excluidos_pred_pendente

    status = "OK (309/309)" if n_tematico == 309 else f"ATENCAO ({n_tematico}/309)"
    confirmacao_lines.append(
        f"{aid:50s} operacional(A/R/P)={op_counts['ACCEPT']:3d}/{op_counts['REJECT']:3d}/{op_counts['PENDENTE']:3d}"
        f"  N_tematico={n_tematico:3d}  {status}"
    )
    if excluidos_pred_pendente:
        for u in excluidos_pred_pendente:
            confirmacao_lines.append(f"    -> excluido do N tematico (pred PENDENTE tecnico): {u}")

confirmacao_lines.append("")
todas_309 = all(n == 309 for n in n_tematico_by_approach.values())
confirmacao_lines.append(
    f"Todas as 13 abordagens avaliadas sobre exatamente as mesmas 309 URLs tematicas: "
    f"{'SIM' if todas_309 else 'NAO'}"
)
(OUT_DIR / "confirmacao_n_tematico.txt").write_text("\n".join(confirmacao_lines) + "\n", encoding="utf-8")
print("\n".join(confirmacao_lines))
print()

# ---------------------------------------------------------------------------
# 4. Metricas por abordagem
# ---------------------------------------------------------------------------
def safe_div(a, b):
    return (a / b) if b else None

def mcc(tp, fp, fn, tn):
    num = (tp * tn) - (fp * fn)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (num / den) if den else None

def pctl(values, p):
    """Percentil por interpolacao linear (metodo 'linear', igual ao numpy default)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)

results = []
for aid in approaches:
    rows = all_rows_by_approach[aid]
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    op_counts = op_counts_by_approach[aid]

    tp = fp = fn = tn = 0
    for u in thematic_urls:
        g = gold_by_url[u]
        p = by_url[u]
        if p not in ("ACCEPT", "REJECT"):
            continue  # excluido do N tematico (nao ocorre nesta reexecucao, ver confirmacao)
        if g == "ACCEPT" and p == "ACCEPT":
            tp += 1
        elif g == "REJECT" and p == "ACCEPT":
            fp += 1
        elif g == "ACCEPT" and p == "REJECT":
            fn += 1
        elif g == "REJECT" and p == "REJECT":
            tn += 1

    n_tem = tp + fp + fn + tn
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if (precision is not None and recall is not None and (precision + recall) > 0) else None
    accuracy = safe_div(tp + tn, n_tem)
    specificity = safe_div(tn, tn + fp)
    balanced_accuracy = ((recall + specificity) / 2) if (recall is not None and specificity is not None) else None
    mcc_val = mcc(tp, fp, fn, tn)

    # tempos: todas as tentativas (408), incluindo falha tecnica
    t_ms_all = [int(r["t_ms"]) for r in rows if r["t_ms"] not in (None, "")]
    assert len(t_ms_all) == 408, f"{aid}: t_ms ausente em alguma linha"

    time_stats = {
        "total_ms": sum(t_ms_all),
        "mean_ms": statistics.mean(t_ms_all),
        "median_ms": statistics.median(t_ms_all),
        "p95_ms": pctl(t_ms_all, 0.95),
        "min_ms": min(t_ms_all),
        "max_ms": max(t_ms_all),
        "n": len(t_ms_all),
    }

    results.append({
        "approach_id": aid,
        "n_tematico": n_tem,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc_val,
        "pred_ACCEPT_total_408": op_counts["ACCEPT"],
        "pred_REJECT_total_408": op_counts["REJECT"],
        "pred_PENDENTE_total_408": op_counts["PENDENTE"],
        "time_ms": time_stats,
    })

# ---------------------------------------------------------------------------
# 5. Persistencia
# ---------------------------------------------------------------------------
def r(x, nd=4):
    return round(x, nd) if isinstance(x, (int, float)) else x

csv_fields = [
    "approach_id", "n_tematico", "TP", "FP", "FN", "TN",
    "precision", "recall", "f1", "accuracy", "specificity", "balanced_accuracy", "mcc",
    "pred_ACCEPT_total_408", "pred_REJECT_total_408", "pred_PENDENTE_total_408",
    "time_total_ms", "time_mean_ms", "time_median_ms", "time_p95_ms", "time_min_ms", "time_max_ms",
]
with (OUT_DIR / "metrics_r1_full.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    for row in results:
        flat = {k: row[k] for k in ("approach_id", "n_tematico", "TP", "FP", "FN", "TN")}
        for k in ("precision", "recall", "f1", "accuracy", "specificity", "balanced_accuracy", "mcc"):
            flat[k] = r(row[k], 6)
        flat["pred_ACCEPT_total_408"] = row["pred_ACCEPT_total_408"]
        flat["pred_REJECT_total_408"] = row["pred_REJECT_total_408"]
        flat["pred_PENDENTE_total_408"] = row["pred_PENDENTE_total_408"]
        flat["time_total_ms"] = row["time_ms"]["total_ms"]
        flat["time_mean_ms"] = r(row["time_ms"]["mean_ms"], 1)
        flat["time_median_ms"] = r(row["time_ms"]["median_ms"], 1)
        flat["time_p95_ms"] = r(row["time_ms"]["p95_ms"], 1)
        flat["time_min_ms"] = row["time_ms"]["min_ms"]
        flat["time_max_ms"] = row["time_ms"]["max_ms"]
        w.writerow(flat)

with (OUT_DIR / "metrics_r1_full.json").open("w", encoding="utf-8") as f:
    json.dump({
        "gold_source": str(GOLD_PATH),
        "experiment_source": str(EXP_DIR),
        "n_total_pool": 408,
        "gold_counts": gold_counts,
        "n_tematico_esperado": 309,
        "todas_abordagens_309": todas_309,
        "results": results,
    }, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# 6. Rankings
# ---------------------------------------------------------------------------
def rank_by(key, reverse=True, sub=None):
    keyfn = (lambda r_: r_[key]) if sub is None else (lambda r_: r_[sub][key])
    return [
        {"approach_id": row["approach_id"], key: r(keyfn(row), 6)}
        for row in sorted(results, key=lambda r_: (keyfn(r_) is None, keyfn(r_)), reverse=reverse)
    ]

rankings = {
    "by_f1": rank_by("f1"),
    "by_precision": rank_by("precision"),
    "by_recall": rank_by("recall"),
    "by_balanced_accuracy": rank_by("balanced_accuracy"),
    "by_mcc": rank_by("mcc"),
    "by_mean_time_ms_asc": [
        {"approach_id": row["approach_id"], "mean_ms": r(row["time_ms"]["mean_ms"], 1)}
        for row in sorted(results, key=lambda r_: r_["time_ms"]["mean_ms"])
    ],
}
with (OUT_DIR / "rankings_r1.json").open("w", encoding="utf-8") as f:
    json.dump(rankings, f, ensure_ascii=False, indent=2)

print("Arquivos gerados em:", OUT_DIR)
for p in ("metrics_r1_full.csv", "metrics_r1_full.json", "rankings_r1.json", "confirmacao_n_tematico.txt"):
    print(" -", OUT_DIR / p)
