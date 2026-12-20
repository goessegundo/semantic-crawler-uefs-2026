# -*- coding: utf-8 -*-
"""
Primeira rodada de metricas dos classificadores de CONTEUDO/PAGINA
(13 abordagens) sobre o snapshot experimento_04_pool_content_snapshot_sem_min_chars,
usando como referencia out_eval/gold_humano/gold_final_pool_408.csv.

NAO modifica nenhum artefato de origem (experimento_04*, gold humano).
Gera apenas arquivos derivados em out_eval/metricas_conteudo_408/.

Escopo desta rodada (ver conversa/plano aprovado):
  - confusion_matrices.csv
  - thematic_metrics.csv
  - coverage_pending.csv
  - harvest_rate.csv
  - time_cost.csv
  - integrated_multidimensional.csv
  - reason_breakdown_baseline95.csv (decomposicao real dos 95 processable=false)

NAO calculado nesta rodada (fora de escopo, decisao pendente do usuario):
  F1_end_to_end, testes McNemar/significancia, correcao de multiplas
  comparacoes, ranking por score composto, cenario sem Gemma, Pareto,
  sensibilidade por corte de coverage, comparacao pareada formal.
"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent  # out_eval/metricas_conteudo_408
ROOT = BASE.parent.parent  # <PROJECT_ROOT>
GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
SNAPSHOT_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
SNAPSHOT_INDEX = SNAPSHOT_DIR / "snapshot_index.jsonl"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"

N_TOTAL = 408
N_PROCESSABLE = 313
N_BASELINE_PENDENTE = 95


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def load_gold():
    gold = {}
    with open(GOLD_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gold[r["url"]] = r["gold_final"]
    if len(gold) != N_TOTAL:
        raise SystemExit(f"ERRO: gold com {len(gold)} URLs, esperado {N_TOTAL}")
    return gold


def load_snapshot_index():
    snap = {}
    with open(SNAPSHOT_INDEX, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            snap[d["url"]] = d
    if len(snap) != N_TOTAL:
        raise SystemExit(f"ERRO: snapshot_index com {len(snap)} URLs, esperado {N_TOTAL}")
    return snap


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)
    return m["approaches"]


def load_decisions(csv_path):
    full_path = ROOT / csv_path.replace("\\", "/")
    with open(full_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != N_TOTAL:
        raise SystemExit(f"ERRO: {full_path} tem {len(rows)} linhas, esperado {N_TOTAL}")
    return {r["url"]: r for r in rows}


def load_llm_calls(approach_dir_name):
    """Retorna lista de dicts (stage=post) do llm_calls_*.jsonl, se existir."""
    d = SNAPSHOT_DIR / approach_dir_name
    files = sorted(d.glob("llm_calls_*.jsonl"))
    if not files:
        return None
    calls = []
    with open(files[0], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            calls.append(json.loads(line))
    return calls


# ---------------------------------------------------------------------------
# Decomposicao real dos 95 processable=false (verificacao anti-min-chars)
# ---------------------------------------------------------------------------

def reason_breakdown_baseline(snap):
    npf = [d for d in snap.values() if not d["processable"]]
    assert len(npf) == N_BASELINE_PENDENTE

    rows = []
    by_reason = Counter(d["reason"] for d in npf)
    for reason, n in sorted(by_reason.items(), key=lambda kv: -kv[1]):
        items = [d for d in npf if d["reason"] == reason]
        chars = [d.get("clean_text_chars") or 0 for d in items]
        dl_status = Counter(d["download_status"] for d in items)
        rows.append({
            "reason": reason,
            "n": n,
            "download_status": dict(dl_status),
            "clean_text_chars_min": min(chars),
            "clean_text_chars_max": max(chars),
        })
    return rows


# ---------------------------------------------------------------------------
# Metricas tematicas (matriz de confusao)
# ---------------------------------------------------------------------------

def compute_confusion(decisions, gold):
    TP = TN = FP = FN = 0
    n_gold_pendente_pred_valid = 0   # gold=PENDENTE, pred in {A,R}
    n_gold_valid_pred_pendente = 0   # gold in {A,R}, pred vazio
    n_both_pendente = 0              # gold=PENDENTE, pred vazio

    for url, g in gold.items():
        row = decisions.get(url)
        pred = row["decision"] if row and row["decision"] in ("ACCEPT", "REJECT") else None

        if g == "PENDENTE" and pred is not None:
            n_gold_pendente_pred_valid += 1
            continue
        if g in ("ACCEPT", "REJECT") and pred is None:
            n_gold_valid_pred_pendente += 1
            continue
        if g == "PENDENTE" and pred is None:
            n_both_pendente += 1
            continue

        # g in {ACCEPT,REJECT} and pred in {ACCEPT,REJECT}
        if pred == "ACCEPT" and g == "ACCEPT":
            TP += 1
        elif pred == "ACCEPT" and g == "REJECT":
            FP += 1
        elif pred == "REJECT" and g == "ACCEPT":
            FN += 1
        elif pred == "REJECT" and g == "REJECT":
            TN += 1

    return {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "n_gold_pendente_pred_valid_excluded": n_gold_pendente_pred_valid,
        "n_gold_valid_pred_pendente_excluded": n_gold_valid_pred_pendente,
        "n_both_pendente_excluded": n_both_pendente,
    }


def thematic_metrics(conf):
    TP, TN, FP, FN = conf["TP"], conf["TN"], conf["FP"], conf["FN"]
    n = TP + TN + FP + FN

    precision = TP / (TP + FP) if (TP + FP) > 0 else None
    recall = TP / (TP + FN) if (TP + FN) > 0 else None
    specificity = TN / (TN + FP) if (TN + FP) > 0 else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and (precision + recall) > 0
          else None)
    accuracy = (TP + TN) / n if n > 0 else None
    bal_acc = ((recall + specificity) / 2
               if recall is not None and specificity is not None else None)

    mcc_denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) if n > 0 else 0
    mcc = ((TP * TN - FP * FN) / mcc_denom) if mcc_denom > 0 else None

    return {
        "n_eligible": n,
        "Precision": precision, "Recall": recall, "Specificity": specificity,
        "F1": f1, "Accuracy": accuracy, "BalancedAccuracy": bal_acc, "MCC": mcc,
    }


# ---------------------------------------------------------------------------
# Cobertura / PENDENTE baseline vs classificador
# ---------------------------------------------------------------------------

def coverage_pending(decisions, snap):
    pred_accept = pred_reject = 0
    pend_baseline = 0       # processable=false & pred vazio
    pend_classifier = 0     # processable=true & pred vazio
    timeout_n = 0            # processable=true & pred vazio & post_reason == llm_timeout
    other_clf_pend_reasons = Counter()
    unexpected_baseline_with_decision = 0  # processable=false mas pred nao vazio (nao deveria ocorrer)

    for url, s in snap.items():
        row = decisions.get(url)
        dec = row["decision"] if row else ""
        processable = s["processable"]

        if dec == "ACCEPT":
            pred_accept += 1
        elif dec == "REJECT":
            pred_reject += 1

        if dec == "":
            if processable:
                pend_classifier += 1
                reason = row.get("post_reason", "") if row else ""
                if reason == "llm_timeout":
                    timeout_n += 1
                else:
                    other_clf_pend_reasons[reason or "(vazio)"] += 1
            else:
                pend_baseline += 1
        else:
            if not processable:
                unexpected_baseline_with_decision += 1

    n_decided_processable = sum(
        1 for u, s in snap.items()
        if s["processable"] and decisions.get(u, {}).get("decision") in ("ACCEPT", "REJECT")
    )
    coverage_processable = n_decided_processable / N_PROCESSABLE
    classifier_pending_rate = pend_classifier / N_PROCESSABLE
    timeout_rate = timeout_n / N_PROCESSABLE
    coverage_end_to_end = (pred_accept + pred_reject) / N_TOTAL

    return {
        "pred_ACCEPT": pred_accept,
        "pred_REJECT": pred_reject,
        "pred_PENDENTE_total": pend_baseline + pend_classifier,
        "pend_baseline_n": pend_baseline,
        "pend_baseline_denom": N_BASELINE_PENDENTE,
        "pend_classifier_n": pend_classifier,
        "pend_classifier_denom": N_PROCESSABLE,
        "timeout_n": timeout_n,
        "timeout_denom": N_PROCESSABLE,
        "timeout_rate": timeout_rate,
        "other_classifier_pending_reasons": dict(other_clf_pend_reasons),
        "coverage_processable": coverage_processable,
        "coverage_processable_num": n_decided_processable,
        "coverage_processable_denom": N_PROCESSABLE,
        "classifier_pending_rate": classifier_pending_rate,
        "coverage_end_to_end": coverage_end_to_end,
        "coverage_end_to_end_num": pred_accept + pred_reject,
        "coverage_end_to_end_denom": N_TOTAL,
        "unexpected_baseline_with_decision": unexpected_baseline_with_decision,
    }


# ---------------------------------------------------------------------------
# Harvest Rate
# ---------------------------------------------------------------------------

def harvest_rate(conf, tm):
    TP, FP = conf["TP"], conf["FP"]
    denom = TP + FP
    hr = TP / denom if denom > 0 else None
    precision = tm["Precision"]
    equal = (hr == precision) if (hr is not None and precision is not None) else None
    return {
        "HR_content": hr,
        "HR_numerator_TP": TP,
        "HR_denominator_pred_ACCEPT_gold_valid": denom,
        "Precision_ACCEPT": precision,
        "HR_equals_Precision": equal,
    }


# ---------------------------------------------------------------------------
# Tempo / custo
# ---------------------------------------------------------------------------

def time_cost(decisions, snap, approach_dir_name):
    times_completed = []
    times_all_attempted = []
    costs = []
    total_time_attempted_ms = 0.0
    total_cost = 0.0
    n_attempted = 0

    for url, s in snap.items():
        if not s["processable"]:
            continue
        row = decisions.get(url)
        if row is None:
            continue
        n_attempted += 1
        t = row.get("t_ms_page", "")
        c = row.get("post_cost", "")
        t_val = float(t) if t not in ("", None) else None
        c_val = float(c) if c not in ("", None) else 0.0
        if t_val is not None:
            times_all_attempted.append(t_val)
            total_time_attempted_ms += t_val
        total_cost += c_val
        if row["decision"] in ("ACCEPT", "REJECT"):
            if t_val is not None:
                times_completed.append(t_val)
            costs.append(c_val)

    calls = load_llm_calls(approach_dir_name)
    has_api_calls = calls is not None

    def avg(lst):
        return (sum(lst) / len(lst)) if lst else None

    return {
        "has_api_calls": has_api_calls,
        "n_attempted_processable": n_attempted,
        "avg_time_completed_ms": avg(times_completed),
        "n_completed_with_time": len(times_completed),
        "avg_time_all_attempted_ms": avg(times_all_attempted),
        "n_all_attempted_with_time": len(times_all_attempted),
        "total_time_attempted_ms": total_time_attempted_ms,
        "total_cost_usd_or_native": total_cost if has_api_calls else None,
        "avg_cost_per_completed": (avg(costs) if has_api_calls and costs else None),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return round(x, nd)
    return x


def main():
    gold = load_gold()
    snap = load_snapshot_index()
    approaches = load_manifest()

    # sanity: gold urls == snapshot urls
    if set(gold.keys()) != set(snap.keys()):
        raise SystemExit("ERRO: URLs do gold != URLs do snapshot_index")

    # --- decomposicao real dos 95 processable=false ---
    reason_rows = reason_breakdown_baseline(snap)
    with open(BASE / "reason_breakdown_baseline95.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["reason", "n", "download_status",
                                           "clean_text_chars_min", "clean_text_chars_max"])
        w.writeheader()
        for r in reason_rows:
            r2 = dict(r)
            r2["download_status"] = json.dumps(r["download_status"], ensure_ascii=False)
            w.writerow(r2)

    confusion_rows = []
    thematic_rows = []
    coverage_rows = []
    harvest_rows = []
    time_rows = []
    integrated_rows = []

    for name, info in approaches.items():
        decisions = load_decisions(info["decisions_csv"])
        conf = compute_confusion(decisions, gold)
        tm = thematic_metrics(conf)
        cov = coverage_pending(decisions, snap)
        hr = harvest_rate(conf, tm)
        tc = time_cost(decisions, snap, Path(info["output_dir"]).name)

        confusion_rows.append({"abordagem": name, **conf})

        thematic_rows.append({
            "abordagem": name,
            "n_eligible": tm["n_eligible"],
            "TP": conf["TP"], "TN": conf["TN"], "FP": conf["FP"], "FN": conf["FN"],
            "Precision": fmt(tm["Precision"]),
            "Recall": fmt(tm["Recall"]),
            "Specificity": fmt(tm["Specificity"]),
            "F1": fmt(tm["F1"]),
            "Accuracy": fmt(tm["Accuracy"]),
            "BalancedAccuracy": fmt(tm["BalancedAccuracy"]),
            "MCC": fmt(tm["MCC"]),
            "gold_pendente_excluidos": conf["n_gold_pendente_pred_valid_excluded"],
            "pred_pendente_excluidos_gold_valido": conf["n_gold_valid_pred_pendente_excluded"],
            "ambos_pendente_excluidos": conf["n_both_pendente_excluded"],
        })

        coverage_rows.append({"abordagem": name, **{k: (fmt(v) if isinstance(v, float) else v)
                                                       for k, v in cov.items()
                                                       if k != "other_classifier_pending_reasons"},
                               "other_classifier_pending_reasons": json.dumps(
                                   cov["other_classifier_pending_reasons"], ensure_ascii=False)})

        harvest_rows.append({
            "abordagem": name,
            "HR_content": fmt(hr["HR_content"]),
            "HR_numerator_TP": hr["HR_numerator_TP"],
            "HR_denominador_pred_ACCEPT_gold_valido": hr["HR_denominator_pred_ACCEPT_gold_valid"],
            "Precision_ACCEPT": fmt(hr["Precision_ACCEPT"]),
            "HR_igual_Precision": hr["HR_equals_Precision"],
        })

        time_rows.append({
            "abordagem": name,
            "possui_chamadas_api": tc["has_api_calls"],
            "n_tentativas_processable": tc["n_attempted_processable"],
            "tempo_medio_completadas_ms": fmt(tc["avg_time_completed_ms"], 1),
            "n_completadas_com_tempo": tc["n_completed_with_time"],
            "tempo_medio_todas_tentativas_ms": fmt(tc["avg_time_all_attempted_ms"], 1),
            "n_tentativas_com_tempo": tc["n_all_attempted_with_time"],
            "tempo_total_tentativas_ms": fmt(tc["total_time_attempted_ms"], 1),
            "custo_total": fmt(tc["total_cost_usd_or_native"], 6) if tc["total_cost_usd_or_native"] is not None else "",
            "custo_medio_por_completada": fmt(tc["avg_cost_per_completed"], 6) if tc["avg_cost_per_completed"] is not None else "",
        })

        integrated_rows.append({
            "abordagem": name,
            "n_eligible_tematico": tm["n_eligible"],
            "Precision": fmt(tm["Precision"]),
            "Recall": fmt(tm["Recall"]),
            "Specificity": fmt(tm["Specificity"]),
            "F1": fmt(tm["F1"]),
            "Accuracy": fmt(tm["Accuracy"]),
            "BalancedAccuracy": fmt(tm["BalancedAccuracy"]),
            "MCC": fmt(tm["MCC"]),
            "HR_content": fmt(hr["HR_content"]),
            "coverage_processable": fmt(cov["coverage_processable"]),
            "coverage_processable_frac": f"{cov['coverage_processable_num']}/{cov['coverage_processable_denom']}",
            "classifier_pending_rate": fmt(cov["classifier_pending_rate"]),
            "classifier_pending_frac": f"{cov['pend_classifier_n']}/{cov['pend_classifier_denom']}",
            "timeout_rate": fmt(cov["timeout_rate"]),
            "timeout_frac": f"{cov['timeout_n']}/{cov['timeout_denom']}",
            "coverage_end_to_end": fmt(cov["coverage_end_to_end"]),
            "coverage_end_to_end_frac": f"{cov['coverage_end_to_end_num']}/{cov['coverage_end_to_end_denom']}",
            "tempo_medio_completadas_ms": fmt(tc["avg_time_completed_ms"], 1),
            "tempo_medio_todas_tentativas_ms": fmt(tc["avg_time_all_attempted_ms"], 1),
            "tempo_total_tentativas_ms": fmt(tc["total_time_attempted_ms"], 1),
            "custo_total": fmt(tc["total_cost_usd_or_native"], 6) if tc["total_cost_usd_or_native"] is not None else "",
        })

    # --------- grava arquivos ---------
    def write_csv(path, rows, fieldnames):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    write_csv(BASE / "confusion_matrices.csv", confusion_rows,
               list(confusion_rows[0].keys()))
    write_csv(BASE / "thematic_metrics.csv", thematic_rows,
               list(thematic_rows[0].keys()))
    write_csv(BASE / "coverage_pending.csv", coverage_rows,
               list(coverage_rows[0].keys()))
    write_csv(BASE / "harvest_rate.csv", harvest_rows,
               list(harvest_rows[0].keys()))
    write_csv(BASE / "time_cost.csv", time_rows,
               list(time_rows[0].keys()))
    write_csv(BASE / "integrated_multidimensional.csv", integrated_rows,
               list(integrated_rows[0].keys()))

    with open(BASE / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(confusion_rows, f, indent=2, ensure_ascii=False)

    print("=== Rodada 1 concluida ===")
    print(f"Abordagens processadas: {len(approaches)}")
    for r in integrated_rows:
        print(f"  {r['abordagem']:55s} F1={r['F1']} BA={r['BalancedAccuracy']} "
              f"MCC={r['MCC']} cov_proc={r['coverage_processable']} "
              f"clf_pend={r['classifier_pending_rate']} timeout={r['timeout_rate']}")


if __name__ == "__main__":
    main()
