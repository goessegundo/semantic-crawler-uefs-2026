#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Avalia cada abordagem do focused crawler contra o conjunto de referência (gold standard).

O gold é obrigatório — gerado pelo build_gold.py a partir das anotações dos juízes.
Não são realizadas comparações entre abordagens; cada uma é avaliada individualmente
contra o gold (Precision, Recall, F1, Accuracy).

Uso típico:

  python evaluate_runs.py \
    --onto-decisions     experimento_01/onto/decisions_*.csv \
    --llm-decisions      experimento_01/llm_gemini_*/decisions_*.csv \
    --deepseek-decisions experimento_01/llm_deepseek_*/decisions_*.csv \
    --ollama-decisions   experimento_01/llm_ollama_gemma3_*/decisions_*.csv \
    --emb-decisions      experimento_01/emb_*/decisions_*.csv \
    --relevance-judgments out_eval/relevance_judgments.csv \
    --output out_eval

Saídas:
  - out_eval/pairwise_decisions.csv   (decisão de cada abordagem + gold por URL)
  - out_eval/summary_metrics.csv      (Precision/Recall/F1/Accuracy por abordagem)
  - out_eval/summary_metrics.json     (idem em JSON — usado pelo report_run.py)
"""

import argparse
import csv
import json
import os
import sys
from typing import Dict, Optional, Tuple, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler import metrics


# -----------------------
# Normalização de rótulos
# -----------------------

def normalize_decision(dec: Optional[str]) -> Optional[str]:
    """
    Normaliza rótulos diversos para 'ACCEPT' / 'REJECT' ou retorna None.

    Aceita variações como:
      - VERDADEIRO / FALSO
      - RELEVANTE / IRRELEVANTE
      - SIM / NÃO / NAO
      - 1 / 0
      - ACCEPT / REJECT
      - N/A (vira None)
    """
    if dec is None:
        return None

    d = str(dec).strip().upper()

    if d in ("", "N/A", "NA", "NONE", "NULL"):
        return None

    # Mapeamentos positivos
    if d in ("ACCEPT", "VERDADEIRO", "TRUE", "SIM", "YES", "RELEVANTE", "1"):
        return "ACCEPT"

    # Mapeamentos negativos
    if d in ("REJECT", "FALSO", "FALSE", "NAO", "NÃO", "IRRELEVANTE", "0"):
        return "REJECT"

    # Se não reconheceu, retorna None
    return None


# -------------------------
# Leitura dos arquivos CSV
# -------------------------

def load_decisions_from_csv(path: str) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Lê um CSV de decisões gerado pelo runner.py (novo formato).

    Suporta dois formatos:
      Novo: coluna 'decision'   (runner refatorado — uma abordagem por arquivo)
      Legado: 'decision_onto' | 'decision_llm' | 'decision_emb'

    Retorna:
      { url: {"decision": "ACCEPT"/"REJECT"/None} }
    """
    data: Dict[str, Dict[str, Optional[str]]] = {}
    print(f"[EVAL] Lendo: {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []

        # Descobre coluna URL
        url_field = next((f for f in fields if "url" in f.lower()), None)
        if not url_field:
            raise RuntimeError(f"Coluna URL não encontrada em {path}. Campos: {fields}")

        # Descobre coluna de decisão (novo formato tem precedência)
        if "decision" in fields:
            dec_field = "decision"
        elif "decision_onto" in fields:
            dec_field = "decision_onto"
        elif "decision_llm" in fields:
            dec_field = "decision_llm"
        elif "decision_emb" in fields:
            dec_field = "decision_emb"
        else:
            raise RuntimeError(f"Coluna de decisão não encontrada em {path}. Campos: {fields}")

        for row in reader:
            url = (row.get(url_field) or "").strip()
            if not url:
                continue
            data[url] = {"decision": normalize_decision(row.get(dec_field, ""))}

    print(f"[EVAL] {len(data)} URLs lidas.")
    return data


# Aliases de compatibilidade
def load_decisions_onto(path: str) -> Dict[str, Dict[str, Optional[str]]]:
    return load_decisions_from_csv(path)

def load_decisions_llm(path: str) -> Dict[str, Dict[str, Optional[str]]]:
    return load_decisions_from_csv(path)

def load_decisions_emb(path: str) -> Dict[str, Dict[str, Optional[str]]]:
    return load_decisions_from_csv(path)


def load_relevance_judgments(path: str) -> Dict[str, Optional[str]]:
    """
    Lê CSV de classificação manual (gold).

    Suporta dois formatos:
      Novo (build_gold.py): colunas url, final_label, agreement
        → ignora URLs com final_label=PENDING (não resolvidas pelo árbitro)
      Legado: colunas url, Relevante?  (ACCEPT/REJECT/VERDADEIRO/FALSO)
    """
    print(f"[EVAL] Lendo classificação manual (gold) de: {path}")
    gold: Dict[str, Optional[str]] = {}

    for enc in ("utf-8", "latin-1"):
        try:
            with open(path, newline="", encoding=enc, errors="replace") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames or []

                url_field = next((c for c in fields if "url" in c.lower()), None)
                if not url_field:
                    raise RuntimeError(
                        f"Coluna 'url' não encontrada em {path}. Campos: {fields}"
                    )

                # Novo formato (build_gold.py): usa final_label, pula PENDING
                if "final_label" in fields:
                    agreement_field = "agreement" if "agreement" in fields else None
                    skipped = 0
                    for row in reader:
                        url = (row.get(url_field) or "").strip()
                        if not url:
                            continue
                        final = (row.get("final_label") or "").strip().upper()
                        if final == "PENDING":
                            skipped += 1
                            continue
                        gold[url] = normalize_decision(final)
                    if skipped:
                        print(f"[EVAL] {skipped} URLs ignoradas (PENDING — aguardam árbitro).")

                # Formato legado: qualquer coluna com 'relev' ou 'class'
                else:
                    label_field = next(
                        (c for c in fields
                         if any(k in c.lower() for k in ("relev", "class", "label", "decisao"))),
                        fields[1] if len(fields) > 1 else None,
                    )
                    if not label_field:
                        raise RuntimeError(
                            f"Coluna de rótulo não encontrada em {path}. Campos: {fields}"
                        )
                    for row in reader:
                        url = (row.get(url_field) or "").strip()
                        if not url:
                            continue
                        gold[url] = normalize_decision(row.get(label_field, ""))

            break  # leitura bem-sucedida
        except UnicodeDecodeError:
            continue

    print(f"[EVAL] URLs no gold: {len(gold)}")
    return gold


# -------------------------
# Métricas e utilitários
# -------------------------

def compute_confusion(
    pred_labels: Dict[str, Optional[str]],
    ref_labels: Dict[str, Optional[str]],
    urls: List[str]
) -> Tuple[Dict[str, int], int, int, int]:
    """
    Computa TP, FP, FN, TN para pred vs ref, considerando a lista de URLs dada.
    Ignora pares em que pred ou ref é None (contados como 'UNK' externamente).

    Retorna:
      (conf_dict, N_URLs, N_ACCEPT_pred, N_REJECT_pred)
    """
    TP = FP = FN = TN = 0
    N_URLs = len(urls)
    N_ACCEPT_pred = 0
    N_REJECT_pred = 0

    for url in urls:
        pred = pred_labels.get(url)
        ref = ref_labels.get(url)

        if pred is None or ref is None:
            # Pares inválidos para matriz de confusão
            continue

        if pred == "ACCEPT":
            N_ACCEPT_pred += 1
        elif pred == "REJECT":
            N_REJECT_pred += 1

        if pred == "ACCEPT" and ref == "ACCEPT":
            TP += 1
        elif pred == "ACCEPT" and ref == "REJECT":
            FP += 1
        elif pred == "REJECT" and ref == "ACCEPT":
            FN += 1
        elif pred == "REJECT" and ref == "REJECT":
            TN += 1

    conf = {"TP": TP, "FP": FP, "FN": FN, "TN": TN}
    return conf, N_URLs, N_ACCEPT_pred, N_REJECT_pred


def compute_metrics(conf: Dict[str, int],
                    N_URLs: int,
                    N_ACCEPT_pred: int,
                    N_REJECT_pred: int) -> Dict[str, float]:
    TP = conf["TP"]
    FP = conf["FP"]
    FN = conf["FN"]
    TN = conf["TN"]
    total_valid = TP + FP + FN + TN

    if TP + FP > 0:
        precision = TP / (TP + FP)
    else:
        precision = 0.0

    if TP + FN > 0:
        recall = TP / (TP + FN)
    else:
        recall = 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    if total_valid > 0:
        accuracy = (TP + TN) / total_valid
    else:
        accuracy = 0.0

    # Definições simples para HR / IR:
    # HR = fração de URLs ACEITAS pelo preditor
    # IR = 1 - HR
    if N_URLs > 0:
        accept_rate = N_ACCEPT_pred / N_URLs
    else:
        accept_rate = 0.0
    hr = accept_rate
    ir = 1.0 - hr if N_URLs > 0 else 0.0

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "total_valid": total_valid,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
        "HR": hr,
        "IR": ir,
        "N_URLs": N_URLs,
        "N_ACCEPT": N_ACCEPT_pred,
        "N_REJECT": N_REJECT_pred,
        "Accept_rate": accept_rate,
    }


def print_metrics_block(title: str, m: Dict[str, float]) -> None:
    print(f"\n[EVAL] === {title} ===")
    print(
        f"  TP={m['TP']}  FP={m['FP']}  FN={m['FN']}  TN={m['TN']}  "
        f"Total pares válidos={m['total_valid']}"
    )
    print(f"  Precision={m['Precision']}")
    print(f"  Recall   ={m['Recall']}")
    print(f"  F1       ={m['F1']}")
    print(f"  Accuracy ={m['Accuracy']}")


# ---------------------
# Geração de avaliações
# ---------------------

def evaluate_all(
    gold_data: Dict[str, Optional[str]],
    output_dir: str,
    onto_data:     Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    llm_data:      Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    deepseek_data: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    ollama_data:   Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    emb_data:      Optional[Dict[str, Dict[str, Optional[str]]]] = None,
    extra_data:    Optional[Dict[str, Dict[str, Dict[str, Optional[str]]]]] = None,
) -> None:
    """
    Avalia cada abordagem/variante contra o gold standard.
    Cada uma é comparada individualmente vs gold. Não são realizadas
    comparações entre abordagens.

    extra_data permite avaliar um número arbitrário de variantes rotuladas
    (ex.: llm_ollama_llama32_<stem>, llm_ollama_gemma2_<stem>, emb_<stem>),
    para não restringir a avaliação a apenas uma variante por provider —
    necessário quando há múltiplos modelos Ollama e/ou múltiplos textos
    representativos por provider/modo.
    """
    def _labels(data):
        return {u: rec["decision"] for u, rec in data.items()} if data else {}

    onto_labels = _labels(onto_data)
    llm_labels  = _labels(llm_data)
    ds_labels   = _labels(deepseek_data)
    oll_labels  = _labels(ollama_data)
    emb_labels  = _labels(emb_data)
    gold_labels = gold_data

    # Abordagens disponíveis nesta execução (flags nomeadas — compat legada)
    approaches = {
        "onto":     onto_labels,
        "gemini":   llm_labels,
        "deepseek": ds_labels,
        "ollama":   oll_labels,
        "embedding":emb_labels,
    }
    # Variantes rotuladas explicitamente (--decisions LABEL=PATH), cobrindo
    # todas as combinações provider/modelo/texto representativo sem perder
    # nenhuma para "primeira variante apenas".
    for label, data in (extra_data or {}).items():
        approaches[label] = _labels(data)

    active = {k: v for k, v in approaches.items() if v}

    urls_gold = set(gold_labels.keys())
    all_urls  = sorted(set().union(*[set(v.keys()) for v in active.values()]) | urls_gold)

    print(f"\n[EVAL] Gold standard : {len(urls_gold)} URLs")
    for name, labels in active.items():
        print(f"[EVAL]   {name:12s}: {len(labels)} URLs  "
              f"(intersecao com gold: {len(set(labels) & urls_gold)})")

    os.makedirs(output_dir, exist_ok=True)
    pairwise_path     = os.path.join(output_dir, "pairwise_decisions.csv")
    summary_csv_path  = os.path.join(output_dir, "summary_metrics.csv")
    summary_json_path = os.path.join(output_dir, "summary_metrics.json")

    # -----------------------------------------
    # 1) Cada abordagem vs Gold
    # -----------------------------------------

    def label_pair(pred: Optional[str], ref: Optional[str]) -> str:
        if pred is None or ref is None:
            return "UNK"
        if pred == "ACCEPT" and ref == "ACCEPT":  return "TP"
        if pred == "ACCEPT" and ref == "REJECT":  return "FP"
        if pred == "REJECT" and ref == "ACCEPT":  return "FN"
        return "TN"

    summary_rows = []

    for name, labels in active.items():
        common = sorted(set(labels) & urls_gold)
        pred   = {u: labels[u] for u in common}
        conf, N, N_acc, N_rej = compute_confusion(pred, gold_labels, common)
        m = compute_metrics(conf, N, N_acc, N_rej)
        print_metrics_block(f"{name.upper()} vs Gold", m)
        summary_rows.append({
            "abordagem":  name,
            "ref":        "gold",
            "n_common":   N,
            "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
            "Precision":  m["Precision"],
            "Recall":     m["Recall"],
            "F1":         m["F1"],
            "Accuracy":   m["Accuracy"],
            "Accept_rate":m["Accept_rate"],
            "N_ACCEPT":   m["N_ACCEPT"],
            "N_REJECT":   m["N_REJECT"],
        })

    # -----------------------------------------
    # 2) pairwise_decisions.csv
    # -----------------------------------------

    active_cols = list(active.keys())
    fieldnames  = (["url"] +
                   [f"decision_{k}" for k in active_cols] +
                   ["decision_gold"] +
                   [f"{k}_vs_gold" for k in active_cols])

    with open(pairwise_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for url in all_urls:
            dec_gold = gold_labels.get(url)
            row: dict = {"url": url}
            for k in active_cols:
                dec = active[k].get(url)
                row[f"decision_{k}"] = dec or ""
                row[f"{k}_vs_gold"]  = label_pair(dec, dec_gold)
            row["decision_gold"] = dec_gold or ""
            writer.writerow(row)

    # -----------------------------------------
    # 3) summary_metrics.csv / .json
    # -----------------------------------------

    sm_fields = ["abordagem", "ref", "n_common",
                 "TP", "FP", "FN", "TN",
                 "Precision", "Recall", "F1", "Accuracy",
                 "Accept_rate", "N_ACCEPT", "N_REJECT"]

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sm_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)


# -------------
# main()
# -------------

def load_single_run(path: str) -> tuple:  # mantido por compatibilidade legada
    """
    Carrega onto, llm e emb a partir de um único CSV gerado com --mode all.
    Retorna (onto_data, llm_data, emb_data).
    """
    onto: Dict[str, Dict[str, Optional[str]]] = {}
    llm:  Dict[str, Dict[str, Optional[str]]] = {}
    emb:  Dict[str, Dict[str, Optional[str]]] = {}

    print(f"[EVAL] Lendo run único: {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        has_onto = "decision_onto" in fields
        has_llm  = "decision_llm"  in fields
        has_emb  = "decision_emb"  in fields

        for row in reader:
            url = (row.get("url") or "").strip()
            if not url:
                continue
            if has_onto:
                onto[url] = {"decision": normalize_decision(row.get("decision_onto", ""))}
            if has_llm:
                llm[url]  = {"decision": normalize_decision(row.get("decision_llm", ""))}
            if has_emb:
                emb[url]  = {"decision": normalize_decision(row.get("decision_emb", ""))}

    return onto, llm, emb or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avalia cada abordagem do focused crawler contra o gold standard."
    )

    # Decisões por abordagem (todas opcionais individualmente, mas pelo menos uma obrigatória)
    parser.add_argument("--onto-decisions",
                        help="CSV de decisões da Ontologia.")
    parser.add_argument("--llm-decisions",
                        help="CSV de decisões do LLM/Gemini.")
    parser.add_argument("--deepseek-decisions",
                        help="CSV de decisões do DeepSeek.")
    parser.add_argument("--ollama-decisions",
                        help="CSV de decisões do Ollama/Gemma.")
    parser.add_argument("--emb-decisions",
                        help="CSV de decisões do Embedding.")
    parser.add_argument(
        "--decisions", action="append", default=[], metavar="LABEL=PATH",
        help="Variante adicional rotulada explicitamente, no formato LABEL=PATH "
             "(repetível). Usado para avaliar TODAS as combinações "
             "provider/modelo/texto representativo (ex.: "
             "llm_ollama_llama32_scholar=exp/llm_ollama_llama32_scholar/decisions_x.csv), "
             "sem se limitar à primeira variante de cada provider.",
    )

    # Gold — obrigatório
    parser.add_argument(
        "--relevance-judgments", required=True,
        help="CSV do gold standard (gerado pelo build_gold.py).",
    )
    parser.add_argument(
        "--output", default="out_eval",
        help="Diretório de saída (default: out_eval).",
    )

    args = parser.parse_args()

    gold_data = load_relevance_judgments(args.relevance_judgments)

    # Parseia --decisions LABEL=PATH (repetível)
    extra_csvs: Dict[str, str] = {}
    for item in args.decisions:
        if "=" not in item:
            raise SystemExit(f"[ERRO] --decisions inválido (esperado LABEL=PATH): {item!r}")
        label, path = item.split("=", 1)
        label, path = label.strip(), path.strip()
        if not label or not path:
            raise SystemExit(f"[ERRO] --decisions inválido (esperado LABEL=PATH): {item!r}")
        extra_csvs[label] = path

    provided = [args.onto_decisions, args.llm_decisions, args.deepseek_decisions,
                args.ollama_decisions, args.emb_decisions] + list(extra_csvs.values())
    if not any(provided):
        raise SystemExit("[ERRO] Forneça pelo menos um CSV de decisões "
                         "(--onto-decisions, --llm-decisions, --decisions LABEL=PATH, etc.).")

    onto_data     = load_decisions_from_csv(args.onto_decisions)      if args.onto_decisions     else None
    llm_data      = load_decisions_from_csv(args.llm_decisions)       if args.llm_decisions      else None
    deepseek_data = load_decisions_from_csv(args.deepseek_decisions)  if args.deepseek_decisions else None
    ollama_data   = load_decisions_from_csv(args.ollama_decisions)    if args.ollama_decisions   else None
    emb_data      = load_decisions_from_csv(args.emb_decisions)       if args.emb_decisions      else None
    extra_data    = {label: load_decisions_from_csv(path) for label, path in extra_csvs.items()}

    evaluate_all(
        gold_data,
        args.output,
        onto_data=onto_data,
        llm_data=llm_data,
        deepseek_data=deepseek_data,
        ollama_data=ollama_data,
        emb_data=emb_data,
        extra_data=extra_data,
    )

    # -----------------------------------------
    # Métricas end-to-end (Etapa 7) — por abordagem/variante
    # -----------------------------------------
    approach_csvs = {
        "onto":      args.onto_decisions,
        "gemini":    args.llm_decisions,
        "deepseek":  args.deepseek_decisions,
        "ollama":    args.ollama_decisions,
        "embedding": args.emb_decisions,
        **extra_csvs,
    }
    extended = {}
    for name, path in approach_csvs.items():
        if not path:
            continue
        rows = metrics.load_rows(path)
        extended[name] = metrics.approach_report(rows, gold_data)

    ext_path = os.path.join(args.output, "extended_metrics.json")
    with open(ext_path, "w", encoding="utf-8") as f:
        json.dump(extended, f, indent=2, ensure_ascii=False)

    print(f"\n[EVAL] Arquivos gerados em: {args.output}")
    print(f"  - pairwise_decisions.csv")
    print(f"  - summary_metrics.csv")
    print(f"  - summary_metrics.json")
    print(f"  - extended_metrics.json  (harvest_rate, pool_coverage, f1_retrieval, delta pós)\n")


if __name__ == "__main__":
    main()
