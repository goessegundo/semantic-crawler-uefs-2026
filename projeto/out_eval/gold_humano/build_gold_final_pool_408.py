# -*- coding: utf-8 -*-
"""
Consolida o gold humano final das 408 URLs/paginas do pool completo,
a partir de:
  - concordancias_especialista_pesquisador.csv (303 casos, especialista == pesquisador)
  - anotados/divergencias_para_juiz_.xlsx       (105 casos, decisao do terceiro avaliador)

Regras:
  - PENDENTE do juiz NAO e convertido em ACCEPT/REJECT.
  - Nenhuma celula vazia e tratada como PENDENTE (gold_final so recebe ACCEPT/REJECT/PENDENTE,
    valores ja normalizados nas etapas anteriores).
  - origem_gold = 'CONCORDANCIA' ou 'JUIZ'.

Nao modifica nenhum arquivo de origem. Gera apenas:
  out_eval/gold_humano/gold_final_pool_408.csv
"""
import csv
import json
from pathlib import Path

import openpyxl

BASE = Path(__file__).resolve().parent  # out_eval/gold_humano
CONCORD_PATH = BASE / "concordancias_especialista_pesquisador.csv"
JUIZ_PATH = BASE / "anotados" / "divergencias_para_juiz_.xlsx"
SNAPSHOT_INDEX = (
    BASE.parent.parent
    / "experimento_04_pool_content_snapshot_sem_min_chars"
    / "snapshot_index.jsonl"
)
OUT_PATH = BASE / "gold_final_pool_408.csv"

VALID_LABELS = {"ACCEPT", "REJECT", "PENDENTE"}


def load_concordancias():
    rows = {}
    with open(CONCORD_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            _id = int(r["id"])
            rows[_id] = {
                "id": _id,
                "url": r["url"],
                "label_especialista": r["label_especialista"],
                "label_pesquisador": r["label_pesquisador"],
                "label_juiz": "",
                "gold_final": r["gold_preliminar"],
                "origem_gold": "CONCORDANCIA",
                "observacao_especialista": r["observacao_especialista"] or "",
                "observacao_pesquisador": r["observacao_pesquisador"] or "",
                "observacao_juiz": "",
            }
    return rows


def load_juiz():
    wb = openpyxl.load_workbook(JUIZ_PATH, data_only=True)
    ws = wb["Divergencias"]
    headers = [c.value for c in ws[1]]
    idx = {h: i for i, h in enumerate(headers)}
    rows = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        _id = int(row[idx["id"]])
        label_juiz = (row[idx["label_juiz"]] or "").strip().upper()
        rows[_id] = {
            "id": _id,
            "url": row[idx["url"]],
            "label_especialista": row[idx["label_especialista"]],
            "label_pesquisador": row[idx["label_pesquisador"]],
            "label_juiz": label_juiz,
            "gold_final": label_juiz,
            "origem_gold": "JUIZ",
            "observacao_especialista": row[idx["observacao_especialista"]] or "",
            "observacao_pesquisador": row[idx["observacao_pesquisador"]] or "",
            "observacao_juiz": row[idx["observacao_juiz"]] or "",
        }
    return rows


def load_snapshot_index():
    idx = {}
    with open(SNAPSHOT_INDEX, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            idx[d["id"]] = d["url"]
    return idx


def main():
    concord = load_concordancias()
    juiz = load_juiz()

    overlap = set(concord) & set(juiz)
    if overlap:
        raise SystemExit(f"ERRO: IDs presentes em concordancia E juiz: {sorted(overlap)}")

    merged = {}
    merged.update(concord)
    merged.update(juiz)

    snap_ids = load_snapshot_index()

    # -------- validacoes --------
    problems = []

    if len(merged) != 408:
        problems.append(f"Total de linhas = {len(merged)} (esperado 408)")

    ids = set(merged.keys())
    expected_ids = set(range(1, 409))
    if ids != expected_ids:
        faltando = expected_ids - ids
        sobrando = ids - expected_ids
        if faltando:
            problems.append(f"IDs faltando: {sorted(faltando)}")
        if sobrando:
            problems.append(f"IDs inesperados: {sorted(sobrando)}")

    urls = [r["url"] for r in merged.values()]
    if len(set(urls)) != len(urls):
        problems.append("Existem URLs duplicadas no gold final")

    for _id, r in merged.items():
        if r["gold_final"] not in VALID_LABELS:
            problems.append(f"id={_id}: gold_final invalido/vazio = {r['gold_final']!r}")
        if snap_ids.get(_id) != r["url"]:
            problems.append(
                f"id={_id}: URL do gold ({r['url']!r}) != URL do snapshot_index ({snap_ids.get(_id)!r})"
            )

    from collections import Counter

    dist = Counter(r["gold_final"] for r in merged.values())

    if dist.get("ACCEPT", 0) != 129:
        problems.append(f"ACCEPT = {dist.get('ACCEPT', 0)} (esperado 129)")
    if dist.get("REJECT", 0) != 180:
        problems.append(f"REJECT = {dist.get('REJECT', 0)} (esperado 180)")
    if dist.get("PENDENTE", 0) != 99:
        problems.append(f"PENDENTE = {dist.get('PENDENTE', 0)} (esperado 99)")

    if problems:
        print("=== INCONSISTENCIAS ENCONTRADAS (gold_final NAO gerado) ===")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)

    # -------- grava saida --------
    fieldnames = [
        "id",
        "url",
        "label_especialista",
        "label_pesquisador",
        "label_juiz",
        "gold_final",
        "origem_gold",
        "observacao_especialista",
        "observacao_pesquisador",
        "observacao_juiz",
    ]
    with open(OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for _id in sorted(merged):
            w.writerow(merged[_id])

    print("=== gold_final_pool_408.csv gerado com sucesso ===")
    print(f"Total: {len(merged)}")
    print(f"Distribuicao gold_final: {dict(dist)}")
    print(f"Origem: {Counter(r['origem_gold'] for r in merged.values())}")
    print(f"Arquivo: {OUT_PATH}")


if __name__ == "__main__":
    main()
