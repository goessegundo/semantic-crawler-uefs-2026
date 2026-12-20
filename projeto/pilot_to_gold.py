#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converte a planilha de calibração anotada (calibracao_piloto.xlsx, aba 'Anotação')
no CSV de gold usado pelo threshold_sensitivity.py.

Uso:
  python pilot_to_gold.py --input calibracao_piloto.xlsx --output pilot_gold.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="calibracao_piloto.xlsx")
    p.add_argument("--output", default="pilot_gold.csv")
    a = p.parse_args()

    wb = load_workbook(a.input, read_only=True, data_only=True)
    ws = wb["Anotação"]

    rows = ws.iter_rows(min_row=2, values_only=True)
    n_total = n_lbl = 0
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url", "final_label"])
        w.writeheader()
        for row in rows:
            if not row or not row[0]:
                continue
            url = str(row[0]).strip()
            label = (str(row[1]).strip().upper() if len(row) > 1 and row[1] else "")
            n_total += 1
            if label in ("ACCEPT", "REJECT"):
                w.writerow({"url": url, "final_label": label})
                n_lbl += 1

    print(f"[PILOT] Gold de calibração salvo: {Path(a.output).resolve()}")
    print(f"[PILOT] Anotadas: {n_lbl}/{n_total} URLs (em branco são ignoradas).")
    if n_lbl == 0:
        print("[PILOT] AVISO: nenhuma URL anotada — preencha a coluna 'label' na aba 'Anotação'.")


if __name__ == "__main__":
    main()
