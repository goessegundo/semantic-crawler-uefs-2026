#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera a planilha de CALIBRAÇÃO (anotada pelo pesquisador) a partir do experimento
piloto (ontologia + embedding). Serve como conjunto de DESENVOLVIMENTO (dev) para
calibrar os limiares — separado do gold final que o especialista anotará.

Importante: os scores NÃO são mostrados, para não enviesar o julgamento humano.

Uso:
  python make_pilot_sheet.py --experiment-dir experimento_pilot --seeds seeds.txt \
      --output calibracao_piloto.xlsx
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlparse

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

AZUL_ESC, AZUL_MED, CINZA, AMARELO = "1F3864", "2E75B6", "F2F2F2", "FFF2CC"
thin = Side(style="thin", color="BFBFBF")


def _border():
    return Border(left=thin, right=thin, top=thin, bottom=thin)


def read_seeds(path: Path) -> set:
    seeds = set()
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                seeds.add(s.split(",")[0].strip())
    return seeds


def tipo_dominio(url: str) -> str:
    d = urlparse(url).netloc.lower()
    mapa = {
        "gov.br": "Governamental", "leg.br": "Governamental", "planalto": "Governamental",
        "scielo": "Acadêmico", "ncbi": "Acadêmico", "doi.org": "Acadêmico",
        "emnuvens": "Acadêmico", "mackenzie": "Acadêmico", "edu.br": "Educacional",
        "facebook": "Rede Social", "instagram": "Rede Social", "youtube": "Rede Social",
        "twitter": "Rede Social", "linkedin": "Rede Social", "whatsapp": "Rede Social",
        "org.br": "Associação/ONG", "drauzio": "Saúde/Clínico", "tuasaude": "Saúde/Clínico",
        "einstein": "Saúde/Clínico", "globo": "Mídia", "folha": "Mídia", "uol": "Mídia",
        "estadao": "Mídia", "ebc": "Mídia",
    }
    for k, v in mapa.items():
        if k in d:
            return v
    return "Outros"


def collect_pool(exp_dir: Path):
    """Une as URLs das abordagens do piloto, com profundidade mínima."""
    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    pool: dict = {}
    for key, info in manifest.get("approaches", {}).items():
        csv_path = info.get("decisions_csv")
        if not csv_path or not Path(csv_path).exists():
            continue
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                url = (row.get("url") or "").strip()
                if not url:
                    continue
                # Fora de escopo (idioma) não entra na planilha de anotação.
                if (row.get("in_scope") or "").strip().lower() == "false":
                    continue
                depth = int(row.get("depth") or 0)
                if url not in pool:
                    pool[url] = {"depth": depth, "by": set()}
                pool[url]["depth"] = min(pool[url]["depth"], depth)
                pool[url]["by"].add(key)
    return pool


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-dir", default="experimento_pilot")
    p.add_argument("--seeds", default="seeds.txt")
    p.add_argument("--output", default="calibracao_piloto.xlsx")
    p.add_argument("--role", choices=["pesquisador", "especialista"], default="pesquisador",
                   help="pesquisador=calibração (dev); especialista=gold final.")
    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    seeds = read_seeds(Path(a.seeds))
    pool = collect_pool(exp_dir)

    # Ordena: seeds primeiro, depois descobertas; dentro de cada grupo, por URL.
    rows = sorted(pool.items(), key=lambda kv: (kv[0] not in seeds, kv[0]))

    wb = Workbook()

    # ── Instruções ────────────────────────────────────────────────────────────
    ins = wb.active
    ins.title = "Instruções"
    ins.column_dimensions["A"].width = 100
    def _cell(ws, r, txt, bold=False, size=11, color="000000", bg=None, wrap=True):
        c = ws.cell(row=r, column=1, value=txt)
        c.font = Font(name="Arial", bold=bold, size=size, color=color)
        c.alignment = Alignment(vertical="center", wrap_text=wrap)
        if bg:
            c.fill = PatternFill("solid", start_color=bg)
        return c
    is_esp = (a.role == "especialista")
    titulo = ("ANOTAÇÃO DE RELEVÂNCIA — Especialista (conjunto de referência / gold)"
              if is_esp else
              "CALIBRAÇÃO DE LIMIARES — Anotação do Pesquisador (conjunto de desenvolvimento)")
    objetivo = ("Objetivo: anotar cada URL quanto à relevância para TEA. Sua anotação, "
                "consolidada com a de outro avaliador (divergências → árbitro), forma o "
                "conjunto de referência (gold) que avalia as abordagens." if is_esp else
                "Objetivo: anotar esta AMOSTRA (piloto) para calibrar os limiares da ontologia "
                "e do embedding. NÃO é o gold final (que o especialista anotará depois).")

    _cell(ins, 1, titulo, bold=True, size=14, color="FFFFFF", bg=AZUL_ESC)
    ins.row_dimensions[1].height = 30
    _cell(ins, 3, objetivo, bg=CINZA)
    ins.row_dimensions[3].height = 45
    _cell(ins, 5, "Critério de relevância (fonte única: CRITERIO_RELEVANCIA.md):", bold=True)
    _cell(ins, 6, "• ACCEPT — a página trata de forma SUBSTANTIVA de TEA (define, explica, discute, "
                  "relata ou apresenta pesquisa/dados).", bg="E2EFDA")
    _cell(ins, 7, "• REJECT — menção apenas incidental; assunto predominantemente diverso; "
                  "navegação/busca/índice/lista de links; publicidade sem conteúdo. "
                  "A mera palavra 'autismo/TEA' não basta.", bg="FCE4D6")
    _cell(ins, 8, "• EM BRANCO (PENDENTE) — quando NÃO for possível julgar o conteúdo.", bg=CINZA)
    ins.row_dimensions[7].height = 30

    _cell(ins, 10, "ATENÇÃO — indisponibilidade técnica NÃO é REJECT. Página com erro, "
                   "bloqueada, indisponível, aviso temporário (ex.: legislação eleitoral), placeholder "
                   "ou vazia → deixe EM BRANCO (PENDENTE). REJECT é só para conteúdo VISÍVEL e off-topic. "
                   "(Coerente com o pipeline: falha técnica nunca vira REJECT.)",
          bold=True, bg=AMARELO)
    ins.row_dimensions[10].height = 62

    _cell(ins, 12, "Como preencher: abra a URL (coluna A), leia o CONTEÚDO PRINCIPAL e marque "
                   "ACCEPT/REJECT na coluna 'label' (menu suspenso), ou deixe em branco. "
                   "Anote o que você consegue observar.", bg=CINZA)
    ins.row_dimensions[12].height = 40
    _cell(ins, 14, f"Total a anotar: {len(rows)} URLs  |  Seeds: {sum(1 for u,_ in rows if u in seeds)}  "
                   f"|  Descobertas: {sum(1 for u,_ in rows if u not in seeds)}", bold=True)
    ins.sheet_view.showGridLines = False

    # ── Anotação ──────────────────────────────────────────────────────────────
    ws = wb.create_sheet("Anotação")
    headers = ["url", "label", "tipo", "profundidade", "origem"]
    widths = [90, 14, 20, 12, 14]
    for col, (h, w) in enumerate(zip(headers, widths), 1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = Font(name="Arial", bold=True, size=11, color="FFFFFF")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.fill = PatternFill("solid", start_color=AZUL_ESC)
        ws.column_dimensions[get_column_letter(col)].width = w
    ws.row_dimensions[1].height = 24

    dv = DataValidation(type="list", formula1='"ACCEPT,REJECT"', allow_blank=True)
    dv.sqref = "B2:B5000"
    ws.add_data_validation(dv)

    r = 2
    for url, info in rows:
        is_seed = url in seeds
        c_url = ws.cell(row=r, column=1, value=url)
        c_url.hyperlink = url
        c_url.font = Font(name="Arial", size=10, color="1155CC", underline="single")
        c_url.border = _border()
        c_lbl = ws.cell(row=r, column=2)
        c_lbl.fill = PatternFill("solid", start_color=AMARELO)
        c_lbl.alignment = Alignment(horizontal="center")
        c_lbl.border = _border()
        for col, val in ((3, tipo_dominio(url)), (4, f"depth {info['depth']}"),
                         (5, "Seed" if is_seed else "Descoberta")):
            cc = ws.cell(row=r, column=col, value=val)
            cc.font = Font(name="Arial", size=9, color="595959")
            cc.alignment = Alignment(horizontal="center")
            cc.border = _border()
        r += 1

    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False

    out = Path(a.output)
    wb.save(out)
    print(f"[PILOT] Planilha de calibração: {out.resolve()}")
    print(f"[PILOT] URLs para anotar: {len(rows)}  "
          f"(seeds={sum(1 for u,_ in rows if u in seeds)}, "
          f"descobertas={sum(1 for u,_ in rows if u not in seeds)})")


if __name__ == "__main__":
    main()
