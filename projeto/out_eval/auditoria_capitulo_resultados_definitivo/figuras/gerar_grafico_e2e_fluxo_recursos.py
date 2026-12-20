#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera a figura de progressao/reconciliacao de recursos ao longo do fluxo
end-to-end do Semantic Crawler (execucao definitiva), incluindo as saidas
laterais/intermediarias identificadas na microauditoria da diferenca
7.522 -> 5.175 (SKIPPED_ROBOTS) e demais etapas.

VERSAO 4 deste script: diagrama de fluxo (fluxograma) vertical, redesenhado
para eliminar a ambiguidade visual da VERSAO 2 entre o fluxo principal
(azul) e as 4 saidas operacionais (cinza). Mudancas principais desta
versao:
  - As 4 saidas operacionais ficam dentro de uma "raia" (swimlane) visual
    propria, com fundo cinza-claro e rotulo de cabecalho, deixando
    inequivoco que formam um grupo distinto do fluxo principal.
  - Cada saida lateral se conecta ao fluxo principal por um ramo em T que
    parte do PONTO MEDIO do conector vertical entre duas caixas do fluxo
    principal (com um marcador circular no ponto de ramificacao), e nao
    mais por uma seta partindo da lateral de uma caixa -- o mesmo motivo
    visual ja usado (e mantido) na bifurcacao tematica final
    Page ACCEPT / Page REJECT, agora aplicado de forma consistente a TODAS
    as ramificacoes da figura.
  - Espacamento vertical ampliado entre as linhas do fluxo principal para
    eliminar qualquer proximidade visual entre elementos de linhas
    adjacentes.
Substitui a VERSAO 3 (barras horizontais) e a VERSAO 2 (fluxograma sem
raia), mantendo o mesmo arquivo de saida.

Fontes oficiais (unicas, somente leitura):
    coleta_definitiva_final/manifest_1787558816390.json
        -> execution_summary.{urls_discovered, urls_pre_classified,
           urls_pre_accepted, downloads_attempted, downloads_succeeded,
           pages_post_classified, pages_post_accepted}
    out_eval/e2e_resultados_finais/rodada4_efetividade_raw.json
        -> state_table.{processed_total, pre_reject, robots_skip,
           download_failed, post_failed_unavailable,
           valid_thematic_decisions, valid_page_accept, valid_page_reject,
           sum_check}
        (artefato ja persistido, calculado a partir de
        decisions_1787558816390.jsonl -- NAO reprocessado aqui)

run_id oficial: 1787558816390. A execucao anterior descartada
(coleta_definitiva/, run_id 1787555380735) NAO e lida por este script.

Nenhum valor numerico e digitado manualmente para desenhar a figura -- todos
vem dos dois artefatos acima. Os literais em EXPECTED sao usados SOMENTE nos
asserts de auditoria.

Nota sobre a inclusao de "URL REJECT (pre-download)" (2.651): este valor NAO
foi explicitamente listado no pedido original de atualizacao da figura, mas
e matematicamente necessario para que o ramo 10.173 -> 7.522 feche sem
residuo (10.173 = 7.522 + 2.651) -- omiti-lo tornaria a figura enganosa
(pareceria que 10.173 "vira" 7.522 sem nenhuma saida). O valor vem do MESMO
artefato oficial ja auditado (state_table.pre_reject), nao foi inventado
nem recalculado.

IMPORTANTE (preservado na figura e no relatorio): este grafico NAO
representa um funil causal simples de rejeicoes. Apenas a bifurcacao final
(Page ACCEPT / Page REJECT) e uma decisao TEMATICA do classificador de
Pagina. As demais saidas laterais (URL REJECT pre-download, SKIPPED_ROBOTS,
falha de download, sem decisao valida pos-download) sao saidas
OPERACIONAIS/TECNICAS, sem relacao com julgamento de relevancia tematica --
por isso ficam agrupadas em raia propria, com cor neutra (cinza), distinta
tanto do fluxo principal (azul) quanto da bifurcacao tematica final
(verde/ambar).

Nao altera nenhum artefato do projeto -- apenas sobrescreve os arquivos de
saida (mesmo nome das versoes anteriores) dentro de `figuras/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE
AUDIT_DIR = HERE.parent
PROJECT_ROOT = AUDIT_DIR.parent.parent  # <PROJECT_ROOT>

MANIFEST_PATH = PROJECT_ROOT / "coleta_definitiva_final" / "manifest_1787558816390.json"
DISCARDED_MANIFEST_PATH = PROJECT_ROOT / "coleta_definitiva" / "manifest_1787555380735.json"
RAW_JSON_PATH = PROJECT_ROOT / "out_eval" / "e2e_resultados_finais" / "rodada4_efetividade_raw.json"

PDF_PATH = OUT_DIR / "resultados_e2e_fluxo_recursos.pdf"
PNG_PATH = OUT_DIR / "resultados_e2e_fluxo_recursos.png"

EXPECTED_RUN_ID = 1787558816390

# Valores de conferencia (auditoria ja fechada) -- usados SOMENTE em
# asserts, NUNCA para desenhar a figura.
EXPECTED_MANIFEST = dict(
    urls_discovered=65096,
    urls_pre_classified=10173,
    urls_pre_accepted=7522,
    downloads_attempted=5175,
    downloads_succeeded=4223,
    pages_post_classified=3353,
    pages_post_accepted=2356,
)
EXPECTED_STATE_TABLE = dict(
    processed_total=10173,
    pre_reject=2651,
    robots_skip=2347,
    download_failed=952,
    post_failed_unavailable=870,
    valid_thematic_decisions=3353,
    valid_page_accept=2356,
    valid_page_reject=997,
    sum_check=10173,
)

# ---------------------------------------------------------------------------
# 1. Leitura dos artefatos oficiais
# ---------------------------------------------------------------------------

if not MANIFEST_PATH.exists():
    raise SystemExit(f"ERRO: manifest oficial nao encontrado em {MANIFEST_PATH}")
if not RAW_JSON_PATH.exists():
    raise SystemExit(f"ERRO: artefato de efetividade nao encontrado em {RAW_JSON_PATH}")

with MANIFEST_PATH.open(encoding="utf-8") as f:
    manifest = json.load(f)
with RAW_JSON_PATH.open(encoding="utf-8") as f:
    raw = json.load(f)

run_id = manifest.get("run_id")
exec_summary = manifest.get("execution_summary") or {}
state_table = raw.get("state_table") or {}

# ---------------------------------------------------------------------------
# 2. Validacoes obrigatorias (antes de qualquer desenho) -- identicas as
#    versoes anteriores, preservadas integralmente.
# ---------------------------------------------------------------------------

checks: list[tuple[str, bool, str]] = []

checks.append((
    "Manifest lido a partir de coleta_definitiva_final/ (execucao valida/final)",
    MANIFEST_PATH.parent.name == "coleta_definitiva_final",
    f"caminho: {MANIFEST_PATH}",
))
checks.append((
    f"run_id do manifest == {EXPECTED_RUN_ID}",
    run_id == EXPECTED_RUN_ID,
    f"encontrado: {run_id!r}",
))
checks.append((
    "Execucao anterior descartada (run_id 1787555380735) NAO foi usada como fonte",
    MANIFEST_PATH != DISCARDED_MANIFEST_PATH,
    f"fonte efetivamente lida: {MANIFEST_PATH.name}",
))
checks.append((
    "Artefato de efetividade lido de out_eval/e2e_resultados_finais/",
    RAW_JSON_PATH.parent.name == "e2e_resultados_finais",
    f"caminho: {RAW_JSON_PATH}",
))

manifest_values: dict[str, int] = {}
missing = [k for k in EXPECTED_MANIFEST if k not in exec_summary]
checks.append((
    "Todos os campos esperados presentes em manifest.execution_summary",
    len(missing) == 0,
    "OK" if not missing else f"ausentes: {missing}",
))
if missing:
    print("=== Validacao dos dados antes de desenhar ===")
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name} -- {detail}")
    raise SystemExit("Validacao falhou -- figura NAO gerada.")
for k in EXPECTED_MANIFEST:
    manifest_values[k] = int(exec_summary[k])
    checks.append((
        f"manifest.execution_summary.{k} == {EXPECTED_MANIFEST[k]}",
        manifest_values[k] == EXPECTED_MANIFEST[k],
        f"encontrado: {manifest_values[k]}",
    ))

state_values: dict[str, int] = {}
missing_st = [k for k in EXPECTED_STATE_TABLE if k not in state_table]
checks.append((
    "Todos os campos esperados presentes em rodada4_efetividade_raw.json.state_table",
    len(missing_st) == 0,
    "OK" if not missing_st else f"ausentes: {missing_st}",
))
if missing_st:
    print("=== Validacao dos dados antes de desenhar ===")
    for name, passed, detail in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {name} -- {detail}")
    raise SystemExit("Validacao falhou -- figura NAO gerada.")
for k in EXPECTED_STATE_TABLE:
    state_values[k] = int(state_table[k])
    checks.append((
        f"state_table.{k} == {EXPECTED_STATE_TABLE[k]}",
        state_values[k] == EXPECTED_STATE_TABLE[k],
        f"encontrado: {state_values[k]}",
    ))

recon_checks = [
    ("processed_total == pre_reject + robots_skip + download_failed + post_failed_unavailable + valid_thematic_decisions",
     state_values["processed_total"] ==
     state_values["pre_reject"] + state_values["robots_skip"] + state_values["download_failed"]
     + state_values["post_failed_unavailable"] + state_values["valid_thematic_decisions"]),
    ("manifest.urls_pre_classified == state_table.processed_total",
     manifest_values["urls_pre_classified"] == state_values["processed_total"]),
    ("manifest.urls_pre_accepted == robots_skip + download_failed + post_failed_unavailable + valid_thematic_decisions",
     manifest_values["urls_pre_accepted"] ==
     state_values["robots_skip"] + state_values["download_failed"]
     + state_values["post_failed_unavailable"] + state_values["valid_thematic_decisions"]),
    ("manifest.downloads_attempted == download_failed + downloads_succeeded",
     manifest_values["downloads_attempted"] == state_values["download_failed"] + manifest_values["downloads_succeeded"]),
    ("manifest.downloads_succeeded == post_failed_unavailable + valid_thematic_decisions",
     manifest_values["downloads_succeeded"] == state_values["post_failed_unavailable"] + state_values["valid_thematic_decisions"]),
    ("manifest.pages_post_classified == valid_thematic_decisions",
     manifest_values["pages_post_classified"] == state_values["valid_thematic_decisions"]),
    ("valid_thematic_decisions == valid_page_accept + valid_page_reject",
     state_values["valid_thematic_decisions"] == state_values["valid_page_accept"] + state_values["valid_page_reject"]),
    ("manifest.pages_post_accepted == state_table.valid_page_accept",
     manifest_values["pages_post_accepted"] == state_values["valid_page_accept"]),
]
for name, passed in recon_checks:
    checks.append((f"[reconciliacao] {name}", passed, "OK" if passed else "FALHA -- ver valores acima"))

all_passed = all(c[1] for c in checks)
print("=== Validacao dos dados antes de desenhar ===")
for name, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name} -- {detail}")

if not all_passed:
    raise SystemExit("Validacao falhou -- figura NAO gerada. Ver detalhes acima.")

# ---------------------------------------------------------------------------
# 3. Dados finais para desenho (apenas leitura das variaveis ja validadas)
# ---------------------------------------------------------------------------

V_DISCOVERED = manifest_values["urls_discovered"]              # 65.096
V_PRECLASS = manifest_values["urls_pre_classified"]             # 10.173
V_PREREJECT = state_values["pre_reject"]                        # 2.651  (lateral)
V_URLACCEPT = manifest_values["urls_pre_accepted"]               # 7.522
V_ROBOTS = state_values["robots_skip"]                           # 2.347  (lateral)
V_DL_ATTEMPTED = manifest_values["downloads_attempted"]           # 5.175
V_DL_FAILED = state_values["download_failed"]                     # 952   (lateral)
V_DL_SUCCESS = manifest_values["downloads_succeeded"]               # 4.223
V_POSTFAIL = state_values["post_failed_unavailable"]                 # 870   (lateral)
V_VALID = manifest_values["pages_post_classified"]                    # 3.353
V_PAGE_ACCEPT = state_values["valid_page_accept"]                      # 2.356
V_PAGE_REJECT = state_values["valid_page_reject"]                       # 997


def fmt_ptbr(v: int) -> str:
    return f"{v:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------------
# 4. Figura: fluxograma vertical com raia (swimlane) dedicada as saidas
#    operacionais, e ramos em T a partir do ponto medio dos conectores.
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

FIG_WIDTH_IN = 7.6
FIG_HEIGHT_IN = 12.6
fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=300)
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 25.5)
ax.axis("off")

COLOR_MAIN = "#4C72B0"
COLOR_MAIN_EDGE = "#2b3f61"
COLOR_SIDE = "#D9D9D9"
COLOR_SIDE_EDGE = "#6e6e6e"
COLOR_LANE_BG = "#F2F2F2"
COLOR_LANE_BORDER = "#B5B5B5"
COLOR_REJECT = "#D9A566"
COLOR_REJECT_EDGE = "#8f6a34"
COLOR_ACCEPT = "#55A868"
COLOR_ACCEPT_EDGE = "#356b41"
TEXT_DARK = "#1a1a1a"
TEXT_LIGHT = "#ffffff"
LINE_GREY = "#555555"

MAIN_CX = 3.05
MAIN_W = 5.1
MAIN_H = 1.05
SIDE_CX = 8.35
SIDE_W = 3.5
SIDE_H = 0.95


def draw_box(cx, cy, w, h, text_lines, facecolor, edgecolor, textcolor, fontsize=8.6, bold_first=True, zorder=5):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.1, edgecolor=edgecolor, facecolor=facecolor, zorder=zorder,
    )
    ax.add_patch(box)
    n = len(text_lines)
    for i, line in enumerate(text_lines):
        dy = (n - 1) / 2.0 - i
        fw = "bold" if (bold_first and i == 0) else "normal"
        fs = fontsize + (0.6 if (bold_first and i == 0) else 0.0)
        ax.text(cx, cy + dy * (h / (n + 0.6)), line, ha="center", va="center",
                fontsize=fs, fontweight=fw, color=textcolor, zorder=zorder + 1)
    return box


def straight_arrow(p_from, p_to, color=LINE_GREY, lw=1.15, mscale=11, zorder=2):
    ax.add_patch(FancyArrowPatch(p_from, p_to, arrowstyle="-|>",
                                  mutation_scale=mscale, linewidth=lw, color=color, zorder=zorder))


# --- Linhas verticais do fluxo principal, com ramo em T no ponto medio ----
# y de cada caixa do fluxo principal (espacamento ampliado em relacao a
# VERSAO 2 para eliminar qualquer proximidade visual entre linhas).
Y_DISCOVERED = 24.3
Y_PRECLASS = 21.6
Y_URLACCEPT = 18.9
Y_DL_ATTEMPT = 16.2
Y_DL_SUCCESS = 13.5
Y_VALID = 10.8
Y_FORK = 8.2          # linha da bifurcacao Page ACCEPT / Page REJECT
Y_CORPUS = 5.7

MAIN_ROWS = [
    (Y_DISCOVERED, [fmt_ptbr(V_DISCOVERED), "URLs únicas descobertas"]),
    (Y_PRECLASS, [fmt_ptbr(V_PRECLASS), "Classificadas no pré-download"]),
    (Y_URLACCEPT, [fmt_ptbr(V_URLACCEPT), "URL ACCEPT"]),
    (Y_DL_ATTEMPT, [fmt_ptbr(V_DL_ATTEMPTED), "Downloads tentados"]),
    (Y_DL_SUCCESS, [fmt_ptbr(V_DL_SUCCESS), "Downloads bem-sucedidos"]),
    (Y_VALID, [fmt_ptbr(V_VALID), "Decisões temáticas válidas"]),
]

for y, lines in MAIN_ROWS:
    draw_box(MAIN_CX, y, MAIN_W, MAIN_H, lines, COLOR_MAIN, COLOR_MAIN_EDGE, TEXT_LIGHT)

# Conectores principais + ramos em T (uma unica lista ordenada: 4
# ramificacoes operacionais, cada uma no ponto medio entre duas caixas
# consecutivas do fluxo principal).
BRANCHES = [
    (Y_PRECLASS, Y_URLACCEPT, V_PREREJECT, ["URL REJECT", "(pré-download)"]),
    (Y_URLACCEPT, Y_DL_ATTEMPT, V_ROBOTS, ["SKIPPED_ROBOTS", "(antes do download)"]),
    (Y_DL_ATTEMPT, Y_DL_SUCCESS, V_DL_FAILED, ["Falha de download"]),
    (Y_DL_SUCCESS, Y_VALID, V_POSTFAIL, ["Sem decisão temática", "válida (pós-download)"]),
]

# Conector reto simples entre o topo (descobertas) e o 2o box (sem ramo).
straight_arrow((MAIN_CX, Y_DISCOVERED - MAIN_H / 2), (MAIN_CX, Y_PRECLASS + MAIN_H / 2))

side_box_ys = []
for y_from, y_to, val, lines in BRANCHES:
    y_mid = (y_from - MAIN_H / 2 + y_to + MAIN_H / 2) / 2.0
    side_box_ys.append(y_mid)
    # trecho superior do conector: da caixa de origem ate o ponto de ramificacao
    ax.plot([MAIN_CX, MAIN_CX], [y_from - MAIN_H / 2, y_mid], color=LINE_GREY, linewidth=1.15, zorder=2)
    # trecho inferior: do ponto de ramificacao ate a caixa de destino (com seta)
    straight_arrow((MAIN_CX, y_mid), (MAIN_CX, y_to + MAIN_H / 2))
    # marcador do ponto de ramificacao
    ax.add_patch(Circle((MAIN_CX, y_mid), 0.075, facecolor=LINE_GREY, edgecolor="none", zorder=3))
    # ramo lateral ate a raia de saidas operacionais
    straight_arrow((MAIN_CX + MAIN_W / 2 + 0.35, y_mid), (SIDE_CX - SIDE_W / 2, y_mid), color="#8a8a8a", mscale=10)
    ax.plot([MAIN_CX, MAIN_CX + MAIN_W / 2 + 0.35], [y_mid, y_mid], color="#8a8a8a", linewidth=1.0, zorder=2)

# --- Raia (swimlane) das saidas operacionais/tecnicas ----------------------
lane_top = side_box_ys[0] + SIDE_H / 2 + 0.55
lane_bottom = side_box_ys[-1] - SIDE_H / 2 - 0.35
lane_left = SIDE_CX - SIDE_W / 2 - 0.35
lane_right = SIDE_CX + SIDE_W / 2 + 0.35
ax.add_patch(Rectangle((lane_left, lane_bottom), lane_right - lane_left, lane_top - lane_bottom,
                        facecolor=COLOR_LANE_BG, edgecolor=COLOR_LANE_BORDER, linewidth=1.0,
                        linestyle=(0, (4, 2)), zorder=1))
ax.text((lane_left + lane_right) / 2, lane_top - 0.32,
        "Saídas operacionais/técnicas\n(não são decisão temática)",
        ha="center", va="top", fontsize=8.0, fontweight="bold", color="#4a4a4a", zorder=2)

for (y_from, y_to, val, lines), y_mid in zip(BRANCHES, side_box_ys):
    draw_box(SIDE_CX, y_mid, SIDE_W, SIDE_H, [fmt_ptbr(val)] + lines,
             COLOR_SIDE, COLOR_SIDE_EDGE, TEXT_DARK, fontsize=7.7)

# --- Bifurcação temática final: Page ACCEPT / Page REJECT ------------------
ACCEPT_CX = MAIN_CX - 1.55
REJECT_CX = MAIN_CX + 1.55
SPLIT_W = 2.95
SPLIT_H = 1.1

y_fork_junction = Y_VALID - MAIN_H / 2 - 0.55
ax.plot([MAIN_CX, MAIN_CX], [Y_VALID - MAIN_H / 2, y_fork_junction], color=LINE_GREY, linewidth=1.15, zorder=2)
ax.add_patch(Circle((MAIN_CX, y_fork_junction), 0.075, facecolor=LINE_GREY, edgecolor="none", zorder=3))
ax.plot([ACCEPT_CX, REJECT_CX], [y_fork_junction, y_fork_junction], color=LINE_GREY, linewidth=1.15, zorder=2)
straight_arrow((ACCEPT_CX, y_fork_junction), (ACCEPT_CX, Y_FORK + SPLIT_H / 2))
straight_arrow((REJECT_CX, y_fork_junction), (REJECT_CX, Y_FORK + SPLIT_H / 2))

draw_box(ACCEPT_CX, Y_FORK, SPLIT_W, SPLIT_H,
         [fmt_ptbr(V_PAGE_ACCEPT), "Page ACCEPT", "(decisão temática)"],
         COLOR_ACCEPT, COLOR_ACCEPT_EDGE, TEXT_LIGHT, fontsize=8.3)
draw_box(REJECT_CX, Y_FORK, SPLIT_W, SPLIT_H,
         [fmt_ptbr(V_PAGE_REJECT), "Page REJECT", "(decisão temática)"],
         COLOR_REJECT, COLOR_REJECT_EDGE, TEXT_DARK, fontsize=8.3)

straight_arrow((ACCEPT_CX, Y_FORK - SPLIT_H / 2), (ACCEPT_CX, Y_CORPUS + MAIN_H / 2))
draw_box(ACCEPT_CX, Y_CORPUS, 3.5, MAIN_H,
         [fmt_ptbr(V_PAGE_ACCEPT), "Incorporadas ao corpus"],
         COLOR_ACCEPT, COLOR_ACCEPT_EDGE, TEXT_LIGHT, fontsize=8.3)

# ---------------------------------------------------------------------------
# 5. Legenda e nota metodológica
# ---------------------------------------------------------------------------

legend_y = 3.55
legend_items = [
    (COLOR_MAIN, COLOR_MAIN_EDGE, "Fluxo principal (contagem sequencial)"),
    (COLOR_SIDE, COLOR_SIDE_EDGE, "Saída operacional/técnica (não é decisão temática)"),
    (COLOR_REJECT, COLOR_REJECT_EDGE, "Page REJECT — decisão temática do classificador de Página"),
    (COLOR_ACCEPT, COLOR_ACCEPT_EDGE, "Page ACCEPT — decisão temática; incorporada ao corpus"),
]
for i, (fc, ec, label) in enumerate(legend_items):
    ly = legend_y - i * 0.58
    ax.add_patch(FancyBboxPatch((0.15, ly - 0.15), 0.32, 0.30,
                                 boxstyle="round,pad=0.01,rounding_size=0.03",
                                 linewidth=0.8, edgecolor=ec, facecolor=fc, zorder=3))
    ax.text(0.60, ly, label, ha="left", va="center", fontsize=7.5, color=TEXT_DARK, zorder=4)

note_y = 0.55
note_text = (
    "Nota: apenas a bifurcação Page ACCEPT / Page REJECT representa uma decisão temática (do classificador de\n"
    "Página). As quatro saídas agrupadas na raia à direita — URL REJECT (pré-download), SKIPPED_ROBOTS, falha de\n"
    "download e \"sem decisão temática válida\" (pós-download) — são saídas operacionais/técnicas do pipeline e\n"
    "não devem ser interpretadas como rejeição temática de conteúdo."
)
ax.text(5.2, note_y, note_text, ha="center", va="center", fontsize=7.1,
        color="#333333", style="italic", linespacing=1.5, zorder=4)

fig.tight_layout(pad=0.5)

# ---------------------------------------------------------------------------
# 6. Salvamento
# ---------------------------------------------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(PDF_PATH, format="pdf", bbox_inches="tight", facecolor="white")
fig.savefig(PNG_PATH, format="png", dpi=300, bbox_inches="tight", facecolor="white")

fig_width_final, fig_height_final = fig.get_size_inches()
print(f"\n[OK] PDF salvo em: {PDF_PATH}")
print(f"[OK] PNG salvo em: {PNG_PATH}")
print(f"Dimensoes da figura (polegadas, antes de bbox_inches='tight'): "
      f"{fig_width_final:.2f} x {fig_height_final:.2f}")
