#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o grafico comparativo de Precision/Recall/F1 dos 13 cenarios de uso da
classificacao de PAGINA, conjunto principal (FULL).

Fonte oficial (unica, somente leitura), CANONICA para metricas tematicas de
Pagina, conforme instrucao explicita desta rodada:
    out_eval/metricas_conteudo_408/thematic_metrics.csv

Nenhum valor numerico de metrica e digitado manualmente neste script -- todos
vem do CSV. Os unicos literais manuais sao os valores de CONFERENCIA usados
nos asserts de validacao (para detectar divergencia entre o CSV e a auditoria
ja fechada) e o mapeamento abordagem -> nome de exibicao academico (rotulo de
texto, nao dado numerico).

Nao recalcula nenhuma metrica a partir de predicoes. Nao altera o CSV de
origem nem qualquer outro artefato do projeto -- apenas cria (se necessario)
o diretorio `figuras/` e os arquivos de saida nele.

Linguagem visual mantida coerente com a Figura 1 (URL):
mesmas 3 series (Precision/F1/Recall), mesmas cores, mesma orientacao
horizontal, mesmo estilo de grade/legenda/fonte.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE  # out_eval/auditoria_capitulo_resultados_definitivo/figuras/
AUDIT_DIR = HERE.parent  # out_eval/auditoria_capitulo_resultados_definitivo/
PROJECT_ROOT = AUDIT_DIR.parent.parent  # <PROJECT_ROOT>

CSV_PATH = PROJECT_ROOT / "out_eval" / "metricas_conteudo_408" / "thematic_metrics.csv"

PDF_PATH = OUT_DIR / "resultados_pagina_precision_recall_f1.pdf"
PNG_PATH = OUT_DIR / "resultados_pagina_precision_recall_f1.png"
VALIDATION_PATH = AUDIT_DIR / "VALIDACAO_GRAFICO_PAGINA_PRINCIPAL.md"

# ---------------------------------------------------------------------------
# Mapeamento abordagem (coluna "abordagem" do CSV) -> nome de exibicao
# academico (rotulo de texto, nao dado numerico) -- mesma convencao da
# Figura 1 (URL).
# ---------------------------------------------------------------------------

DISPLAY_NAME = {
    "onto": "Ontologia",
    "llm_deepseek_representativo_google_geral": "DeepSeek + Google Geral",
    "llm_deepseek_representativo_google_scholar": "DeepSeek + Google Scholar",
    "llm_deepseek_representativo_ontologia": "DeepSeek + Ontologia",
    "llm_gemini_representativo_google_geral": "Gemini + Google Geral",
    "llm_gemini_representativo_google_scholar": "Gemini + Google Scholar",
    "llm_gemini_representativo_ontologia": "Gemini + Ontologia",
    "llm_ollama_gemma2_representativo_google_geral": "Gemma + Google Geral",
    "llm_ollama_gemma2_representativo_google_scholar": "Gemma + Google Scholar",
    "llm_ollama_gemma2_representativo_ontologia": "Gemma + Ontologia",
    "emb_representativo_google_geral": "MiniLM + Google Geral",
    "emb_representativo_google_scholar": "MiniLM + Google Scholar",
    "emb_representativo_ontologia": "MiniLM + Ontologia",
}

# Ordem oficial ja auditada (F1 decrescente) -- usada apenas para CONFERIR
# que a ordenacao lida/calculada a partir do CSV bate com a ordem aprovada
# (inclui o ponto de atencao DeepSeek+Ontologia 0.9231 antes de
# Gemini+Google Scholar 0.9224).
EXPECTED_ORDER_ABORDAGENS = [
    "llm_deepseek_representativo_google_scholar",
    "llm_deepseek_representativo_google_geral",
    "llm_deepseek_representativo_ontologia",
    "llm_gemini_representativo_google_scholar",
    "llm_gemini_representativo_google_geral",
    "llm_gemini_representativo_ontologia",
    "emb_representativo_ontologia",
    "emb_representativo_google_scholar",
    "onto",
    "llm_ollama_gemma2_representativo_ontologia",
    "emb_representativo_google_geral",
    "llm_ollama_gemma2_representativo_google_scholar",
    "llm_ollama_gemma2_representativo_google_geral",
]

# Valores de conferencia (auditoria ja fechada) -- usados SOMENTE em asserts,
# NUNCA para desenhar o grafico.
EXPECTED = {
    "llm_deepseek_representativo_google_scholar": dict(N=274, Precision=0.9417, Recall=0.9238, F1=0.9327),
    "llm_deepseek_representativo_google_geral": dict(N=274, Precision=0.9327, Recall=0.9238, F1=0.9282),
    "llm_deepseek_representativo_ontologia": dict(N=274, Precision=0.9320, Recall=0.9143, F1=0.9231),
    "llm_gemini_representativo_google_scholar": dict(N=274, Precision=0.8860, Recall=0.9619, F1=0.9224),
    "llm_gemini_representativo_google_geral": dict(N=274, Precision=0.8783, Recall=0.9619, F1=0.9182),
    "llm_gemini_representativo_ontologia": dict(N=274, Precision=0.8850, Recall=0.9524, F1=0.9174),
    "emb_representativo_ontologia": dict(N=274, Precision=0.8667, Recall=0.7429, F1=0.8000),
    "emb_representativo_google_scholar": dict(N=274, Precision=0.8462, Recall=0.7333, F1=0.7857),
    "onto": dict(N=274, Precision=0.6774, Recall=0.8000, F1=0.7336),
    "llm_ollama_gemma2_representativo_ontologia": dict(N=231, Precision=0.4659, Recall=1.0000, F1=0.6357),
    "emb_representativo_google_geral": dict(N=274, Precision=0.8929, Recall=0.4762, F1=0.6211),
    "llm_ollama_gemma2_representativo_google_scholar": dict(N=227, Precision=0.4413, Recall=0.9875, F1=0.6100),
    "llm_ollama_gemma2_representativo_google_geral": dict(N=226, Precision=0.4231, Recall=0.9872, F1=0.5923),
}

EXPECTED_N_CENARIOS = 13
EXPECTED_MAX_F1_ABORDAGEM = "llm_deepseek_representativo_google_scholar"
GEMMA_N_ESPERADO = {
    "llm_ollama_gemma2_representativo_ontologia": 231,
    "llm_ollama_gemma2_representativo_google_scholar": 227,
    "llm_ollama_gemma2_representativo_google_geral": 226,
}
N_PADRAO_ESPERADO = 274

# ---------------------------------------------------------------------------
# 1. Leitura do CSV oficial
# ---------------------------------------------------------------------------

def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [r for r in reader if r.get("abordagem")]


rows = load_rows(CSV_PATH)

for r in rows:
    r["N"] = int(r["n_eligible"])
    r["Precision"] = float(r["Precision"])
    r["Recall"] = float(r["Recall"])
    r["F1"] = float(r["F1"])

by_abordagem = {r["abordagem"]: r for r in rows}

# ---------------------------------------------------------------------------
# 2. Validacoes obrigatorias (antes de qualquer desenho)
# ---------------------------------------------------------------------------

checks: list[tuple[str, bool, str]] = []

checks.append((
    "Existem exatamente 13 cenarios",
    len(rows) == EXPECTED_N_CENARIOS,
    f"encontrados: {len(rows)}",
))

missing_cols = [c for c in ("Precision", "Recall", "F1") if any(c not in r for r in rows)]
checks.append((
    "Colunas Precision, Recall e F1 presentes em todas as linhas",
    len(missing_cols) == 0,
    "OK" if not missing_cols else f"colunas ausentes: {missing_cols}",
))

# Correspondencia dos N: 274 para os 10 cenarios sem timeout adicional;
# 231/227/226 para Gemma Ontologia/Scholar/Geral.
n_mismatches = []
for r in rows:
    aid = r["abordagem"]
    expected_n = GEMMA_N_ESPERADO.get(aid, N_PADRAO_ESPERADO)
    if r["N"] != expected_n:
        n_mismatches.append(f"{aid}: N={r['N']} esperado={expected_n}")
checks.append((
    "N=274 para os 10 cenarios sem timeout adicional; N=231/227/226 para Gemma Ontologia/Scholar/Geral",
    len(n_mismatches) == 0,
    "OK" if not n_mismatches else "; ".join(n_mismatches),
))

out_of_range = []
for r in rows:
    for m in ("Precision", "Recall", "F1"):
        if not (0.0 <= r[m] <= 1.0):
            out_of_range.append(f"{r['abordagem']}.{m}={r[m]}")
checks.append((
    "Nenhuma metrica fora do intervalo [0,1]",
    len(out_of_range) == 0,
    "OK" if not out_of_range else "; ".join(out_of_range),
))

rows_sorted = sorted(rows, key=lambda r: r["F1"], reverse=True)
f1_sequence = [r["F1"] for r in rows_sorted]
strictly_decreasing_or_equal = all(f1_sequence[i] >= f1_sequence[i + 1] for i in range(len(f1_sequence) - 1))
checks.append((
    "Ordem final e (nao-crescente) por F1 decrescente",
    strictly_decreasing_or_equal,
    "OK" if strictly_decreasing_or_equal else "sequencia de F1 nao ordenada corretamente",
))

order_found = [r["abordagem"] for r in rows_sorted]
checks.append((
    "Ordem por F1 bate com a ordem oficial ja auditada (13 cenarios)",
    order_found == EXPECTED_ORDER_ABORDAGENS,
    "ordem encontrada: " + ", ".join(DISPLAY_NAME.get(a, a) for a in order_found),
))

idx_deepseek_onto = order_found.index("llm_deepseek_representativo_ontologia")
idx_gemini_scholar = order_found.index("llm_gemini_representativo_google_scholar")
checks.append((
    "DeepSeek + Ontologia (F1=0,9231) aparece ANTES de Gemini + Google Scholar (F1=0,9224)",
    idx_deepseek_onto < idx_gemini_scholar,
    f"posicao DeepSeek+Ontologia={idx_deepseek_onto+1}  "
    f"posicao Gemini+Google Scholar={idx_gemini_scholar+1}  "
    f"F1 DeepSeek+Ontologia={by_abordagem['llm_deepseek_representativo_ontologia']['F1']:.4f}  "
    f"F1 Gemini+Google Scholar={by_abordagem['llm_gemini_representativo_google_scholar']['F1']:.4f}",
))

mismatches = []
for aid, expected in EXPECTED.items():
    r = by_abordagem.get(aid)
    if r is None:
        mismatches.append(f"{aid}: AUSENTE no CSV")
        continue
    if r["N"] != expected["N"]:
        mismatches.append(f"{aid}.N: CSV={r['N']} esperado={expected['N']}")
    for m in ("Precision", "Recall", "F1"):
        if round(r[m], 4) != expected[m]:
            mismatches.append(f"{aid}.{m}: CSV={r[m]:.4f} esperado={expected[m]:.4f}")
checks.append((
    "Valores lidos do CSV batem com os valores de conferencia (4 casas)",
    len(mismatches) == 0,
    "OK" if not mismatches else "; ".join(mismatches),
))

checks.append((
    "Maior F1 = DeepSeek + Google Scholar (0,9327)",
    rows_sorted[0]["abordagem"] == EXPECTED_MAX_F1_ABORDAGEM and round(rows_sorted[0]["F1"], 4) == 0.9327,
    f"encontrado: {DISPLAY_NAME[rows_sorted[0]['abordagem']]} F1={rows_sorted[0]['F1']:.4f}",
))

all_passed = all(c[1] for c in checks)
print("=== Validacao dos dados antes de desenhar ===")
for name, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name} -- {detail}")

if not all_passed:
    raise SystemExit("Validacao falhou -- grafico NAO gerado. Ver detalhes acima.")

# ---------------------------------------------------------------------------
# 3. Preparacao dos dados para o grafico (ordem = rows_sorted, F1 desc)
# ---------------------------------------------------------------------------

labels = [DISPLAY_NAME[r["abordagem"]] for r in rows_sorted]
precision_vals = [r["Precision"] for r in rows_sorted]
recall_vals = [r["Recall"] for r in rows_sorted]
f1_vals = [r["F1"] for r in rows_sorted]

n = len(rows_sorted)
y_pos = list(range(n))[::-1]  # rank 1 no topo, mesma convencao da Figura 1

# ---------------------------------------------------------------------------
# 4. Grafico: barras horizontais agrupadas -- mesma linguagem visual da
#    Figura 1 (URL): mesmas cores, mesma disposicao Precision/F1/Recall,
#    mesmo estilo de eixos/grade/legenda/fonte.
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,   # fontes embutidas como texto real, Overleaf-friendly
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

FIG_WIDTH_IN = 7.0
FIG_HEIGHT_IN = 8.6
fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=300)

bar_height = 0.26

color_precision = "#4C72B0"  # identico a Figura 1
color_recall = "#DD8452"     # identico a Figura 1
color_f1 = "#55A868"         # identico a Figura 1

offsets = {
    "Precision": bar_height,
    "F1": 0.0,
    "Recall": -bar_height,
}

ax.barh([y + offsets["Precision"] for y in y_pos], precision_vals,
        height=bar_height, color=color_precision, edgecolor="#2b2b2b",
        linewidth=0.4, label="Precision", zorder=3)
ax.barh([y + offsets["Recall"] for y in y_pos], recall_vals,
        height=bar_height, color=color_recall, edgecolor="#2b2b2b",
        linewidth=0.4, label="Recall", zorder=3)
ax.barh([y + offsets["F1"] for y in y_pos], f1_vals,
        height=bar_height, color=color_f1, edgecolor="#2b2b2b",
        linewidth=0.4, label="F1", zorder=3)

# Rotulo numerico SOMENTE na barra de F1 (3 casas, virgula decimal) --
# Precision/Recall nao sao rotulados, mesma politica de legibilidade da
# Figura 1; a tabela auditada ja contem os valores exatos.
for y, val in zip(y_pos, f1_vals):
    val_str = f"{val:.3f}".replace(".", ",")
    ax.text(
        val + 0.012, y + offsets["F1"], val_str,
        va="center", ha="left", fontsize=8.3, color="#1a1a1a", zorder=4,
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=9.3)
ax.set_ylim(-1.0, n)
ax.set_xlim(0.0, 1.0)
ax.set_xlabel("Valor da métrica")
ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _pos: f"{v:.1f}".replace(".", ",")))

ax.grid(axis="x", which="major", color="#cccccc", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

# Legenda compacta, ordem visual das barras (Precision, F1, Recall) --
# identica a Figura 1.
handles, legend_labels = ax.get_legend_handles_labels()
order_map = {"Precision": 0, "F1": 1, "Recall": 2}
handles_labels_sorted = sorted(zip(handles, legend_labels), key=lambda hl: order_map[hl[1]])
ax.legend(
    [h for h, _ in handles_labels_sorted],
    [l for _, l in handles_labels_sorted],
    loc="lower right", frameon=True, framealpha=0.9, edgecolor="#999999",
    fontsize=9.0, borderpad=0.6,
)

fig.tight_layout(pad=1.1)

# ---------------------------------------------------------------------------
# 5. Salvamento
# ---------------------------------------------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)

fig.savefig(PDF_PATH, format="pdf", bbox_inches="tight", facecolor="white")
fig.savefig(PNG_PATH, format="png", dpi=300, bbox_inches="tight", facecolor="white")

fig_width_final, fig_height_final = fig.get_size_inches()

print(f"\n[OK] PDF salvo em: {PDF_PATH}")
print(f"[OK] PNG salvo em: {PNG_PATH}")
print(f"Dimensoes da figura (polegadas, antes de bbox_inches='tight'): "
      f"{fig_width_final:.2f} x {fig_height_final:.2f}")

# ---------------------------------------------------------------------------
# 6. Relatorio de validacao
# ---------------------------------------------------------------------------

lines = []
lines.append("# Validação do Gráfico — Página, Conjunto Principal (Precision/Recall/F1)")
lines.append("")
lines.append(f"**Arquivo-fonte efetivamente lido**: `{CSV_PATH.relative_to(PROJECT_ROOT)}` "
             "(fonte canônica das métricas temáticas de Página, conforme instrução desta rodada)")
lines.append("")
lines.append(f"**Quantidade de cenários encontrados**: {len(rows)}")
lines.append("")
lines.append("## Ordem final (F1 decrescente) e valores lidos do CSV")
lines.append("")
lines.append("| # | Cenário | N | Precision | Recall | F1 |")
lines.append("|--:|---|--:|--:|--:|--:|")
for i, r in enumerate(rows_sorted, start=1):
    lines.append(
        f"| {i} | {DISPLAY_NAME[r['abordagem']]} | {r['N']} | "
        f"{r['Precision']:.4f} | {r['Recall']:.4f} | {r['F1']:.4f} |"
    )
lines.append("")
lines.append(
    "**Nota metodológica preservada, não oculta**: os cenários Gemma têm N reduzido "
    "em relação aos demais 10 (N=274) devido a timeouts de classificação LLM (600s) — "
    "Gemma + Ontologia N=231, Gemma + Google Scholar N=227, Gemma + Google Geral N=226. "
    "Os valores de N não foram inseridos nos rótulos do eixo (conforme instrução, para "
    "evitar poluição visual) — ficam explícitos apenas nesta tabela e na legenda/caption "
    "LaTeX da dissertação."
)
lines.append("")
lines.append("## Checks executados")
lines.append("")
for name, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    lines.append(f"- **[{status}]** {name} — {detail}")
lines.append("")
lines.append("## Confirmação de correspondência CSV → gráfico")
lines.append("")
lines.append(
    "Todos os valores plotados (Precision, Recall, F1, N) foram lidos diretamente de "
    f"`{CSV_PATH.name}` via `csv.DictReader`, sem edição manual. Os literais numéricos "
    "presentes no script (dicionário `EXPECTED`) são usados exclusivamente nos checks de "
    "validação acima, nunca para desenhar as barras — confirmado pelo check "
    "\"Valores lidos do CSV batem com os valores de conferência (4 casas)\", que passou (`PASS`)."
)
lines.append("")
lines.append("## Dimensões finais da figura")
lines.append("")
lines.append(f"- Largura x altura (polegadas): {fig_width_final:.2f} x {fig_height_final:.2f}")
lines.append("- Resolução PNG: 300 dpi")
lines.append("- PDF: vetorial, fontes embutidas como texto (`pdf.fonttype = 42`)")
lines.append("- Fundo: branco")
lines.append("")
lines.append("## Formatos gerados")
lines.append("")
lines.append(f"- `{PDF_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{PNG_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{Path(__file__).resolve().relative_to(AUDIT_DIR)}` (script gerador)")
lines.append("")
lines.append(
    "Nenhum artefato pré-existente do projeto foi alterado. Apenas o diretório "
    "`figuras/` (já existente) e os arquivos acima foram criados/adicionados."
)

VALIDATION_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"[OK] Relatório de validação salvo em: {VALIDATION_PATH}")
