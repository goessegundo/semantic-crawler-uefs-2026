#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o grafico comparativo de Precision/Recall/F1 dos 13 cenarios de uso da
classificacao de URL, conjunto principal (FULL, N=309).

Fonte oficial (unica, somente leitura):
    out_eval/auditoria_capitulo_resultados_definitivo/TABELA_URL_PRINCIPAL.csv

Nenhum valor numerico de metrica e digitado manualmente neste script -- todos
vem do CSV. Os unicos literais manuais sao os valores de CONFERENCIA usados
nos asserts de validacao (para detectar divergencia entre o CSV e a auditoria
ja fechada) e o mapeamento approach_id -> nome de exibicao academico (rotulo
de texto, nao dado numerico).

Nao recalcula nenhuma metrica a partir de predicoes. Nao altera o CSV de
origem nem qualquer outro artefato do projeto -- apenas cria (se necessario)
o diretorio `figuras/` e os arquivos de saida nele.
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
CSV_PATH = AUDIT_DIR / "TABELA_URL_PRINCIPAL.csv"

PDF_PATH = OUT_DIR / "resultados_url_precision_recall_f1.pdf"
PNG_PATH = OUT_DIR / "resultados_url_precision_recall_f1.png"
VALIDATION_PATH = AUDIT_DIR / "VALIDACAO_GRAFICO_URL.md"

# ---------------------------------------------------------------------------
# Mapeamento approach_id -> nome de exibicao academico (rotulo, nao dado)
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

# Ordem oficial ja auditada (F1 decrescente), por approach_id -- usada apenas
# para CONFERIR que a ordenacao por F1 lida do CSV bate com a ordem aprovada.
EXPECTED_ORDER_APPROACH_IDS = [
    "llm_deepseek_representativo_google_geral",
    "llm_deepseek_representativo_ontologia",
    "llm_deepseek_representativo_google_scholar",
    "llm_ollama_gemma2_representativo_ontologia",
    "llm_ollama_gemma2_representativo_google_scholar",
    "llm_gemini_representativo_ontologia",
    "llm_gemini_representativo_google_scholar",
    "llm_gemini_representativo_google_geral",
    "llm_ollama_gemma2_representativo_google_geral",
    "emb_representativo_ontologia",
    "emb_representativo_google_geral",
    "emb_representativo_google_scholar",
    "onto",
]

# Valores de conferencia (auditoria ja fechada) -- usados SOMENTE em asserts,
# nunca para desenhar o grafico (o grafico usa exclusivamente os valores lidos
# do CSV).
EXPECTED_F1 = {
    "llm_deepseek_representativo_google_geral": 0.7687,
    "llm_deepseek_representativo_ontologia": 0.7677,
    "llm_deepseek_representativo_google_scholar": 0.7672,
    "llm_ollama_gemma2_representativo_ontologia": 0.7273,
    "llm_ollama_gemma2_representativo_google_scholar": 0.7254,
    "llm_gemini_representativo_ontologia": 0.7155,
    "llm_gemini_representativo_google_scholar": 0.7115,
    "llm_gemini_representativo_google_geral": 0.7095,
    "llm_ollama_gemma2_representativo_google_geral": 0.6877,
    "emb_representativo_ontologia": 0.6146,
    "emb_representativo_google_geral": 0.6056,
    "emb_representativo_google_scholar": 0.6029,
    "onto": 0.5891,
}
EXPECTED_PRECISION = {
    "llm_deepseek_representativo_google_geral": 0.6629,
    "llm_deepseek_representativo_ontologia": 0.6575,
    "llm_deepseek_representativo_google_scholar": 0.6648,
    "llm_ollama_gemma2_representativo_ontologia": 0.6429,
    "llm_ollama_gemma2_representativo_google_scholar": 0.6446,
    "llm_gemini_representativo_ontologia": 0.5619,
    "llm_gemini_representativo_google_scholar": 0.5570,
    "llm_gemini_representativo_google_geral": 0.5546,
    "llm_ollama_gemma2_representativo_google_geral": 0.5798,
    "emb_representativo_ontologia": 0.4484,
    "emb_representativo_google_geral": 0.4508,
    "emb_representativo_google_scholar": 0.4409,
    "onto": 0.4247,
}
EXPECTED_RECALL = {
    "llm_deepseek_representativo_google_geral": 0.9147,
    "llm_deepseek_representativo_ontologia": 0.9225,
    "llm_deepseek_representativo_google_scholar": 0.9070,
    "llm_ollama_gemma2_representativo_ontologia": 0.8372,
    "llm_ollama_gemma2_representativo_google_scholar": 0.8295,
    "llm_gemini_representativo_ontologia": 0.9845,
    "llm_gemini_representativo_google_scholar": 0.9845,
    "llm_gemini_representativo_google_geral": 0.9845,
    "llm_ollama_gemma2_representativo_google_geral": 0.8450,
    "emb_representativo_ontologia": 0.9767,
    "emb_representativo_google_geral": 0.9225,
    "emb_representativo_google_scholar": 0.9535,
    "onto": 0.9612,
}

EXPECTED_N = 309
EXPECTED_N_CENARIOS = 13
EXPECTED_MAX_F1_APPROACH = "llm_deepseek_representativo_google_geral"
EXPECTED_MIN_F1_APPROACH = "onto"


# ---------------------------------------------------------------------------
# 1. Leitura do CSV oficial
# ---------------------------------------------------------------------------

def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r.get("approach_id")]
    return rows


rows = load_rows(CSV_PATH)

for r in rows:
    r["N"] = int(r["N"])
    r["Precision"] = float(r["Precision"])
    r["Recall"] = float(r["Recall"])
    r["F1"] = float(r["F1"])

# ---------------------------------------------------------------------------
# 2. Validacoes obrigatorias (antes de qualquer desenho)
# ---------------------------------------------------------------------------

checks: list[tuple[str, bool, str]] = []

checks.append((
    "Existem exatamente 13 cenarios",
    len(rows) == EXPECTED_N_CENARIOS,
    f"encontrados: {len(rows)}",
))

n_values = {r["N"] for r in rows}
checks.append((
    "N=309 para todos os 13 cenarios",
    n_values == {EXPECTED_N},
    f"valores de N encontrados: {sorted(n_values)}",
))

for r in rows:
    checks.append((
        f"Precision/Recall/F1 em [0,1] -- {r['approach_id']}",
        all(0.0 <= r[k] <= 1.0 for k in ("Precision", "Recall", "F1")),
        f"Precision={r['Precision']} Recall={r['Recall']} F1={r['F1']}",
    ))

rows_sorted = sorted(rows, key=lambda r: r["F1"], reverse=True)
max_row = rows_sorted[0]
min_row = rows_sorted[-1]

checks.append((
    "Maior F1 = 0.7687",
    round(max_row["F1"], 4) == 0.7687,
    f"encontrado: {max_row['F1']:.4f}",
))
checks.append((
    "Cenario de maior F1 = DeepSeek + Google Geral",
    max_row["approach_id"] == EXPECTED_MAX_F1_APPROACH,
    f"encontrado: {DISPLAY_NAME.get(max_row['approach_id'], max_row['approach_id'])}",
))
checks.append((
    "Menor F1 = 0.5891",
    round(min_row["F1"], 4) == 0.5891,
    f"encontrado: {min_row['F1']:.4f}",
))
checks.append((
    "Cenario de menor F1 = Ontologia",
    min_row["approach_id"] == EXPECTED_MIN_F1_APPROACH,
    f"encontrado: {DISPLAY_NAME.get(min_row['approach_id'], min_row['approach_id'])}",
))

order_found = [r["approach_id"] for r in rows_sorted]
checks.append((
    "Ordem por F1 decrescente bate com a ordem oficial ja auditada",
    order_found == EXPECTED_ORDER_APPROACH_IDS,
    "ordem encontrada: " + ", ".join(DISPLAY_NAME.get(a, a) for a in order_found),
))

# Conferencia CSV x valores de auditoria ja fechada (arredondados a 4 casas)
mismatches = []
for r in rows:
    aid = r["approach_id"]
    for metric, expected in (
        ("F1", EXPECTED_F1), ("Precision", EXPECTED_PRECISION), ("Recall", EXPECTED_RECALL),
    ):
        if aid in expected and round(r[metric], 4) != expected[aid]:
            mismatches.append(f"{aid}: {metric} CSV={r[metric]:.4f} esperado={expected[aid]:.4f}")
checks.append((
    "Valores do CSV batem com os valores de conferencia da auditoria (4 casas)",
    len(mismatches) == 0,
    "OK" if not mismatches else "; ".join(mismatches),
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

labels = [DISPLAY_NAME[r["approach_id"]] for r in rows_sorted]
precision_vals = [r["Precision"] for r in rows_sorted]
recall_vals = [r["Recall"] for r in rows_sorted]
f1_vals = [r["F1"] for r in rows_sorted]

n = len(rows_sorted)
# Posicao 0 = topo do grafico horizontal (rank 1 no topo) -> indices invertidos
y_pos = list(range(n))[::-1]

# ---------------------------------------------------------------------------
# 4. Grafico: barras horizontais agrupadas, adequado para impressao A4/PDF
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,   # fontes embutidas como texto real (nao curvas), Overleaf-friendly
    "ps.fonttype": 42,
})

FIG_WIDTH_IN = 7.0    # cabe em largura de pagina A4 com margens
FIG_HEIGHT_IN = 8.6   # 13 categorias * 3 barras -> precisa de altura generosa
fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=300)

bar_height = 0.26
gap = 0.0

color_precision = "#4C72B0"  # azul acinzentado, moderado
color_recall = "#DD8452"     # laranja acinzentado, moderado
color_f1 = "#55A868"         # verde acinzentado, moderado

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

# Rotulos numericos apenas na barra de F1 (metrica de ordenacao/selecao) --
# mostrar as 3 series completas com 3 casas decimais para 13 cenarios geraria
# 39 rotulos, poluindo a figura; a tabela auditada ja contem os valores exatos
# de Precision/Recall.
for y, val, aid in zip(y_pos, f1_vals, [r["approach_id"] for r in rows_sorted]):
    is_winner = aid == EXPECTED_MAX_F1_APPROACH
    ax.text(
        val + 0.012, y + offsets["F1"], f"{val:.3f}",
        va="center", ha="left",
        fontsize=8.3 if not is_winner else 8.8,
        fontweight="bold" if is_winner else "normal",
        color="#1a1a1a",
        zorder=4,
    )

# Anotacao discreta do maior F1 (sem destaque cromatico de familia inteira)
winner_y = y_pos[[r["approach_id"] for r in rows_sorted].index(EXPECTED_MAX_F1_APPROACH)]
ax.annotate(
    "maior F1",
    xy=(max_row["F1"], winner_y + offsets["F1"]),
    xytext=(max_row["F1"] + 0.075, winner_y + offsets["F1"] + bar_height * 1.15),
    fontsize=7.3, style="italic", color="#3a6b4a",
    arrowprops=dict(arrowstyle="-", color="#3a6b4a", linewidth=0.6),
    zorder=5,
)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=9.3)
ax.set_ylim(-1.0, n)
ax.set_xlim(0.0, 1.0)
ax.set_xlabel("Valor da métrica")
ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

ax.grid(axis="x", which="major", color="#cccccc", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

# Legenda na ordem visual das barras (Precision, F1, Recall) e sem moldura pesada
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

fig.savefig(PDF_PATH, format="pdf", bbox_inches="tight")
fig.savefig(PNG_PATH, format="png", dpi=300, bbox_inches="tight")

fig_width_final, fig_height_final = fig.get_size_inches()

print(f"\n[OK] PDF salvo em: {PDF_PATH}")
print(f"[OK] PNG salvo em: {PNG_PATH}")
print(f"Dimensoes da figura (polegadas, antes de bbox_inches='tight'): "
      f"{fig_width_final:.2f} x {fig_height_final:.2f}")

# ---------------------------------------------------------------------------
# 6. Relatorio de validacao
# ---------------------------------------------------------------------------

lines = []
lines.append("# Validação do Gráfico — URL, Conjunto Principal (Precision/Recall/F1)")
lines.append("")
lines.append(f"**Arquivo-fonte**: `{CSV_PATH.relative_to(AUDIT_DIR.parent.parent)}`")
lines.append("")
lines.append(f"**Quantidade de cenários**: {len(rows)}")
lines.append("")
lines.append("**Ordem utilizada (F1 decrescente)**:")
lines.append("")
for i, r in enumerate(rows_sorted, start=1):
    marker = " ← maior F1" if r is max_row else (" ← menor F1" if r is min_row else "")
    lines.append(f"{i}. {DISPLAY_NAME[r['approach_id']]} — F1={r['F1']:.4f}{marker}")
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
    "Todos os valores plotados (Precision, Recall, F1) foram lidos diretamente de "
    f"`{CSV_PATH.name}` via `csv.DictReader`, sem edição manual. Os literais numéricos "
    "presentes no script (`EXPECTED_*`) são usados exclusivamente nos `assert`/checks "
    "de validação acima, nunca para desenhar as barras — confirmado pelo check "
    "\"Valores do CSV batem com os valores de conferência da auditoria (4 casas)\", "
    "que passou (`PASS`)."
)
lines.append("")
lines.append("## Dimensões finais da figura")
lines.append("")
lines.append(f"- Largura x altura (polegadas): {fig_width_final:.2f} x {fig_height_final:.2f}")
lines.append("- Resolução PNG: 300 dpi")
lines.append("- PDF: vetorial, fontes embutidas como texto (`pdf.fonttype = 42`)")
lines.append("")
lines.append("## Formatos gerados")
lines.append("")
lines.append(f"- `{PDF_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{PNG_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{Path(__file__).resolve().relative_to(AUDIT_DIR)}` (script gerador)")
lines.append("")
lines.append(
    "Nenhum artefato pré-existente do projeto foi alterado. Apenas o diretório "
    "`figuras/` e os três arquivos acima foram criados."
)

VALIDATION_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"[OK] Relatório de validação salvo em: {VALIDATION_PATH}")
