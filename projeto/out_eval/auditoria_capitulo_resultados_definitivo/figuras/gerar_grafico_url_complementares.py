#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o grafico complementar de Accuracy/Specificity/Balanced Accuracy/MCC dos
13 cenarios de uso da classificacao de URL, conjunto principal (FULL, N=309).

Fonte oficial (unica, somente leitura):
    out_eval/auditoria_capitulo_resultados_definitivo/TABELA_URL_PRINCIPAL.csv

(mesmo CSV que sustenta a Figura 1, resultados_url_precision_recall_f1.*)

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
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE  # out_eval/auditoria_capitulo_resultados_definitivo/figuras/
AUDIT_DIR = HERE.parent  # out_eval/auditoria_capitulo_resultados_definitivo/
CSV_PATH = AUDIT_DIR / "TABELA_URL_PRINCIPAL.csv"

PDF_PATH = OUT_DIR / "resultados_url_metricas_complementares.pdf"
PNG_PATH = OUT_DIR / "resultados_url_metricas_complementares.png"
VALIDATION_PATH = AUDIT_DIR / "VALIDACAO_GRAFICO_URL_COMPLEMENTARES.md"

# ---------------------------------------------------------------------------
# Mapeamento approach_id -> nome de exibicao academico (rotulo, nao dado) --
# identico ao usado na Figura 1, para manter consistencia entre as duas
# figuras do capitulo.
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

# Ordem oficial ja usada na Figura 1 (F1 decrescente) -- PRESERVADA aqui,
# deliberadamente NAO reordenada por Accuracy/Specificity/BalancedAccuracy/MCC.
ORDER_APPROACH_IDS = [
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

# Valores de conferencia (auditoria ja fechada, TABELA_URL_PRINCIPAL.csv) --
# usados SOMENTE em asserts, nunca para desenhar o grafico.
EXPECTED = {
    "llm_deepseek_representativo_google_geral": dict(Accuracy=0.770227, Specificity=0.666667, BalancedAccuracy=0.790698, MCC=0.580172),
    "llm_deepseek_representativo_ontologia": dict(Accuracy=0.76699, Specificity=0.655556, BalancedAccuracy=0.789018, MCC=0.578685),
    "llm_deepseek_representativo_google_scholar": dict(Accuracy=0.770227, Specificity=0.672222, BalancedAccuracy=0.789599, MCC=0.576868),
    "llm_ollama_gemma2_representativo_ontologia": dict(Accuracy=0.737864, Specificity=0.666667, BalancedAccuracy=0.751938, MCC=0.498874),
    "llm_ollama_gemma2_representativo_google_scholar": dict(Accuracy=0.737864, Specificity=0.672222, BalancedAccuracy=0.75084, MCC=0.496176),
    "llm_gemini_representativo_ontologia": dict(Accuracy=0.673139, Specificity=0.45, BalancedAccuracy=0.717248, MCC=0.483419),
    "llm_gemini_representativo_google_scholar": dict(Accuracy=0.666667, Specificity=0.438889, BalancedAccuracy=0.711693, MCC=0.474741),
    "llm_gemini_representativo_google_geral": dict(Accuracy=0.66343, Specificity=0.433333, BalancedAccuracy=0.708915, MCC=0.4704),
    "llm_ollama_gemma2_representativo_google_geral": dict(Accuracy=0.679612, Specificity=0.561111, BalancedAccuracy=0.703036, MCC=0.410264),
    "emb_representativo_ontologia": dict(Accuracy=0.488673, Specificity=0.138889, BalancedAccuracy=0.557817, MCC=0.198647),
    "emb_representativo_google_geral": dict(Accuracy=0.498382, Specificity=0.194444, BalancedAccuracy=0.558463, MCC=0.163467),
    "emb_representativo_google_scholar": dict(Accuracy=0.475728, Specificity=0.133333, BalancedAccuracy=0.543411, MCC=0.144609),
    "onto": dict(Accuracy=0.440129, Specificity=0.066667, BalancedAccuracy=0.513953, MCC=0.060357),
}

EXPECTED_N = 309
EXPECTED_N_CENARIOS = 13
METRICS = ["Accuracy", "Specificity", "BalancedAccuracy", "MCC"]
METRIC_LABEL = {
    "Accuracy": "Accuracy",
    "Specificity": "Specificity",
    "BalancedAccuracy": "Balanced Accuracy",
    "MCC": "MCC",
}

# ---------------------------------------------------------------------------
# 1. Leitura do CSV oficial
# ---------------------------------------------------------------------------

def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [r for r in reader if r.get("approach_id")]


raw_rows = load_rows(CSV_PATH)
by_id = {r["approach_id"]: r for r in raw_rows}

for r in raw_rows:
    r["N"] = int(r["N"])
    for m in METRICS:
        r[m] = float(r[m])

# ---------------------------------------------------------------------------
# 2. Validacoes obrigatorias (antes de qualquer desenho)
# ---------------------------------------------------------------------------

checks: list[tuple[str, bool, str]] = []

checks.append((
    "Existem exatamente 13 cenarios no CSV",
    len(raw_rows) == EXPECTED_N_CENARIOS,
    f"encontrados: {len(raw_rows)}",
))

n_values = {r["N"] for r in raw_rows}
checks.append((
    "N=309 (universo tematico de URL) consistente para todos os 13 cenarios",
    n_values == {EXPECTED_N},
    f"valores de N encontrados: {sorted(n_values)}",
))

missing_cols = [m for m in METRICS if any(m not in r or r[m] is None for r in raw_rows)]
checks.append((
    "As quatro metricas (Accuracy, Specificity, BalancedAccuracy, MCC) estao presentes em todas as linhas",
    len(missing_cols) == 0,
    "OK" if not missing_cols else f"colunas ausentes/incompletas: {missing_cols}",
))

# Ausencia de valores invalidos: Accuracy/Specificity/BalancedAccuracy em [0,1]; MCC em [-1,1]
invalid = []
for r in raw_rows:
    for m in ("Accuracy", "Specificity", "BalancedAccuracy"):
        if not (0.0 <= r[m] <= 1.0):
            invalid.append(f"{r['approach_id']}.{m}={r[m]}")
    if not (-1.0 <= r["MCC"] <= 1.0):
        invalid.append(f"{r['approach_id']}.MCC={r['MCC']}")
checks.append((
    "Nenhum valor invalido/fora de faixa (Accuracy/Specificity/BalancedAccuracy em [0,1]; MCC em [-1,1])",
    len(invalid) == 0,
    "OK" if not invalid else "; ".join(invalid),
))

# Conferencia CSV x valores de auditoria ja fechada (arredondados a 6 casas,
# igual a precisao persistida no CSV oficial)
mismatches = []
for aid, expected_metrics in EXPECTED.items():
    r = by_id.get(aid)
    if r is None:
        mismatches.append(f"{aid}: AUSENTE no CSV")
        continue
    for m, expected_val in expected_metrics.items():
        if round(r[m], 6) != round(expected_val, 6):
            mismatches.append(f"{aid}.{m}: CSV={r[m]:.6f} esperado={expected_val:.6f}")
checks.append((
    "Valores do CSV batem com os valores de conferencia da auditoria (TABELA_URL_PRINCIPAL.csv)",
    len(mismatches) == 0,
    "OK" if not mismatches else "; ".join(mismatches),
))

checks.append((
    "Todos os approach_id da ordem oficial (Figura 1) existem no CSV",
    all(aid in by_id for aid in ORDER_APPROACH_IDS) and len(ORDER_APPROACH_IDS) == EXPECTED_N_CENARIOS,
    "OK",
))

# Minimo e maximo do MCC, calculados PROGRAMATICAMENTE (nao hardcoded) --
# usados depois para decidir os limites do eixo X, sem forcar [0,1].
mcc_values = [r["MCC"] for r in raw_rows]
mcc_min, mcc_max = min(mcc_values), max(mcc_values)
checks.append((
    "Minimo e maximo do MCC calculados a partir do CSV (para decidir limites do eixo X)",
    True,
    f"MCC min={mcc_min:.6f} ({DISPLAY_NAME[min(raw_rows, key=lambda r: r['MCC'])['approach_id']]})  "
    f"MCC max={mcc_max:.6f} ({DISPLAY_NAME[max(raw_rows, key=lambda r: r['MCC'])['approach_id']]})",
))

all_passed = all(c[1] for c in checks)
print("=== Validacao dos dados antes de desenhar ===")
for name, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name} -- {detail}")

if not all_passed:
    raise SystemExit("Validacao falhou -- grafico NAO gerado. Ver detalhes acima.")

# ---------------------------------------------------------------------------
# 3. Preparacao dos dados para o grafico (ordem PRESERVADA da Figura 1)
# ---------------------------------------------------------------------------

rows_ordered = [by_id[aid] for aid in ORDER_APPROACH_IDS]
labels = [DISPLAY_NAME[aid] for aid in ORDER_APPROACH_IDS]

n = len(rows_ordered)
y_pos = list(range(n))[::-1]  # rank 1 (topo da Figura 1) tambem no topo aqui

# ---------------------------------------------------------------------------
# 4. Limites do eixo X -- derivados dos dados, nao fixados a [0,1] a priori.
#    Todas as 4 metricas juntas: Accuracy/Specificity/BalancedAccuracy em
#    [0,1], MCC pode (em principio) ser negativo -- o codigo NAO assume isso,
#    apenas calcula o range real observado e adiciona uma margem de leitura.
# ---------------------------------------------------------------------------

all_vals = [r[m] for r in rows_ordered for m in METRICS]
data_min, data_max = min(all_vals), max(all_vals)
axis_lo = min(0.0, data_min) - 0.04
axis_hi = max(1.0 if data_max <= 1.0 else data_max, data_max) + 0.04
# Se o minimo observado for >= 0, nao estende artificialmente abaixo de 0;
# se for negativo (nao e o caso nesta execucao, mas o codigo suporta),
# o eixo passa a incluir esse valor negativo com a mesma margem de leitura.
if data_min >= 0.0:
    axis_lo = -0.02
else:
    axis_lo = data_min - 0.04

# ---------------------------------------------------------------------------
# 5. Grafico: Cleveland dot plot horizontal, 4 series de marcadores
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

# marcador, cor (moderada) e tamanho por metrica -- formas geometricas bem
# distintas para permanecerem identificaveis em escala de cinza, alem da cor.
SERIES_STYLE = {
    "Accuracy":         dict(marker="o", color="#4C72B0", size=42, zorder=4),
    "Specificity":      dict(marker="s", color="#DD8452", size=38, zorder=4),
    "BalancedAccuracy": dict(marker="^", color="#55A868", size=46, zorder=4),
    "MCC":              dict(marker="D", color="#8172B3", size=34, zorder=4),
}

# Linha-haste discreta conectando o menor ao maior valor das 4 metricas em
# cada cenario -- recurso classico do Cleveland dot plot, ajuda a leitura
# comparativa sem acrescentar poluicao (nenhum valor numerico impresso).
for y, r in zip(y_pos, rows_ordered):
    vals = [r[m] for m in METRICS]
    ax.plot([min(vals), max(vals)], [y, y], color="#c9c9c9", linewidth=1.0, zorder=1)

for m in METRICS:
    style = SERIES_STYLE[m]
    xs = [r[m] for r in rows_ordered]
    ax.scatter(
        xs, y_pos,
        marker=style["marker"], s=style["size"], c=style["color"],
        edgecolors="#2b2b2b", linewidths=0.5,
        label=METRIC_LABEL[m], zorder=style["zorder"],
    )

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=9.3)
ax.set_ylim(-1.0, n)
ax.set_xlim(axis_lo, axis_hi)
ax.set_xlabel("Valor da métrica")

ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _pos: f"{v:.1f}".replace(".", ",")))

ax.grid(axis="x", which="major", color="#d9d9d9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

# Legenda na ordem fixa das 4 metricas (nao ordenada por valor -- metrica
# complementar, sem sugestao de ranking/vencedor)
legend_handles = [
    Line2D([0], [0], marker=SERIES_STYLE[m]["marker"], linestyle="None",
           markerfacecolor=SERIES_STYLE[m]["color"], markeredgecolor="#2b2b2b",
           markeredgewidth=0.5, markersize=7.5, label=METRIC_LABEL[m])
    for m in METRICS
]
ax.legend(
    handles=legend_handles, loc="lower right", frameon=True, framealpha=0.9,
    edgecolor="#999999", fontsize=9.0, borderpad=0.6,
)

fig.tight_layout(pad=1.1)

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
print(f"Limites do eixo X (calculados dos dados): [{axis_lo:.3f}, {axis_hi:.3f}]")

# ---------------------------------------------------------------------------
# 7. Relatorio de validacao
# ---------------------------------------------------------------------------

lines = []
lines.append("# Validação do Gráfico — URL, Conjunto Principal (Métricas Complementares)")
lines.append("")
lines.append(f"**Arquivo-fonte**: `{CSV_PATH.relative_to(AUDIT_DIR.parent.parent)}` (mesmo CSV da Figura 1)")
lines.append("")
lines.append(f"**Quantidade de cenários**: {len(raw_rows)}")
lines.append("")
lines.append("**Métricas plotadas**: Accuracy, Specificity, Balanced Accuracy, MCC.")
lines.append("")
lines.append(
    "**Ordem utilizada**: idêntica à Figura 1 (F1 decrescente), preservada "
    "deliberadamente e **não** recalculada a partir de Accuracy/Specificity/"
    "BalancedAccuracy/MCC:"
)
lines.append("")
for i, aid in enumerate(ORDER_APPROACH_IDS, start=1):
    r = by_id[aid]
    lines.append(
        f"{i}. {DISPLAY_NAME[aid]} — Accuracy={r['Accuracy']:.4f}, "
        f"Specificity={r['Specificity']:.4f}, BalancedAccuracy={r['BalancedAccuracy']:.4f}, "
        f"MCC={r['MCC']:.4f}"
    )
lines.append("")
lines.append("## Checks executados")
lines.append("")
for name, passed, detail in checks:
    status = "PASS" if passed else "FAIL"
    lines.append(f"- **[{status}]** {name} — {detail}")
lines.append("")
lines.append("## Decisão de limites do eixo X (MCC pode ser negativo — não fixado a priori)")
lines.append("")
lines.append(
    f"Mínimo observado entre as 4 métricas: {data_min:.6f}. Máximo observado: {data_max:.6f}. "
    f"Como o mínimo observado é ≥ 0 nesta execução (MCC mínimo = {mcc_min:.4f}, cenário "
    f"{DISPLAY_NAME[min(raw_rows, key=lambda r: r['MCC'])['approach_id']]}), o eixo X não foi "
    f"estendido abaixo de zero; o código, porém, calcula esse limite **a partir dos dados** "
    "(não hardcoded em [0,1]) e estenderia o eixo para valores negativos caso algum MCC "
    "observado fosse negativo. Limites finais do eixo: "
    f"[{axis_lo:.3f}, {axis_hi:.3f}]."
)
lines.append("")
lines.append("## Confirmação de correspondência CSV → gráfico")
lines.append("")
lines.append(
    "Todos os valores plotados (Accuracy, Specificity, Balanced Accuracy, MCC) foram lidos "
    f"diretamente de `{CSV_PATH.name}` via `csv.DictReader`, sem edição manual. Os literais "
    "numéricos presentes no script (`EXPECTED`) são usados exclusivamente nos checks de "
    "validação acima, nunca para desenhar os marcadores — confirmado pelo check "
    "\"Valores do CSV batem com os valores de conferência da auditoria\", que passou (`PASS`)."
)
lines.append("")
lines.append(
    "Nenhum destaque de \"vencedor\"/\"maior MCC\"/\"maior Balanced Accuracy\" foi adicionado "
    "à figura — as quatro métricas têm papel complementar na dissertação, sem sugerir um "
    "novo critério de seleção além do já congelado (F1, ver Figura 1 e bloco G da auditoria "
    "principal)."
)
lines.append("")
lines.append("## Dimensões finais da figura")
lines.append("")
lines.append(f"- Largura x altura (polegadas): {fig_width_final:.2f} x {fig_height_final:.2f}")
lines.append("- Resolução PNG: 300 dpi")
lines.append("- PDF: vetorial, fontes embutidas como texto (`pdf.fonttype = 42`)")
lines.append("- Fundo: branco (`facecolor='white'` em figura e eixos)")
lines.append("")
lines.append("## Formatos gerados")
lines.append("")
lines.append(f"- `{PDF_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{PNG_PATH.relative_to(AUDIT_DIR)}`")
lines.append(f"- `{Path(__file__).resolve().relative_to(AUDIT_DIR)}` (script gerador)")
lines.append("")
lines.append(
    "Nenhum artefato pré-existente do projeto foi alterado. Apenas o diretório "
    "`figuras/` (já existente, criado para a Figura 1) e os arquivos acima foram criados/adicionados."
)

VALIDATION_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"[OK] Relatório de validação salvo em: {VALIDATION_PATH}")
