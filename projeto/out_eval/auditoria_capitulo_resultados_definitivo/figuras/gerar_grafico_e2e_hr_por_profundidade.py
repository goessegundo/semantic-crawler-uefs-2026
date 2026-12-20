#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o grafico de Harvest Rate (HR) operacional por profundidade, execucao
end-to-end definitiva do Semantic Crawler.

Fonte oficial (unica, somente leitura):
    out_eval/e2e_resultados_finais/rodada4_efetividade_raw.json
    (artefato ja persistido de auditoria da execucao E2E; a fonte
    autoritativa que o gerou e decisions_1787558816390.jsonl, conforme
    documentado em METRICAS_EFETIVIDADE_E2E.md -- este script LE o JSON
    ja calculado/persistido, NAO reprocessa o JSONL bruto de decisoes,
    para nao "recalcular resultados experimentais" a partir de predicoes).

run_id oficial: 1787558816390 (confirmado via
coleta_definitiva_final/manifest_1787558816390.json). A execucao anterior
descartada (coleta_definitiva/, run_id 1787555380735) NAO e lida.

Nenhum valor de HR e digitado manualmente para desenhar o grafico -- todos
vem do JSON persistido. Os literais em EXPECTED sao usados SOMENTE nos
asserts de auditoria, nunca para desenhar a linha.

HR aqui e OPERACIONAL / AUTO-REFERENCIADO:
    HR = Page_ACCEPT / (Page_ACCEPT + Page_REJECT)
calculado exclusivamente sobre decisoes tematicas validas do classificador
de Pagina, por profundidade. NAO e gold-relativo, NAO e Precision, NAO e
diretamente comparavel ao harvest_rate_final das avaliacoes controladas
(que usam gold humano).

Profundidade 4 NAO e incluida: foi descoberta mas nao possui registro em
"by_depth" no artefato-fonte (nao foi efetivamente visitada/classificada).

Nao altera nenhum artefato do projeto -- apenas cria (se necessario) o
diretorio `figuras/` e os arquivos de saida nele.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE
AUDIT_DIR = HERE.parent
PROJECT_ROOT = AUDIT_DIR.parent.parent  # <PROJECT_ROOT>

RAW_JSON_PATH = PROJECT_ROOT / "out_eval" / "e2e_resultados_finais" / "rodada4_efetividade_raw.json"
MANIFEST_PATH = PROJECT_ROOT / "coleta_definitiva_final" / "manifest_1787558816390.json"
DISCARDED_MANIFEST_PATH = PROJECT_ROOT / "coleta_definitiva" / "manifest_1787555380735.json"

PDF_PATH = OUT_DIR / "resultados_e2e_hr_por_profundidade.pdf"
PNG_PATH = OUT_DIR / "resultados_e2e_hr_por_profundidade.png"

EXPECTED_RUN_ID = 1787558816390

# Valores de conferencia (auditoria ja fechada) -- usados SOMENTE em asserts,
# NUNCA para desenhar o grafico. Tolerancia so para arredondamento de
# apresentacao (4a casa decimal da proporcao == 2a casa percentual).
EXPECTED_HR = {0: 0.9643, 1: 0.5548, 2: 0.5518, 3: 0.7851}
TOLERANCE = 0.0001  # tolerancia de arredondamento na 4a casa da proporcao
EXPECTED_DEPTHS = {0, 1, 2, 3}

# ---------------------------------------------------------------------------
# 1. Leitura do artefato oficial
# ---------------------------------------------------------------------------

if not RAW_JSON_PATH.exists():
    raise SystemExit(f"ERRO: artefato oficial nao encontrado em {RAW_JSON_PATH}")
if not MANIFEST_PATH.exists():
    raise SystemExit(f"ERRO: manifest oficial nao encontrado em {MANIFEST_PATH}")

with RAW_JSON_PATH.open(encoding="utf-8") as f:
    raw = json.load(f)

with MANIFEST_PATH.open(encoding="utf-8") as f:
    manifest = json.load(f)

run_id = manifest.get("run_id")
by_depth = raw.get("by_depth") or {}

# ---------------------------------------------------------------------------
# 2. Validacoes obrigatorias (antes de qualquer desenho)
# ---------------------------------------------------------------------------

checks: list[tuple[str, bool, str]] = []

checks.append((
    "Artefato de HR lido a partir de out_eval/e2e_resultados_finais/ (execucao definitiva)",
    RAW_JSON_PATH.parent.parent.name == "out_eval" and MANIFEST_PATH.parent.name == "coleta_definitiva_final",
    f"HR: {RAW_JSON_PATH}\nmanifest: {MANIFEST_PATH}",
))

checks.append((
    f"run_id do manifest == {EXPECTED_RUN_ID} (execucao definitiva oficial, confirmado via manifest)",
    run_id == EXPECTED_RUN_ID,
    f"encontrado: {run_id!r}",
))

checks.append((
    "Execucao anterior descartada (run_id 1787555380735) NAO foi usada como fonte",
    MANIFEST_PATH != DISCARDED_MANIFEST_PATH,
    f"fonte efetivamente lida: {MANIFEST_PATH.name}",
))

depths_found = {int(k) for k in by_depth.keys()}
checks.append((
    "Profundidades representadas no artefato == {0,1,2,3}",
    depths_found == EXPECTED_DEPTHS,
    f"encontradas: {sorted(depths_found)}",
))

checks.append((
    "Profundidade 4 NAO esta presente em by_depth (descoberta mas nao efetivamente visitada/classificada)",
    4 not in depths_found,
    f"chaves de by_depth: {sorted(by_depth.keys())}",
))

hr_values: dict[int, float] = {}
missing_fields = []
for d in sorted(depths_found):
    entry = by_depth[str(d)]
    for field in ("accept", "reject", "n_valid", "HR"):
        if field not in entry:
            missing_fields.append(f"depth {d}: campo '{field}' ausente")
    if "HR" in entry:
        hr_values[d] = float(entry["HR"])

checks.append((
    "Campos accept/reject/n_valid/HR presentes para cada profundidade",
    len(missing_fields) == 0,
    "OK" if not missing_fields else "; ".join(missing_fields),
))

# Confere que HR persistido == accept / (accept + reject) -- verificacao de
# consistencia interna do proprio artefato (nao e um recalculo experimental
# novo, e uma checagem aritmetica do numero ja publicado).
consistency_issues = []
for d in sorted(depths_found):
    entry = by_depth[str(d)]
    acc, rej = entry["accept"], entry["reject"]
    denom = acc + rej
    hr_recomputed = acc / denom if denom else None
    if hr_recomputed is None or abs(hr_recomputed - entry["HR"]) > 1e-9:
        consistency_issues.append(f"depth {d}: HR persistido={entry['HR']} vs accept/(accept+reject)={hr_recomputed}")
checks.append((
    "HR persistido == Page_ACCEPT / (Page_ACCEPT + Page_REJECT) em cada profundidade (checagem aritmetica interna)",
    len(consistency_issues) == 0,
    "OK" if not consistency_issues else "; ".join(consistency_issues),
))

mismatches = []
for d, expected_hr in EXPECTED_HR.items():
    found = hr_values.get(d)
    if found is None:
        mismatches.append(f"depth {d}: HR ausente")
        continue
    if abs(round(found, 4) - expected_hr) > TOLERANCE:
        mismatches.append(f"depth {d}: HR={found:.4f} esperado≈{expected_hr:.4f}")
checks.append((
    "HR depth 0/1/2/3 batem com os valores de conferencia (tolerancia de arredondamento)",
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
# 3. Preparacao dos dados para o grafico (ordem ordinal 0,1,2,3)
# ---------------------------------------------------------------------------

depths_sorted = sorted(hr_values.keys())
hr_pct = [hr_values[d] * 100.0 for d in depths_sorted]

# ---------------------------------------------------------------------------
# 4. Grafico: linha com marcadores, eixo X ordinal, eixo Y 0-100% -- sem
#    regressao/tendencia/interpolacao/suavizacao. Cor neutra, sem conotacao
#    de aprovacao/reprovacao, consistente com a paleta das demais figuras.
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

FIG_WIDTH_IN = 6.0
FIG_HEIGHT_IN = 4.2
fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), dpi=300)

line_color = "#4C72B0"  # mesma cor neutra das demais figuras, sem conotacao aprovacao/reprovacao

ax.plot(depths_sorted, hr_pct, color=line_color, linewidth=1.4,
        marker="o", markersize=7, markerfacecolor=line_color,
        markeredgecolor="#2b2b2b", markeredgewidth=0.6, zorder=3)

for d, v in zip(depths_sorted, hr_pct):
    val_str = f"{v:.2f}".replace(".", ",") + "%"
    # desloca o rotulo para cima do ponto, exceto quando isso ultrapassaria
    # o teto do eixo (depth 0, HR proximo de 100%) -- nesse caso desloca p/ baixo
    va = "bottom" if v <= 92 else "top"
    dy = 2.2 if va == "bottom" else -2.2
    ax.annotate(val_str, xy=(d, v), xytext=(0, dy), textcoords="offset points",
                ha="center", va=va, fontsize=9.0, color="#1a1a1a", zorder=4)

ax.set_xticks(depths_sorted)
ax.set_xticklabels([str(d) for d in depths_sorted])
ax.set_xlim(-0.3, max(depths_sorted) + 0.3)
ax.set_ylim(0, 100)
ax.set_xlabel("Profundidade")
ax.set_ylabel("Harvest Rate operacional (%)")

ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _pos: f"{v:.0f}%"))

ax.grid(axis="y", which="major", color="#d9d9d9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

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
print(f"Dimensoes da figura (polegadas): {fig_width_final:.2f} x {fig_height_final:.2f}")

RESULT_DUMP_PATH = OUT_DIR / "_dump_hr_por_profundidade.json"
with RESULT_DUMP_PATH.open("w", encoding="utf-8") as f:
    json.dump({
        "raw_json_path": str(RAW_JSON_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "run_id": run_id,
        "by_depth_used": {d: by_depth[str(d)] for d in depths_sorted},
        "hr_pct": {d: hr_values[d] * 100.0 for d in depths_sorted},
        "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
        "fig_width_in": fig_width_final,
        "fig_height_in": fig_height_final,
    }, f, ensure_ascii=False, indent=2)
print(f"[OK] Dump de dados para o relatorio consolidado: {RESULT_DUMP_PATH}")
