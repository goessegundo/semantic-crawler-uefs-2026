#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Gera arquitetura_crawler_tea.pdf com o diagrama completo em modo texto."""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

W, H = A4
OUT = "arquitetura_crawler_tea.pdf"

doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    leftMargin=1.5*cm, rightMargin=1.5*cm,
    topMargin=1.5*cm, bottomMargin=1.5*cm,
)

# ── Estilos ──────────────────────────────────────────────────────────────────
MONO = "Courier"
TITLE_S = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=13,
                         alignment=TA_CENTER, spaceAfter=8)
SECTION_S = ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=9,
                            textColor=colors.HexColor("#1a4a7a"), spaceBefore=10, spaceAfter=4)
BOX_S = ParagraphStyle("box", fontName=MONO, fontSize=7.5, leading=11,
                        alignment=TA_LEFT)
CAPTION_S = ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=7.5,
                            textColor=colors.grey, alignment=TA_CENTER, spaceBefore=2)

# ── Cores de caixas ──────────────────────────────────────────────────────────
C_BLUE   = colors.HexColor("#dce8f5")
C_GREEN  = colors.HexColor("#d6ead6")
C_ORANGE = colors.HexColor("#fde9cc")
C_PURPLE = colors.HexColor("#ede0f5")
C_GRAY   = colors.HexColor("#f0f0f0")
C_DARK   = colors.HexColor("#1a4a7a")
C_WHITE  = colors.white


def box(text, bg=C_GRAY, align=TA_CENTER, bold=False):
    fn = "Courier-Bold" if bold else MONO
    st = ParagraphStyle("b", fontName=fn, fontSize=7.5, leading=11,
                        alignment=align, textColor=colors.black)
    return Paragraph(text.replace("\n", "<br/>"), st)


def cell(text, bg=C_GRAY, bold=False):
    fn = "Helvetica-Bold" if bold else "Helvetica"
    st = ParagraphStyle("c", fontName=fn, fontSize=7.5, leading=11,
                        alignment=TA_CENTER, textColor=colors.black)
    return Paragraph(text.replace("\n", "<br/>"), st)


def arrow(label=""):
    st = ParagraphStyle("a", fontName=MONO, fontSize=9, alignment=TA_CENTER,
                        textColor=colors.HexColor("#555555"))
    txt = f"<b>↓</b>  {label}" if label else "<b>↓</b>"
    return Paragraph(txt, st)


def arrow_h(label=""):
    st = ParagraphStyle("ah", fontName=MONO, fontSize=9, alignment=TA_CENTER,
                        textColor=colors.HexColor("#555555"))
    return Paragraph(f"→  {label}" if label else "→", st)


def section(title):
    return Paragraph(title, SECTION_S)


def hr():
    return HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#aaaaaa"),
                      spaceAfter=6, spaceBefore=6)


def table_single(content, bg=C_GRAY, width=None):
    w = width or (W - 3*cm)
    t = Table([[content]], colWidths=[w])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX",        (0, 0), (-1, -1), 0.8, C_DARK),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
    ]))
    return t


def table_row(cells_bgs, widths=None, pad=5):
    cells   = [c for c, _ in cells_bgs]
    bgs     = [b for _, b in cells_bgs]
    n = len(cells)
    avail = W - 3*cm
    ws = widths or [avail / n] * n
    t = Table([cells], colWidths=ws)
    style = [
        ("TOPPADDING",    (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]
    for i, bg in enumerate(bgs):
        style.append(("BACKGROUND", (i, 0), (i, 0), bg))
        style.append(("BOX",        (i, 0), (i, 0), 0.6, C_DARK))
    t.setStyle(TableStyle(style))
    return t


# ════════════════════════════════════════════════════════════════════════════
story = []

# ── Título ───────────────────────────────────────────────────────────────────
story.append(Paragraph("Focused Crawler TEA — Arquitetura do Sistema", TITLE_S))
story.append(hr())
story.append(Spacer(1, 4))

# ── 1. ENTRADAS ──────────────────────────────────────────────────────────────
story.append(section("1. ENTRADAS"))
story.append(table_row([
    (cell("seeds.txt\n(URLs iniciais)"),         C_BLUE),
    (cell("dominio.owl\n(Ontologia ADAR)"),       C_BLUE),
    (cell("representativo_*.txt\n(perfil semântico)"), C_BLUE),
    (cell("relevance_judgments.csv\n(gold standard)"), C_GREEN),
], widths=[(W-3*cm)*0.28, (W-3*cm)*0.24, (W-3*cm)*0.28, (W-3*cm)*0.20]))
story.append(arrow("todos convergem para o orquestrador"))

# ── 2. ORQUESTRADOR ──────────────────────────────────────────────────────────
story.append(section("2. ORQUESTRADOR"))
story.append(table_single(
    box("run_experiments.py\n"
        "instancia uma CrawlerPipeline independente por abordagem/variante\n"
        "runner.py  →  execução individual de uma única abordagem",
        bg=C_ORANGE, bold=True),
    bg=C_ORANGE
))
story.append(arrow("3 pipelines paralelas e independentes"))

# ── 3. PIPELINES ─────────────────────────────────────────────────────────────
story.append(section("3. PIPELINES INDEPENDENTES (sem estado compartilhado)"))
story.append(table_row([
    (box("ONTOLOGIA\n"
         "──────────\n"
         "GraphOntologyScorer\n"
         "  PageRank + distância\n"
         "  thr = 0.28\n"
         "dominio.owl → grafo OWL",
         bg=C_BLUE), C_BLUE),
    (box("LLM  (Gemini 2.5 Flash)\n"
         "──────────────────────\n"
         "LLMScorer\n"
         "  prompt + rep_file.txt\n"
         "  score via API Gemini\n"
         "  thr = dinâmico",
         bg=C_GREEN), C_GREEN),
    (box("EMBEDDING\n"
         "(Sentence-Transformers)\n"
         "──────────────────────\n"
         "EmbeddingScorer\n"
         "  cosine similarity\n"
         "  centróide rep_file.txt\n"
         "  thr = 0.30",
         bg=C_PURPLE), C_PURPLE),
], widths=[(W-3*cm)/3]*3))
story.append(arrow("cada pipeline executa o mesmo loop de crawl"))

# ── 4. LOOP DE CRAWL ─────────────────────────────────────────────────────────
story.append(section("4. LOOP DE CRAWL  (CrawlerPipeline)"))
avail = W - 3*cm
loop_steps = [
    (cell("Fila de URLs\n(frontier)"), C_GRAY),
    (cell("fetch_page()\nrequisição HTTP"), C_GRAY),
    (cell("Scorer\n(URL score)"), C_GRAY),
    (cell("PageClassifier\n(2° nível)\nthr = 0.20"), C_GRAY),
    (cell("ACCEPT / REJECT\n+ extrai links\n→ expande fila"), C_GRAY),
]
ws = [avail*0.18, avail*0.18, avail*0.18, avail*0.24, avail*0.22]
story.append(table_row(loop_steps, widths=ws))
story.append(arrow("saídas por variante"))

# ── 5. SAÍDAS PRIMÁRIAS ───────────────────────────────────────────────────────
story.append(section("5. SAÍDAS POR VARIANTE  (ex.: experimento_01/llm_representativo_google_geral/)"))
story.append(table_row([
    (box("decisions_<RID>.csv\nurl · decision · score\ndepth · mode · …",       bg=C_GRAY), C_GRAY),
    (box("pages_<RID>/\npage_NNNN.html\n[--save-pages]",                         bg=C_GRAY), C_GRAY),
    (box("structured_<RID>.jsonl\ntítulo · entidades · sentenças\nfonte · idioma · score\n[--extract]", bg=C_GRAY), C_GRAY),
    (box("repository.db\n(SQLite)\nauto-criado após crawl",                       bg=C_GRAY), C_GRAY),
], widths=[(W-3*cm)*0.27, (W-3*cm)*0.20, (W-3*cm)*0.30, (W-3*cm)*0.23]))
story.append(Spacer(1, 4))

# ── 6. AVALIAÇÃO ──────────────────────────────────────────────────────────────
story.append(section("6. AVALIAÇÃO"))
story.append(table_row([
    (box("evaluate_runs.py\n+ relevance_judgments.csv\n→ Precision / Recall\n   F1 / Accuracy\n   TP FP FN TN",    bg=C_GREEN), C_GREEN),
    (box("→  summary_metrics.json\n→  pairwise_decisions.csv",                                                     bg=C_GRAY),  C_GRAY),
    (box("compare_experiments.py\n(análise de sensibilidade)\n→  cross_metrics.csv\n→  rep_sensitivity.csv\n→  report_comparison.md", bg=C_ORANGE), C_ORANGE),
], widths=[(W-3*cm)*0.32, (W-3*cm)*0.28, (W-3*cm)*0.40]))
story.append(arrow())

# ── 7. RELATÓRIO ──────────────────────────────────────────────────────────────
story.append(section("7. RELATÓRIO DE EXECUÇÃO"))
story.append(table_single(
    box("report_run.py\n"
        "  --decisions  decisions_<RID>.csv\n"
        "  --structured structured_<RID>.jsonl\n"
        "  --metrics    summary_metrics.json\n"
        "→  report_<RID>.md  (taxas de aceitação · scores · top-15 URLs · entidades · profundidade · fonte · idioma)",
        bg=C_ORANGE), bg=C_ORANGE
))
story.append(Spacer(1, 6))

# ── 8. CONSULTA ───────────────────────────────────────────────────────────────
story.append(section("8. CONSULTA / RECUPERAÇÃO DE INFORMAÇÃO"))
story.append(table_row([
    (box("query_index.py\n"
         "  build   →  index.json (TF-IDF)\n"
         "  search  →  top-k docs\n"
         "  --interactive",
         bg=C_PURPLE), C_PURPLE),
    (box("query_repo.py  (repository.db)\n"
         "  search  entity=  source=  score=\n"
         "  stats   (top entidades, por fonte)\n"
         "  export  CSV / JSONL\n"
         "  shell   (modo interativo)",
         bg=C_PURPLE), C_PURPLE),
], widths=[(W-3*cm)*0.45, (W-3*cm)*0.55]))

story.append(Spacer(1, 10))
story.append(hr())

# ── Legenda ───────────────────────────────────────────────────────────────────
story.append(section("LEGENDA DE CORES"))
story.append(table_row([
    (cell("Entrada / Dados externos",      bold=False), C_BLUE),
    (cell("Avaliação / Métricas",          bold=False), C_GREEN),
    (cell("Orquestrador / Relatórios",     bold=False), C_ORANGE),
    (cell("Consulta / Recuperação",        bold=False), C_PURPLE),
    (cell("Saídas / Arquivos gerados",     bold=False), C_GRAY),
], widths=[(W-3*cm)/5]*5, pad=4))

story.append(Spacer(1, 8))
story.append(Paragraph(
    "Dissertação PGCC/UEFS — Comparação de abordagens (Ontologia · LLM · Embedding) para Focused Crawler no domínio TEA",
    CAPTION_S
))

doc.build(story)
print(f"PDF gerado: {OUT}")
