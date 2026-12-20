#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera as planilhas (.xlsx) de anotação humana e a planilha de consolidação do
gold standard, a partir do pool enriquecido produzido por build_pool_enriched.py.

Não calcula métricas, não roda evaluate_runs.py, não altera decisões das
abordagens — apenas organiza os artefatos já existentes para o fluxo de
anotação (especialista -> pesquisador -> terceiro avaliador em caso de
divergência).

Gera 3 arquivos em --output (default out_eval/pool_gold04):

  anotacao_especialista.xlsx   — apenas itens processáveis (conteúdo observável).
                                  Aba 'Instruções' + aba 'Anotação' com dropdown
                                  ACCEPT/REJECT/PENDENTE. Sem campo de
                                  justificativa obrigatório.
  anotacao_pesquisador.xlsx    — idem, para o segundo avaliador.
  planilha_consolidacao_gold.xlsx
                                — TODOS os itens do pool (processáveis e
                                  pendentes técnicos). Colunas:
                                  id, url, status_tecnico, motivo_tecnico,
                                  label_especialista, label_pesquisador,
                                  divergente, label_terceiro_avaliador,
                                  gold_final, observacoes.
                                  Itens pendente_tecnico já vêm com
                                  gold_final=PENDENTE pré-preenchido (regra 10
                                  do pedido: fora do escopo processável ->
                                  gold_final=PENDENTE, preservando o status
                                  técnico bruto). As demais linhas de
                                  gold_final/divergente ficam vazias até as
                                  planilhas dos avaliadores serem devolvidas —
                                  ver build_gold.py para consolidação
                                  automática nessa etapa.

  anotacao_especialista_pool_completo.xlsx / anotacao_pesquisador_pool_completo.xlsx
                                (--full-pool) — as 408 URLs do POOL COMPLETO
                                (união de tudo classificado ACCEPT por >= 1
                                das 13 pipelines na etapa de classificação de
                                URL — não a interseção, e SEM excluir
                                previamente as pendências técnicas). Estrutura
                                simples: id, url_para_avaliar, label,
                                observações — sem título/trecho. Itens que a
                                especialista/pesquisador não conseguir
                                visualizar (bloqueio, erro, login, CAPTCHA,
                                paywall, timeout, PDF/mídia não visualizável,
                                conteúdo indisponível) devem ser marcados
                                PENDENTE por ela(e) mesma(o), não pré-filtrados
                                pelo script.

Uso:
  python build_annotation_workbooks.py --pool out_eval/pool_gold04/pool_enriched.csv --output out_eval/pool_gold04

  Planilhas do pool completo (408 URLs, estrutura simples):
  python build_annotation_workbooks.py --pool out_eval/pool_gold04/pool_enriched.csv --output out_eval/pool_gold04 --full-pool
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14)
SECTION_FONT = Font(bold=True, size=11)
WRAP = Alignment(wrap_text=True, vertical="top")


def load_pool(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _add_identification_sheet(wb: Workbook) -> None:
    """Aba 'Identificação do Avaliador', comum a todos os modelos de planilha."""
    ws_id = wb.create_sheet("Identificação do Avaliador")
    ws_id.column_dimensions["A"].width = 32
    ws_id.column_dimensions["B"].width = 70
    id_fields = [
        "Nome do avaliador",
        "Papel na avaliação",
        "Formação/titulação",
        "Área de atuação",
        "Instituição",
        "Experiência relacionada ao TEA",
        "Data de início",
        "Data de conclusão",
        "Declaração de anotação independente",
        "Observações gerais",
    ]
    ws_id.cell(row=1, column=1, value="Campo").font = HEADER_FONT
    ws_id.cell(row=1, column=1).fill = HEADER_FILL
    ws_id.cell(row=1, column=2, value="Preenchimento").font = HEADER_FONT
    ws_id.cell(row=1, column=2).fill = HEADER_FILL
    for i, field in enumerate(id_fields, start=2):
        c = ws_id.cell(row=i, column=1, value=field)
        c.font = Font(bold=True)
        c.alignment = WRAP
        ws_id.cell(row=i, column=2).alignment = WRAP

    declar_row = 2 + id_fields.index("Declaração de anotação independente")
    dv_declar = DataValidation(
        type="list", formula1='"Sim, anotei de forma independente,Não"', allow_blank=False,
        showDropDown=False,
    )
    dv_declar.error = "Confirme a declaração de anotação independente antes de devolver a planilha."
    dv_declar.errorTitle = "Confirmação obrigatória"
    ws_id.add_data_validation(dv_declar)
    dv_declar.add(f"B{declar_row}")


# ── Planilha de anotação individual (especialista / pesquisador) ────────────

def build_evaluator_workbook(pool: List[dict], evaluator_label: str, out_path: Path) -> None:
    processavel = [r for r in pool if r.get("status_tecnico") == "processavel"]

    wb = Workbook()

    # Aba Instruções
    ws_i = wb.active
    ws_i.title = "Instruções"
    ws_i.column_dimensions["A"].width = 110
    lines = [
        ("PROTOCOLO DE ANOTAÇÃO — Focused Crawler TEA", TITLE_FONT),
        (f"Dissertação de Mestrado — PGCC/UEFS  |  Avaliador(a): {evaluator_label}", Font(bold=True)),
        ("", None),
        ("1. OBJETIVO", SECTION_FONT),
        ("Você está sendo convidado(a) a participar da etapa de anotação manual de relevância de URLs "
         "coletadas por um crawler focado no tema Transtorno do Espectro Autista (TEA). Sua avaliação "
         "constituirá o conjunto de referência (gold standard) usado para medir o desempenho das "
         "abordagens computacionais comparadas na dissertação.", None),
        ("", None),
        ("2. SUA TAREFA", SECTION_FONT),
        ("Antes de começar, preencha a aba 'Identificação do Avaliador'. Depois, na aba 'Anotação' "
         "você encontrará a lista de URLs processáveis do pool (conteúdo observável por pelo menos "
         "uma abordagem). Para cada URL, ABRA o endereço no navegador e LEIA/OBSERVE o conteúdo real "
         "da página antes de decidir. Registre sua decisão na coluna 'label' usando o menu suspenso "
         "(ACCEPT, REJECT ou PENDENTE). TODOS os itens devem receber uma marcação explícita — não "
         "deixe nenhum item sem preencher.", None),
        ("", None),
        ("3. CRITÉRIO DE RELEVÂNCIA", SECTION_FONT),
        ("ACCEPT — a página ABRIU, você conseguiu ler o conteúdo, e ele trata de TEA de forma "
         "substantiva (atende a pelo menos UM dos critérios abaixo):", None),
        ("  ✔  Descreve o que é TEA (definição, diagnóstico, sintomas, critérios DSM-5/CID-11)", None),
        ("  ✔  Apresenta dados epidemiológicos, prevalência ou estatísticas sobre TEA", None),
        ("  ✔  Discute intervenções, tratamentos ou terapias para TEA", None),
        ("  ✔  Aborda aspectos legais, políticas públicas ou direitos de pessoas com TEA", None),
        ("  ✔  Traz relatos, experiências ou suporte a famílias e cuidadores de pessoas com TEA", None),
        ("  ✔  Publica pesquisa científica ou revisão de literatura sobre TEA", None),
        ("REJECT — a página ABRIU, você CONSEGUIU LER o conteúdo (a página foi efetivamente "
         "observada), mas ele NÃO trata de TEA de forma substantiva (navegação/portal genérico, "
         "outro tema de saúde sem menção a TEA, conteúdo publicitário sem informação sobre TEA). "
         "REJECT exige que o conteúdo tenha sido visto — nunca use REJECT para uma página que você "
         "não conseguiu visualizar.", None),
        ("PENDENTE — a página NÃO PÔDE SER OBSERVADA/JULGADA, por qualquer um destes motivos: "
         "erro ao abrir, bloqueio, tela de login, CAPTCHA, paywall, site fora do ar, timeout/demora "
         "excessiva, conteúdo indisponível, redirecionamento que não resolveu, PDF que não abre ou "
         "não pôde ser lido, ou dúvida genuína sobre a relevância mesmo após ler o conteúdo. "
         "IMPORTANTE: nunca classifique como REJECT uma página cujo conteúdo você não visualizou — "
         "nesses casos o rótulo correto é sempre PENDENTE, escolhido ATIVAMENTE por você no menu "
         "suspenso.", None),
        ("ATENÇÃO — CÉLULA EM BRANCO NÃO É PENDENTE: todos os itens devem receber uma marcação "
         "explícita (ACCEPT, REJECT ou PENDENTE). Se não for possível julgar a página, selecione "
         "PENDENTE no menu suspenso — não deixe a célula vazia. Células em branco serão consideradas "
         "itens NÃO PREENCHIDOS e poderão ser devolvidas a você para complementação antes da "
         "consolidação do gold standard.", None),
        ("", None),
        ("4. COMO PREENCHER", SECTION_FONT),
        ("1. Acesse a aba 'Anotação'.\n"
         "2. Clique na URL na coluna B e ABRA a página no navegador — a decisão deve se basear no "
         "conteúdo REAL da página, visualizado por você.\n"
         "3. As colunas 'Título' e 'Trecho' são apenas APOIO CONTEXTUAL (um resumo automático "
         "extraído pelo crawler) — NÃO substituem a abertura da URL e NÃO devem ser a base da "
         "decisão. Se o trecho parecer relevante mas você não conseguir abrir/confirmar a página, "
         "marque PENDENTE, não ACCEPT.\n"
         "4. Se a URL não abrir, ou o conteúdo não puder ser visualizado por qualquer motivo "
         "(erro, bloqueio, login, CAPTCHA, paywall, timeout, PDF ilegível, redirecionamento quebrado "
         "etc.), marque PENDENTE — nunca REJECT, e nunca deixe em branco.\n"
         "5. Na coluna 'label', selecione ACCEPT, REJECT ou PENDENTE no menu suspenso — TODOS os "
         "itens devem receber uma marcação explícita.\n"
         "6. A coluna 'observações' é OPCIONAL — não é obrigatório justificar a decisão.", None),
        ("", None),
        ("5. OBSERVAÇÕES IMPORTANTES", SECTION_FONT),
        ("• A decisão deve se basear no conteúdo da página efetivamente aberto e lido — nunca "
         "apenas no título, na URL ou no trecho de apoio.\n"
         "• REJECT só é válido para páginas que você conseguiu abrir e observar; se a página não "
         "abriu ou não pôde ser lida, o rótulo é PENDENTE, nunca REJECT.\n"
         "• Todos os itens devem receber uma marcação explícita. Se não for possível julgar a "
         "página, selecione PENDENTE. Células em branco serão consideradas itens não preenchidos e "
         "poderão ser devolvidas para complementação.\n"
         "• Não consulte o(a) outro(a) avaliador(a) — as avaliações devem ser independentes.\n"
         "• Salve o arquivo ao concluir e devolva ao pesquisador.", None),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        cell = ws_i.cell(row=i, column=1, value=text)
        if font:
            cell.font = font
        cell.alignment = WRAP

    # Aba Identificação do Avaliador
    _add_identification_sheet(wb)

    # Aba Anotação
    ws = wb.create_sheet("Anotação")
    headers = ["id", "url", "titulo (apoio contextual)",
               "trecho (apoio contextual — não substitui a abertura da URL)",
               "label", "observações (opcional)"]
    for col, h in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL

    widths = [6, 55, 35, 60, 14, 30]
    for col, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = w

    row = 2
    for item in processavel:
        ws.cell(row=row, column=1, value=int(item["id"]))
        ws.cell(row=row, column=2, value=item["url"])
        ws.cell(row=row, column=3, value=item.get("titulo", ""))
        trecho_cell = ws.cell(row=row, column=4, value=item.get("trecho", ""))
        trecho_cell.alignment = WRAP
        row += 1

    last_row = row - 1
    # allow_blank=False reforça que uma marcação explícita é esperada — o
    # Excel não permite gravar uma célula vazia depois de validada (embora
    # uma célula nunca tocada continue tecnicamente vazia; por isso o
    # relatório de consolidação em build_gold.py também verifica MISSING).
    dv = DataValidation(type="list", formula1='"ACCEPT,REJECT,PENDENTE"', allow_blank=False,
                         showDropDown=False)
    dv.error = ("Selecione ACCEPT, REJECT ou PENDENTE. Todos os itens devem receber uma marcação "
                "explícita — célula em branco será tratada como item não preenchido.")
    dv.errorTitle = "Marcação obrigatória"
    ws.add_data_validation(dv)
    dv.add(f"E2:E{max(last_row, 2)}")

    ws.freeze_panes = "A2"

    wb.save(out_path)
    print(f"[ANOT] {evaluator_label:15s} -> {out_path}  ({len(processavel)} URLs processáveis para anotar)")


# ── Planilha de anotação — POOL COMPLETO (união ACCEPT de >= 1 abordagem) ───

def build_full_pool_workbook(pool: List[dict], evaluator_label: str, out_path: Path) -> None:
    """
    Planilha com as URLs do pool COMPLETO (as 408 — união de tudo classificado
    ACCEPT por >= 1 das 13 pipelines na etapa de classificação de URL, SEM
    excluir previamente as pendências técnicas). Estrutura simples: id,
    url_para_avaliar, label, observações — sem título/trecho. O próprio
    avaliador marca PENDENTE quando não conseguir visualizar/julgar a página
    (bloqueio, erro, login, CAPTCHA, paywall, timeout, PDF/mídia não
    visualizável, conteúdo indisponível), em vez de o script pré-filtrar.
    """
    wb = Workbook()

    # Aba Instruções
    ws_i = wb.active
    ws_i.title = "Instruções"
    ws_i.column_dimensions["A"].width = 110
    lines = [
        ("PROTOCOLO DE ANOTAÇÃO — Focused Crawler TEA (pool completo)", TITLE_FONT),
        (f"Dissertação de Mestrado — PGCC/UEFS  |  Avaliador(a): {evaluator_label}", Font(bold=True)),
        ("", None),
        ("1. OBJETIVO", SECTION_FONT),
        ("Você está sendo convidado(a) a participar da etapa de anotação manual de relevância de URLs "
         "coletadas por um crawler focado no tema Transtorno do Espectro Autista (TEA). Sua avaliação "
         "constituirá o conjunto de referência (gold standard) usado para medir o desempenho das "
         "abordagens computacionais comparadas na dissertação.", None),
        ("", None),
        ("2. SUA TAREFA", SECTION_FONT),
        ("Antes de começar, preencha a aba 'Identificação do Avaliador'. Depois, na aba 'Anotação' "
         "você encontrará o POOL COMPLETO de URLs: a união de tudo que foi classificado como ACCEPT "
         "por pelo menos uma das abordagens do experimento na etapa de classificação de URL — não é "
         "uma interseção, e nenhuma URL foi excluída de antemão por pendência técnica. Para cada "
         "URL, ABRA o endereço no navegador e LEIA/OBSERVE o conteúdo real da página antes de decidir. "
         "Registre sua decisão na coluna 'label' usando o menu suspenso (ACCEPT, REJECT ou PENDENTE). "
         "TODOS os itens devem receber uma marcação explícita — não deixe nenhum item sem preencher.", None),
        ("", None),
        ("3. CRITÉRIO DE RELEVÂNCIA", SECTION_FONT),
        ("ACCEPT — a página está ACESSÍVEL e tem conteúdo SUBSTANTIVO sobre TEA (atende a pelo menos "
         "UM dos critérios abaixo):", None),
        ("  ✔  Descreve o que é TEA (definição, diagnóstico, sintomas, critérios DSM-5/CID-11)", None),
        ("  ✔  Apresenta dados epidemiológicos, prevalência ou estatísticas sobre TEA", None),
        ("  ✔  Discute intervenções, tratamentos ou terapias para TEA", None),
        ("  ✔  Aborda aspectos legais, políticas públicas ou direitos de pessoas com TEA", None),
        ("  ✔  Traz relatos, experiências ou suporte a famílias e cuidadores de pessoas com TEA", None),
        ("  ✔  Publica pesquisa científica ou revisão de literatura sobre TEA", None),
        ("REJECT — a página está ACESSÍVEL, foi OBSERVADA por você, mas NÃO tem conteúdo substantivo "
         "sobre TEA (navegação/portal genérico, outro tema de saúde sem menção a TEA, conteúdo "
         "publicitário sem informação sobre TEA). REJECT exige que o conteúdo tenha sido efetivamente "
         "visualizado — nunca use REJECT para uma página que você não conseguiu ver.", None),
        ("PENDENTE — a página NÃO está acessível, ou não pôde ser observada/julgada, por qualquer um "
         "destes motivos: bloqueada, com erro, tela de login, CAPTCHA, paywall, site fora do ar, "
         "timeout/demora excessiva, conteúdo indisponível, redirecionamento que não resolveu, PDF ou "
         "mídia que não abre/não pôde ser visualizado(a), ou dúvida genuína sobre a relevância mesmo "
         "após ler o conteúdo. IMPORTANTE: NUNCA classifique como REJECT uma página cujo conteúdo "
         "você não visualizou — nesses casos o rótulo correto é sempre PENDENTE, escolhido "
         "ATIVAMENTE por você no menu suspenso.", None),
        ("ATENÇÃO — CÉLULA EM BRANCO NÃO É PENDENTE: todos os itens devem receber uma marcação "
         "explícita (ACCEPT, REJECT ou PENDENTE). Se não for possível julgar a página, selecione "
         "PENDENTE no menu suspenso — não deixe a célula vazia. Células em branco serão consideradas "
         "itens NÃO PREENCHIDOS e poderão ser devolvidas a você para complementação antes da "
         "consolidação do gold standard.", None),
        ("", None),
        ("4. COMO PREENCHER", SECTION_FONT),
        ("1. Acesse a aba 'Anotação'.\n"
         "2. Clique na URL na coluna 'url_para_avaliar' e ABRA a página no navegador — a decisão deve "
         "se basear no conteúdo REAL da página, visualizado por você (esta planilha não traz título "
         "nem trecho de apoio; a leitura da página é sempre necessária).\n"
         "3. Se a URL não abrir, ou o conteúdo não puder ser visualizado por qualquer motivo (erro, "
         "bloqueio, login, CAPTCHA, paywall, timeout, PDF/mídia ilegível, redirecionamento quebrado, "
         "conteúdo indisponível etc.), marque PENDENTE — nunca REJECT, e nunca deixe em branco.\n"
         "4. Na coluna 'label', selecione ACCEPT, REJECT ou PENDENTE no menu suspenso — TODOS os "
         "itens devem receber uma marcação explícita.\n"
         "5. A coluna 'observações' é OPCIONAL — não é obrigatório justificar a decisão.", None),
        ("", None),
        ("5. OBSERVAÇÕES IMPORTANTES", SECTION_FONT),
        ("• A decisão deve se basear no conteúdo da página efetivamente aberto e lido — nunca "
         "apenas na URL.\n"
         "• REJECT só é válido para páginas que você conseguiu abrir e observar; se a página não "
         "abriu ou não pôde ser lida, o rótulo é PENDENTE, nunca REJECT.\n"
         "• Este pool inclui URLs com pendência técnica conhecida (erro, bloqueio, timeout etc.) — "
         "elas não foram pré-filtradas; é esperado que várias recebam PENDENTE.\n"
         "• Todos os itens devem receber uma marcação explícita. Células em branco serão consideradas "
         "itens não preenchidos e poderão ser devolvidas para complementação.\n"
         "• Não consulte o(a) outro(a) avaliador(a) — as avaliações devem ser independentes.\n"
         "• Salve o arquivo ao concluir e devolva ao pesquisador.", None),
    ]
    for i, (text, font) in enumerate(lines, start=1):
        cell = ws_i.cell(row=i, column=1, value=text)
        if font:
            cell.font = font
        cell.alignment = WRAP

    # Aba Identificação do Avaliador
    _add_identification_sheet(wb)

    # Aba Anotação — estrutura simples: id, url_para_avaliar, label, observações
    ws = wb.create_sheet("Anotação")
    headers = ["id", "url_para_avaliar", "label", "observações"]
    for col, h in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL

    widths = [6, 90, 14, 30]
    for col, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = w

    row = 2
    for item in pool:
        ws.cell(row=row, column=1, value=int(item["id"]))
        ws.cell(row=row, column=2, value=item["url"])
        row += 1

    last_row = row - 1
    dv = DataValidation(type="list", formula1='"ACCEPT,REJECT,PENDENTE"', allow_blank=False,
                         showDropDown=False)
    dv.error = ("Selecione ACCEPT, REJECT ou PENDENTE. Todos os itens devem receber uma marcação "
                "explícita — célula em branco será tratada como item não preenchido.")
    dv.errorTitle = "Marcação obrigatória"
    ws.add_data_validation(dv)
    dv.add(f"C2:C{max(last_row, 2)}")

    ws.freeze_panes = "A2"

    wb.save(out_path)
    print(f"[ANOT] {evaluator_label:15s} -> {out_path}  ({len(pool)} URLs do pool completo para anotar)")


# ── Planilha de consolidação (controle do pesquisador) ───────────────────────

def build_consolidation_workbook(pool: List[dict], out_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Consolidação Gold"

    headers = [
        "id", "url", "status_tecnico", "motivo_tecnico",
        "label_especialista", "label_pesquisador", "divergente",
        "label_terceiro_avaliador", "gold_final", "observacoes",
    ]
    for col, h in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL

    widths = [6, 55, 16, 20, 16, 16, 12, 20, 12, 30]
    for col, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = w

    row = 2
    for item in pool:
        ws.cell(row=row, column=1, value=int(item["id"]))
        ws.cell(row=row, column=2, value=item["url"])
        ws.cell(row=row, column=3, value=item["status_tecnico"])
        ws.cell(row=row, column=4, value=item.get("motivo_tecnico", ""))
        # label_especialista / label_pesquisador / label_terceiro_avaliador:
        # deixados em branco aqui — preenchidos depois de coletar as planilhas
        # individuais (build_gold.py consolida automaticamente).
        if item["status_tecnico"] == "pendente_tecnico":
            # Regra 10 do pedido: fora do escopo processável -> gold_final =
            # PENDENTE, preservando o status técnico bruto (colunas 3/4).
            ws.cell(row=row, column=9, value="PENDENTE")
            ws.cell(row=row, column=10, value="Pendência técnica — sem conteúdo observável em nenhuma abordagem")
        row += 1

    ws.freeze_panes = "A2"
    wb.save(out_path)

    n_pend_tec = sum(1 for r in pool if r["status_tecnico"] == "pendente_tecnico")
    n_proc = len(pool) - n_pend_tec
    print(f"[ANOT] Consolidação    -> {out_path}  ({len(pool)} itens: {n_proc} processáveis + {n_pend_tec} pendentes técnicos)")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Gera planilhas de anotação humana e de consolidação do gold standard.")
    p.add_argument("--pool", required=True, help="pool_enriched.csv gerado por build_pool_enriched.py")
    p.add_argument("--output", default="out_eval/pool_gold04", help="Diretório de saída.")
    p.add_argument("--suffix", default="",
                    help="Sufixo inserido no nome dos arquivos gerados (ex.: '_corrigida'), para "
                         "publicar uma nova revisão sem sobrescrever a anterior.")
    p.add_argument("--skip-consolidation", action="store_true",
                    help="Não gera/regrava planilha_consolidacao_gold.xlsx (útil ao publicar só uma "
                         "correção de texto das planilhas de avaliador).")
    p.add_argument("--full-pool", action="store_true",
                    help="Gera anotacao_especialista_pool_completo.xlsx e "
                         "anotacao_pesquisador_pool_completo.xlsx com as 408 URLs do pool completo "
                         "(união ACCEPT de >= 1 abordagem, sem excluir pendências técnicas), estrutura "
                         "simples (id, url_para_avaliar, label, observações). Não gera as planilhas "
                         "'processáveis apenas' nem a consolidação nesta chamada.")
    a = p.parse_args()

    pool_path = Path(a.pool)
    if not pool_path.exists():
        raise SystemExit(f"[ERRO] Pool não encontrado: {pool_path}")

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = load_pool(pool_path)
    print(f"\n[ANOT] Pool carregado: {len(pool)} itens ({pool_path})\n")

    if a.full_pool:
        build_full_pool_workbook(pool, "Especialista", out_dir / "anotacao_especialista_pool_completo.xlsx")
        build_full_pool_workbook(pool, "Pesquisador", out_dir / "anotacao_pesquisador_pool_completo.xlsx")
        print()
        return

    sfx = a.suffix
    build_evaluator_workbook(pool, "Especialista", out_dir / f"anotacao_especialista{sfx}.xlsx")
    build_evaluator_workbook(pool, "Pesquisador", out_dir / f"anotacao_pesquisador{sfx}.xlsx")
    if not a.skip_consolidation:
        build_consolidation_workbook(pool, out_dir / f"planilha_consolidacao_gold{sfx}.xlsx")
    print()


if __name__ == "__main__":
    main()
