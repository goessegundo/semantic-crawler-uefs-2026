"""
Consolidacao preliminar das anotacoes humanas das 44 seeds
(especialista x pesquisador) para avaliacao dos classificadores
de URL / pre-download.

IMPORTANTE:
- Este script trata EXCLUSIVAMENTE do gold das 44 seeds.
- Nao mistura com o gold do pool completo de 408 URLs.
- Nao calcula metricas de classificadores.
- Nao calcula Cohen's kappa.
- Nao gera gold_final definitivo (isso soh depois do retorno do juiz).
- Nao altera as planilhas originais (somente leitura).

Entrada:
    <PROJECT_ROOT>\\out_eval\\pool\\anotacao_especialista_seeds_.xlsx
    <PROJECT_ROOT>\\out_eval\\pool\\anotacao_pesquisador_seeds_.xlsx
    (aba "Anotacao", colunas: id, url_para_avaliar, label, observacoes)

Saida:
    <PROJECT_ROOT>\\out_eval\\gold_seeds_44\\concordancias_especialista_pesquisador_seeds.csv
    <PROJECT_ROOT>\\out_eval\\gold_seeds_44\\divergencias_seeds_para_juiz.xlsx
    <PROJECT_ROOT>\\out_eval\\gold_seeds_44\\casos_incompletos_ou_invalidos_seeds.csv
    <PROJECT_ROOT>\\out_eval\\gold_seeds_44\\resumo_consolidacao_seeds_especialista_pesquisador.md
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from datetime import datetime

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

POOL_DIR = Path(r"<PROJECT_ROOT>\out_eval\pool")
OUT_DIR = Path(r"<PROJECT_ROOT>\out_eval\gold_seeds_44")

FILE_ESPECIALISTA = POOL_DIR / "anotacao_especialista_seeds_.xlsx"
FILE_PESQUISADOR = POOL_DIR / "anotacao_pesquisador_seeds_.xlsx"

EXPECTED_SEEDS = 44
SHEET_NAME = "Anotação"

VALID_LABELS = {"ACCEPT", "REJECT", "PENDENTE"}

# Variações conservadoras aceitas -> label canonico
LABEL_ALIASES = {
    "ACCEPT": "ACCEPT",
    "ACEITAR": "ACCEPT",
    "ACEITO": "ACCEPT",
    "ACCEPTED": "ACCEPT",
    "REJECT": "REJECT",
    "REJEITAR": "REJECT",
    "REJEITADO": "REJECT",
    "REJECTED": "REJECT",
    "PENDENTE": "PENDENTE",
    "PENDING": "PENDENTE",
}


def normalize_label(raw):
    """Retorna (label_normalizado, status) sem inferir valor quando vazio.

    status in {"OK", "MISSING", "INVALID"}
    """
    if raw is None:
        return None, "MISSING"
    s = str(raw).strip()
    if s == "":
        return None, "MISSING"
    s_norm = re.sub(r"\s+", " ", s).strip().upper()
    if s_norm in LABEL_ALIASES:
        return LABEL_ALIASES[s_norm], "OK"
    return s, "INVALID"


def normalize_id(raw):
    """Preserva id como int quando for um numero inteiro (Excel guarda como float)."""
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    return raw


def load_annotations(path: Path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[SHEET_NAME]
    rows = []
    for i in range(2, ws.max_row + 1):
        idv = normalize_id(ws.cell(row=i, column=1).value)
        url = ws.cell(row=i, column=2).value
        label_raw = ws.cell(row=i, column=3).value
        obs = ws.cell(row=i, column=4).value
        if idv is None and (url is None or str(url).strip() == ""):
            continue
        rows.append(
            {
                "row": i,
                "id": idv,
                "url": url,
                "label_raw": label_raw,
                "observacao": obs,
            }
        )
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    esp_rows = load_annotations(FILE_ESPECIALISTA)
    pes_rows = load_annotations(FILE_PESQUISADOR)

    n_esp = len(esp_rows)
    n_pes = len(pes_rows)

    if n_esp != n_pes:
        raise SystemExit(
            f"ERRO: numero de linhas diferente entre especialista ({n_esp}) "
            f"e pesquisador ({n_pes}). Interrompendo para revisao manual."
        )

    n_seeds = n_esp

    esp_by_id = {r["id"]: r for r in esp_rows}
    pes_by_id = {r["id"]: r for r in pes_rows}

    if set(esp_by_id.keys()) != set(pes_by_id.keys()):
        raise SystemExit(
            "ERRO: conjuntos de ids diferentes entre especialista e "
            "pesquisador. Interrompendo para revisao manual."
        )

    concordancias = []
    divergencias = []
    incompletos_invalidos = []

    # contadores para o relatorio
    dist_esp = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "MISSING": 0, "INVALID_LABEL": 0}
    dist_pes = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "MISSING": 0, "INVALID_LABEL": 0}

    concord_por_tipo = {"ACCEPT/ACCEPT": 0, "REJECT/REJECT": 0, "PENDENTE/PENDENTE": 0}
    diverg_por_tipo = {"ACCEPT/REJECT": 0, "ACCEPT/PENDENTE": 0, "REJECT/PENDENTE": 0}

    ids_ordenados = sorted(esp_by_id.keys(), key=lambda x: (x is None, x))

    for _id in ids_ordenados:
        r_esp = esp_by_id[_id]
        r_pes = pes_by_id[_id]

        url_esp = (r_esp["url"] or "").strip() if r_esp["url"] else r_esp["url"]
        url_pes = (r_pes["url"] or "").strip() if r_pes["url"] else r_pes["url"]

        label_esp_norm, status_esp = normalize_label(r_esp["label_raw"])
        label_pes_norm, status_pes = normalize_label(r_pes["label_raw"])

        # distribuicao
        if status_esp == "MISSING":
            dist_esp["MISSING"] += 1
        elif status_esp == "INVALID":
            dist_esp["INVALID_LABEL"] += 1
        else:
            dist_esp[label_esp_norm] += 1

        if status_pes == "MISSING":
            dist_pes["MISSING"] += 1
        elif status_pes == "INVALID":
            dist_pes["INVALID_LABEL"] += 1
        else:
            dist_pes[label_pes_norm] += 1

        url = url_esp if url_esp == url_pes else f"{url_esp} | (pesquisador: {url_pes})"

        # casos incompletos (MISSING) ou invalidos -> nao consolidar automaticamente
        if status_esp != "OK" or status_pes != "OK":
            problemas = []
            if status_esp == "MISSING":
                problemas.append("label_especialista_ausente")
            if status_esp == "INVALID":
                problemas.append("label_especialista_invalido")
            if status_pes == "MISSING":
                problemas.append("label_pesquisador_ausente")
            if status_pes == "INVALID":
                problemas.append("label_pesquisador_invalido")

            incompletos_invalidos.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista_original": r_esp["label_raw"],
                    "label_especialista_normalizado": label_esp_norm if status_esp == "OK" else status_esp,
                    "label_pesquisador_original": r_pes["label_raw"],
                    "label_pesquisador_normalizado": label_pes_norm if status_pes == "OK" else status_pes,
                    "problema_detectado": ";".join(problemas),
                    "observacao_especialista": r_esp["observacao"],
                    "observacao_pesquisador": r_pes["observacao"],
                }
            )
            continue

        # ambos OK -> concordancia ou divergencia
        if label_esp_norm == label_pes_norm:
            tipo = f"{label_esp_norm}/{label_pes_norm}"
            if tipo in concord_por_tipo:
                concord_por_tipo[tipo] += 1
            concordancias.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista": label_esp_norm,
                    "observacao_especialista": r_esp["observacao"],
                    "label_pesquisador": label_pes_norm,
                    "observacao_pesquisador": r_pes["observacao"],
                    "gold_preliminar": label_esp_norm,
                    "status_consolidacao": "CONCORDANCIA",
                }
            )
        else:
            par = tuple(sorted([label_esp_norm, label_pes_norm]))
            tipo_key = "/".join(par)
            if tipo_key in diverg_por_tipo:
                diverg_por_tipo[tipo_key] += 1
            divergencias.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista": label_esp_norm,
                    "observacao_especialista": r_esp["observacao"],
                    "label_pesquisador": label_pes_norm,
                    "observacao_pesquisador": r_pes["observacao"],
                    "label_juiz": None,
                    "observacao_juiz": None,
                }
            )

    total_concordancias = len(concordancias)
    total_divergencias = len(divergencias)
    total_incompletos_invalidos = len(incompletos_invalidos)

    # ---------------------------------------------------------------
    # 1) arquivo de concordancias (CSV)
    # ---------------------------------------------------------------
    concordancias_path = OUT_DIR / "concordancias_especialista_pesquisador_seeds.csv"
    with open(concordancias_path, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "id",
            "url",
            "label_especialista",
            "observacao_especialista",
            "label_pesquisador",
            "observacao_pesquisador",
            "gold_preliminar",
            "status_consolidacao",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in concordancias:
            writer.writerow(row)

    # ---------------------------------------------------------------
    # 2) arquivo de divergencias para o juiz (XLSX)
    # ---------------------------------------------------------------
    divergencias_path = OUT_DIR / "divergencias_seeds_para_juiz.xlsx"
    wb_out = openpyxl.Workbook()

    ws_instr = wb_out.active
    ws_instr.title = "Instruções"
    instrucoes = [
        "INSTRUÇÕES PARA O JUIZ — Divergências das 44 seeds (especialista x pesquisador)",
        "",
        "Contexto: as 44 URLs seed foram avaliadas de forma independente por um "
        "especialista e por um pesquisador. Nesta planilha estão apenas os casos "
        "em que os dois avaliadores discordaram. Sua tarefa é dar o julgamento "
        "final (label_juiz) para cada caso, na aba 'Divergencias'.",
        "",
        "Labels permitidos na coluna label_juiz: ACCEPT, REJECT, PENDENTE.",
        "",
        "ACCEPT: a URL seed indica, pelo que é possível observar/avaliar, "
        "conteúdo substantivo relacionado ao Transtorno do Espectro Autista (TEA).",
        "",
        "REJECT: a URL seed não indica conteúdo substantivo relacionado ao TEA "
        "ou aponta para conteúdo fora do domínio.",
        "",
        "PENDENTE: a URL não pôde ser julgada com segurança por erro, bloqueio, "
        "login, paywall, conteúdo indisponível, redirecionamento problemático, "
        "mídia/PDF não analisável ou dúvida genuína.",
        "",
        "Regra importante: não marcar REJECT se o conteúdo não pôde ser "
        "efetivamente observado. Em caso de dúvida técnica ou impossibilidade "
        "de acesso, usar PENDENTE.",
        "",
        "Preencha a coluna 'label_juiz' (use a lista suspensa) e, se quiser, "
        "justifique brevemente em 'observacao_juiz'.",
    ]
    for i, line in enumerate(instrucoes, start=1):
        cell = ws_instr.cell(row=i, column=1, value=line)
        if i == 1:
            cell.font = Font(bold=True, size=13)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws_instr.column_dimensions["A"].width = 110

    ws_div = wb_out.create_sheet("Divergencias")
    headers = [
        "id",
        "url",
        "label_especialista",
        "observacao_especialista",
        "label_pesquisador",
        "observacao_pesquisador",
        "label_juiz",
        "observacao_juiz",
    ]
    ws_div.append(headers)
    header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    for c in range(1, len(headers) + 1):
        cell = ws_div.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = header_fill

    for row in divergencias:
        ws_div.append(
            [
                row["id"],
                row["url"],
                row["label_especialista"],
                row["observacao_especialista"],
                row["label_pesquisador"],
                row["observacao_pesquisador"],
                row["label_juiz"],
                row["observacao_juiz"],
            ]
        )

    col_widths = {"A": 8, "B": 60, "C": 18, "D": 40, "E": 18, "F": 40, "G": 16, "H": 40}
    for col, width in col_widths.items():
        ws_div.column_dimensions[col].width = width

    n_rows = len(divergencias)
    if n_rows > 0:
        dv = DataValidation(
            type="list",
            formula1='"ACCEPT,REJECT,PENDENTE"',
            allow_blank=True,
            showDropDown=False,
        )
        dv.error = "Use apenas ACCEPT, REJECT ou PENDENTE."
        dv.errorTitle = "Label inválido"
        ws_div.add_data_validation(dv)
        dv.add(f"G2:G{n_rows + 1}")

    wb_out.save(divergencias_path)

    # ---------------------------------------------------------------
    # 3) arquivo de casos incompletos/invalidos (CSV)
    # ---------------------------------------------------------------
    incompletos_path = OUT_DIR / "casos_incompletos_ou_invalidos_seeds.csv"
    with open(incompletos_path, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "id",
            "url",
            "label_especialista_original",
            "label_especialista_normalizado",
            "label_pesquisador_original",
            "label_pesquisador_normalizado",
            "problema_detectado",
            "observacao_especialista",
            "observacao_pesquisador",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in incompletos_invalidos:
            writer.writerow(row)

    # ---------------------------------------------------------------
    # 4) resumo em markdown
    # ---------------------------------------------------------------
    resumo_path = OUT_DIR / "resumo_consolidacao_seeds_especialista_pesquisador.md"
    agora = datetime.now().strftime("%Y-%m-%d %H:%M")

    def fmt_dist(d):
        return "\n".join(f"  - {k}: {v}" for k, v in d.items())

    resumo = f"""# Resumo da consolidação preliminar — 44 seeds (especialista x pesquisador)

Gerado em: {agora}

## Escopo

Este relatório trata **exclusivamente** do gold das 44 URLs seed, usado para
avaliar os classificadores de URL / pré-download. **Não** deve ser confundido
com o gold do pool completo de 408 URLs.

## Números gerais

- Seeds esperadas: {EXPECTED_SEEDS}
- Linhas no arquivo do especialista: {n_esp}
- Linhas no arquivo do pesquisador: {n_pes}
- Seeds efetivamente comparadas: {n_seeds}

## Preenchimento

- Total preenchido pelo especialista (label OK): {dist_esp['ACCEPT'] + dist_esp['REJECT'] + dist_esp['PENDENTE']}
- Total preenchido pelo pesquisador (label OK): {dist_pes['ACCEPT'] + dist_pes['REJECT'] + dist_pes['PENDENTE']}
- Em branco (MISSING) — especialista: {dist_esp['MISSING']}
- Em branco (MISSING) — pesquisador: {dist_pes['MISSING']}
- Labels inválidos — especialista: {dist_esp['INVALID_LABEL']}
- Labels inválidos — pesquisador: {dist_pes['INVALID_LABEL']}

## Distribuição de labels — especialista

{fmt_dist(dist_esp)}

## Distribuição de labels — pesquisador

{fmt_dist(dist_pes)}

## Concordâncias e divergências

- Total de concordâncias: {total_concordancias}
- Total de divergências (enviadas ao juiz): {total_divergencias}
- Total de casos incompletos/inválidos (não consolidados): {total_incompletos_invalidos}

### Concordâncias por tipo

{fmt_dist(concord_por_tipo)}

### Divergências por tipo

{fmt_dist(diverg_por_tipo)}

## Regras aplicadas

### Tratamento de PENDENTE

PENDENTE é tratado como uma decisão explícita e válida do avaliador (não é
"sem resposta"). PENDENTE/PENDENTE conta como concordância normal
(gold_preliminar = PENDENTE). Qualquer combinação envolvendo PENDENTE e
ACCEPT ou REJECT é tratada como divergência e enviada ao juiz.

### Tratamento de células em branco

Célula de label vazia é tratada como MISSING/INCOMPLETO/SEM_RESPOSTA — nunca
convertida automaticamente em PENDENTE. Casos com qualquer avaliador em
branco (ou com label inválido, fora de {{ACCEPT, REJECT, PENDENTE}}) não são
consolidados automaticamente; ficam listados em
`casos_incompletos_ou_invalidos_seeds.csv` para correção/preenchimento manual.

## Próximos passos

1. Revisar `casos_incompletos_ou_invalidos_seeds.csv`, se houver algum caso
   (preenchimento pendente ou labels a corrigir na fonte).
2. Enviar `divergencias_seeds_para_juiz.xlsx` ao segundo especialista/juiz.
3. Após o retorno do juiz, consolidar `label_juiz` com as concordâncias já
   estabelecidas para gerar o `gold_final` das 44 seeds.
4. Só então (mediante autorização) calcular Cohen's kappa e as métricas dos
   classificadores de URL / pré-download sobre esse gold.
"""
    resumo_path.write_text(resumo, encoding="utf-8")

    print("Arquivos gerados:")
    print(f"  - {concordancias_path}")
    print(f"  - {divergencias_path}")
    print(f"  - {incompletos_path}")
    print(f"  - {resumo_path}")
    print()
    print(f"Concordancias: {total_concordancias}")
    print(f"Divergencias (para o juiz): {total_divergencias}")
    print(f"Incompletos/invalidos: {total_incompletos_invalidos}")


if __name__ == "__main__":
    main()
