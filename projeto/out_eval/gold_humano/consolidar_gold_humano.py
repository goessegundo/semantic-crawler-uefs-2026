# -*- coding: utf-8 -*-
"""
Consolidacao preliminar das anotacoes humanas (especialista x pesquisador)
para o pool completo. Gera artefatos derivados em out_eval/gold_humano/.

NAO calcula metricas de classificadores, NAO roda evaluate_runs.py,
NAO gera gold_final definitivo, NAO calcula kappa.
"""
import re
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

BASE = Path(__file__).resolve().parent  # out_eval/gold_humano
IN_DIR = BASE.parent / "pool_gold04"
OUT_DIR = BASE

ESPECIALISTA_PATH = IN_DIR / "anotacao_especialista_pool_completo_.xlsx"
PESQUISADOR_PATH = IN_DIR / "anotacao_pesquisador_pool_completo_.xlsx"

VALID_LABELS = {"ACCEPT", "REJECT", "PENDENTE"}

# Variacoes conservadoras aceitas -> normalizado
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
    "PENDENTES": "PENDENTE",
}


def normalize_label(raw):
    """Retorna (label_normalizado, status) onde status in
    {'OK','MISSING','INVALID_LABEL'}"""
    if raw is None:
        return None, "MISSING"
    s = str(raw).strip()
    if s == "":
        return None, "MISSING"
    s_up = re.sub(r"\s+", " ", s).strip().upper()
    if s_up in LABEL_ALIASES:
        return LABEL_ALIASES[s_up], "OK"
    return s, "INVALID_LABEL"  # mantem valor original para relatorio


def load_rows(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["Anotação"]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        _id, url, label, obs = row[0], row[1], row[2], row[3]
        if _id is None and url is None:
            continue
        rows.append(
            {
                "id": int(_id) if _id is not None else None,
                "url": url,
                "label_original": label,
                "observacao": obs,
            }
        )
    return rows


def main():
    esp_rows = load_rows(ESPECIALISTA_PATH)
    pes_rows = load_rows(PESQUISADOR_PATH)

    esp_by_id = {r["id"]: r for r in esp_rows}
    pes_by_id = {r["id"]: r for r in pes_rows}

    ids_esp = set(esp_by_id.keys())
    ids_pes = set(pes_by_id.keys())
    ids_only_esp = ids_esp - ids_pes
    ids_only_pes = ids_pes - ids_esp
    common_ids = sorted(ids_esp & ids_pes)

    # URL esperada = uniao das urls dos dois arquivos (pool completo)
    urls_all = set(r["url"] for r in esp_rows) | set(r["url"] for r in pes_rows)

    concordancias = []
    divergencias = []
    incompletos = []
    invalidos_extra = []  # reservado para casos invalid label que tambem sao tratados em incompletos

    label_dist_esp = Counter()
    label_dist_pes = Counter()

    concord_por_tipo = Counter()
    diverg_por_tipo = Counter()

    total_incompletos = 0
    total_invalidos = 0

    for _id in common_ids:
        e = esp_by_id[_id]
        p = pes_by_id[_id]

        lbl_e, status_e = normalize_label(e["label_original"])
        lbl_p, status_p = normalize_label(p["label_original"])

        label_dist_esp[lbl_e if status_e == "OK" else status_e] += 1
        label_dist_pes[lbl_p if status_p == "OK" else status_p] += 1

        url = e["url"] if e["url"] == p["url"] else f"{e['url']} | DIVERGENTE:{p['url']}"

        # Caso invalido (nao MISSING, mas fora dos labels validos)
        if status_e == "INVALID_LABEL" or status_p == "INVALID_LABEL":
            problema = []
            if status_e == "INVALID_LABEL":
                problema.append(f"label_especialista_invalido={e['label_original']!r}")
            if status_p == "INVALID_LABEL":
                problema.append(f"label_pesquisador_invalido={p['label_original']!r}")
            incompletos.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista_original": e["label_original"],
                    "label_especialista_normalizado": status_e,
                    "label_pesquisador_original": p["label_original"],
                    "label_pesquisador_normalizado": status_p,
                    "problema_detectado": "; ".join(problema),
                    "observacao_especialista": e["observacao"],
                    "observacao_pesquisador": p["observacao"],
                }
            )
            total_invalidos += 1
            continue

        # Caso incompleto (algum MISSING)
        if status_e == "MISSING" or status_p == "MISSING":
            faltando = []
            if status_e == "MISSING":
                faltando.append("especialista_ausente")
            if status_p == "MISSING":
                faltando.append("pesquisador_ausente")
            incompletos.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista_original": e["label_original"],
                    "label_especialista_normalizado": status_e,
                    "label_pesquisador_original": p["label_original"],
                    "label_pesquisador_normalizado": status_p,
                    "problema_detectado": "; ".join(faltando),
                    "observacao_especialista": e["observacao"],
                    "observacao_pesquisador": p["observacao"],
                }
            )
            total_incompletos += 1
            continue

        # Ambos OK -> concordancia ou divergencia
        if lbl_e == lbl_p:
            concordancias.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista": lbl_e,
                    "observacao_especialista": e["observacao"],
                    "label_pesquisador": lbl_p,
                    "observacao_pesquisador": p["observacao"],
                    "gold_preliminar": lbl_e,
                    "status_consolidacao": "CONCORDANCIA",
                }
            )
            concord_por_tipo[f"{lbl_e}/{lbl_p}"] += 1
        else:
            divergencias.append(
                {
                    "id": _id,
                    "url": url,
                    "label_especialista": lbl_e,
                    "observacao_especialista": e["observacao"],
                    "label_pesquisador": lbl_p,
                    "observacao_pesquisador": p["observacao"],
                }
            )
            par = "/".join(sorted([lbl_e, lbl_p]))
            diverg_por_tipo[par] += 1

    # IDs presentes em apenas um dos arquivos -> tambem sao incompletos
    for _id in sorted(ids_only_esp):
        e = esp_by_id[_id]
        lbl_e, status_e = normalize_label(e["label_original"])
        incompletos.append(
            {
                "id": _id,
                "url": e["url"],
                "label_especialista_original": e["label_original"],
                "label_especialista_normalizado": status_e,
                "label_pesquisador_original": None,
                "label_pesquisador_normalizado": "MISSING",
                "problema_detectado": "id_ausente_no_arquivo_pesquisador",
                "observacao_especialista": e["observacao"],
                "observacao_pesquisador": None,
            }
        )
        total_incompletos += 1

    for _id in sorted(ids_only_pes):
        p = pes_by_id[_id]
        lbl_p, status_p = normalize_label(p["label_original"])
        incompletos.append(
            {
                "id": _id,
                "url": p["url"],
                "label_especialista_original": None,
                "label_especialista_normalizado": "MISSING",
                "label_pesquisador_original": p["label_original"],
                "label_pesquisador_normalizado": status_p,
                "problema_detectado": "id_ausente_no_arquivo_especialista",
                "observacao_especialista": None,
                "observacao_pesquisador": p["observacao"],
            }
        )
        total_incompletos += 1

    # ---------- Totais gerais para o relatorio de qualidade ----------
    total_esp_rows = len(esp_rows)
    total_pes_rows = len(pes_rows)

    def fill_counts(rows):
        preenchido = 0
        branco = 0
        invalido = 0
        for r in rows:
            lbl, status = normalize_label(r["label_original"])
            if status == "OK":
                preenchido += 1
            elif status == "MISSING":
                branco += 1
            else:
                invalido += 1
        return preenchido, branco, invalido

    esp_preenchido, esp_branco, esp_invalido = fill_counts(esp_rows)
    pes_preenchido, pes_branco, pes_invalido = fill_counts(pes_rows)

    def full_label_distribution(rows):
        dist = Counter({"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0, "MISSING": 0, "INVALID_LABEL": 0})
        for r in rows:
            lbl, status = normalize_label(r["label_original"])
            if status == "OK":
                dist[lbl] += 1
            else:
                dist[status] += 1
        return dist

    dist_esp_full = full_label_distribution(esp_rows)
    dist_pes_full = full_label_distribution(pes_rows)

    total_concordancias = len(concordancias)
    total_divergencias = len(divergencias)

    # ================= Gerar arquivos de saida =================

    # 1) concordancias CSV
    import csv

    concord_path = OUT_DIR / "concordancias_especialista_pesquisador.csv"
    with open(concord_path, "w", newline="", encoding="utf-8-sig") as f:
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
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in sorted(concordancias, key=lambda r: r["id"]):
            w.writerow(row)

    # 2) divergencias XLSX para o juiz
    diverg_path = OUT_DIR / "divergencias_para_juiz.xlsx"
    wb_juiz = openpyxl.Workbook()

    ws_instr = wb_juiz.active
    ws_instr.title = "Instrucoes"
    instrucoes_texto = [
        "INSTRUCOES PARA O JUIZ / ARBITRO",
        "",
        "Contexto: as anotacoes do especialista e do pesquisador divergiram para os",
        "casos listados na aba 'Divergencias'. Sua tarefa e definir o label final",
        "(label_juiz) para cada URL, com base no conteudo observado.",
        "",
        "Labels permitidos na coluna 'label_juiz' (selecione da lista suspensa):",
        "  - ACCEPT",
        "  - REJECT",
        "  - PENDENTE",
        "",
        "Definicoes:",
        "",
        "ACCEPT: a pagina possui conteudo substantivo relacionado ao Transtorno",
        "do Espectro Autista (TEA).",
        "",
        "REJECT: a pagina foi acessada/observada, mas nao possui conteudo",
        "substantivo relacionado ao TEA.",
        "",
        "PENDENTE: a pagina nao pode ser julgada com seguranca por erro, bloqueio,",
        "login, paywall, conteudo indisponivel, conteudo nao observavel,",
        "redirecionamento problematico, midia/PDF nao analisavel ou duvida genuina.",
        "",
        "Regras importantes:",
        "- Nao marcar REJECT se o conteudo nao foi efetivamente observado.",
        "- Em caso de duvida tecnica ou impossibilidade de acesso, usar PENDENTE.",
        "- Preencha 'observacao_juiz' sempre que julgar necessario justificar a",
        "  decisao, especialmente em casos PENDENTE.",
    ]
    for i, line in enumerate(instrucoes_texto, start=1):
        cell = ws_instr.cell(row=i, column=1, value=line)
        if i == 1:
            cell.font = Font(bold=True, size=13)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws_instr.column_dimensions["A"].width = 100

    ws_d = wb_juiz.create_sheet("Divergencias")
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
    ws_d.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws_d.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")

    divergencias_sorted = sorted(divergencias, key=lambda r: r["id"])
    for row in divergencias_sorted:
        ws_d.append(
            [
                row["id"],
                row["url"],
                row["label_especialista"],
                row["observacao_especialista"],
                row["label_pesquisador"],
                row["observacao_pesquisador"],
                None,
                None,
            ]
        )

    n_data_rows = len(divergencias_sorted)
    if n_data_rows > 0:
        dv = DataValidation(
            type="list",
            formula1='"ACCEPT,REJECT,PENDENTE"',
            allow_blank=True,
            showDropDown=False,
            showErrorMessage=True,
        )
        dv.error = "Valor invalido. Use ACCEPT, REJECT ou PENDENTE."
        dv.errorTitle = "Label invalido"
        ws_d.add_data_validation(dv)
        dv.add(f"G2:G{n_data_rows + 1}")

    widths = {"A": 8, "B": 60, "C": 18, "D": 30, "E": 18, "F": 30, "G": 14, "H": 40}
    for col, width in widths.items():
        ws_d.column_dimensions[col].width = width

    wb_juiz.save(diverg_path)

    # 3) casos incompletos/invalidos CSV
    incompletos_path = OUT_DIR / "casos_incompletos_ou_invalidos.csv"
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
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in sorted(incompletos, key=lambda r: r["id"]):
            w.writerow(row)

    # 4) Resumo Markdown
    resumo_path = OUT_DIR / "resumo_consolidacao_especialista_pesquisador.md"

    def fmt_dist(dist):
        return (
            f"  - ACCEPT: {dist['ACCEPT']}\n"
            f"  - REJECT: {dist['REJECT']}\n"
            f"  - PENDENTE: {dist['PENDENTE']}\n"
            f"  - MISSING: {dist['MISSING']}\n"
            f"  - INVALID_LABEL: {dist['INVALID_LABEL']}\n"
        )

    md = f"""# Resumo da consolidacao preliminar (especialista x pesquisador)

Gerado a partir de:
- `out_eval/pool_gold04/anotacao_especialista_pool_completo_.xlsx`
- `out_eval/pool_gold04/anotacao_pesquisador_pool_completo_.xlsx`

Este e um passo **preliminar** de consolidacao das anotacoes humanas. Nenhuma
metrica de classificador foi calculada, `evaluate_runs.py` nao foi executado,
e o gold standard final ainda **nao** foi gerado.

## Escopo analisado

- Total de URLs unicas observadas nos dois arquivos: **{len(urls_all)}**
- Linhas no arquivo do especialista: **{total_esp_rows}**
- Linhas no arquivo do pesquisador: **{total_pes_rows}**
- IDs em comum entre os dois arquivos: **{len(common_ids)}**
- IDs presentes somente no arquivo do especialista: **{len(ids_only_esp)}**
- IDs presentes somente no arquivo do pesquisador: **{len(ids_only_pes)}**

## Preenchimento por avaliador

- Especialista: preenchido={esp_preenchido}, em branco={esp_branco}, label invalido={esp_invalido}
- Pesquisador: preenchido={pes_preenchido}, em branco={pes_branco}, label invalido={pes_invalido}

## Distribuicao de labels (todas as linhas de cada arquivo)

Especialista:
{fmt_dist(dist_esp_full)}
Pesquisador:
{fmt_dist(dist_pes_full)}

## Resultado da consolidacao (apenas IDs em comum, ambos com label valido)

- Total de concordancias: **{total_concordancias}**
- Total de divergencias enviadas ao juiz: **{total_divergencias}**
- Total de casos incompletos/invalidos (nao consolidados automaticamente): **{total_incompletos + total_invalidos}**
  - Incompletos (algum avaliador ausente/em branco ou ID exclusivo de um arquivo): {total_incompletos}
  - Invalidos (label fora de ACCEPT/REJECT/PENDENTE): {total_invalidos}

### Concordancias por tipo

- ACCEPT/ACCEPT: {concord_por_tipo.get('ACCEPT/ACCEPT', 0)}
- REJECT/REJECT: {concord_por_tipo.get('REJECT/REJECT', 0)}
- PENDENTE/PENDENTE: {concord_por_tipo.get('PENDENTE/PENDENTE', 0)}

### Divergencias por tipo

- ACCEPT/REJECT: {diverg_por_tipo.get('ACCEPT/REJECT', 0)}
- ACCEPT/PENDENTE: {diverg_por_tipo.get('ACCEPT/PENDENTE', 0)}
- PENDENTE/REJECT: {diverg_por_tipo.get('PENDENTE/REJECT', 0)}

## Regras aplicadas

**PENDENTE:** tratado como um label valido e explicito. `PENDENTE x PENDENTE` e
concordancia (`gold_preliminar = PENDENTE`). Qualquer combinacao de PENDENTE
com ACCEPT ou REJECT e tratada como divergencia e enviada ao juiz — PENDENTE
nunca e resolvido automaticamente a favor do outro avaliador.

**Celulas em branco:** nunca sao convertidas em PENDENTE. Uma celula vazia e
tratada como MISSING/SEM_RESPOSTA. Se qualquer avaliador estiver com label
MISSING para um dado ID, o caso NAO e consolidado (nem como concordancia, nem
como divergencia tematica) e vai para o arquivo de casos incompletos, para
posterior preenchimento pelo avaliador responsavel.

**Labels invalidos:** qualquer valor que nao seja uma variacao reconhecida de
ACCEPT, REJECT ou PENDENTE e marcado como INVALID_LABEL e listado no arquivo
de casos incompletos/invalidos para correcao manual — nao e consolidado.

## Arquivos gerados

- `concordancias_especialista_pesquisador.csv`
- `divergencias_para_juiz.xlsx`
- `casos_incompletos_ou_invalidos.csv`
- `resumo_consolidacao_especialista_pesquisador.md` (este arquivo)

## Proximos passos (apos retorno do juiz)

1. Coletar a planilha `divergencias_para_juiz.xlsx` preenchida pelo juiz
   (coluna `label_juiz` obrigatoriamente ACCEPT, REJECT ou PENDENTE).
2. Resolver os casos incompletos/invalidos: solicitar preenchimento das
   celulas em branco e correcao dos labels invalidos junto aos avaliadores
   responsaveis.
3. Somente entao consolidar `gold_final`: concordancias (gold_preliminar) +
   decisoes do juiz para as divergencias + casos incompletos resolvidos.
4. Gerar `relevance_judgments.csv` definitivo a partir do `gold_final`.
5. Calcular Cohen's kappa entre especialista e pesquisador (mediante
   autorizacao explicita).
6. Somente depois disso, retomar o calculo de metricas das abordagens
   classificadoras (ex.: `evaluate_runs.py`), fora do escopo deste passo.
"""
    resumo_path.write_text(md, encoding="utf-8")

    # ---------- imprime relatorio no console para o usuario ----------
    print("=== RELATORIO DE QUALIDADE DAS ANOTACOES ===")
    print(f"Total de URLs unicas (uniao dos dois arquivos): {len(urls_all)}")
    print(f"Linhas no arquivo do especialista: {total_esp_rows}")
    print(f"Linhas no arquivo do pesquisador: {total_pes_rows}")
    print(f"IDs em comum: {len(common_ids)} | so-especialista: {len(ids_only_esp)} | so-pesquisador: {len(ids_only_pes)}")
    print()
    print(f"Especialista -> preenchido={esp_preenchido} branco={esp_branco} invalido={esp_invalido}")
    print(f"Pesquisador  -> preenchido={pes_preenchido} branco={pes_branco} invalido={pes_invalido}")
    print()
    print("Distribuicao especialista:", dict(dist_esp_full))
    print("Distribuicao pesquisador:", dict(dist_pes_full))
    print()
    print(f"Concordancias: {total_concordancias} | Divergencias: {total_divergencias}")
    print(f"Concordancias por tipo: {dict(concord_por_tipo)}")
    print(f"Divergencias por tipo: {dict(diverg_por_tipo)}")
    print(f"Casos incompletos: {total_incompletos} | Casos invalidos: {total_invalidos}")
    print()
    print("Arquivos gerados:")
    print(f" - {concord_path}")
    print(f" - {diverg_path}")
    print(f" - {incompletos_path}")
    print(f" - {resumo_path}")


if __name__ == "__main__":
    main()
