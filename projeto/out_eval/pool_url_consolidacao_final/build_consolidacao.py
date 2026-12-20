"""
Rodada 4 -- Consolidacao final da avaliacao principal do classificador de
URL / pre-download.

SOMENTE LEITURA e SOMENTE FORMATACAO: nao recalcula nenhuma metrica, nao
reexecuta McNemar/bootstrap, nao reexecuta classificadores. Le exclusivamente
os artefatos ja gerados nas Rodadas 1, 2 e 3 e monta a sintese final.

Le:
  - out_eval/pool_url_metrics_r1/metrics_r1_full.json
  - out_eval/pool_url_metrics_r2/mcnemar_r2.json
  - out_eval/pool_url_metrics_r3/bootstrap_r3.json

Gera, em out_eval/pool_url_consolidacao_final/:
  - consolidacao_url_final.md
  - consolidacao_url_final.json
"""
import json
from pathlib import Path

ROOT = Path(r"<PROJECT_ROOT>")
R1 = ROOT / "out_eval" / "pool_url_metrics_r1" / "metrics_r1_full.json"
R2 = ROOT / "out_eval" / "pool_url_metrics_r2" / "mcnemar_r2.json"
R3 = ROOT / "out_eval" / "pool_url_metrics_r3" / "bootstrap_r3.json"
OUT_DIR = ROOT / "out_eval" / "pool_url_consolidacao_final"

r1 = json.loads(R1.read_text(encoding="utf-8"))
r2 = json.loads(R2.read_text(encoding="utf-8"))
r3 = json.loads(R3.read_text(encoding="utf-8"))

assert r1["todas_abordagens_309"] is True
assert r1["gold_counts"] == {"ACCEPT": 129, "REJECT": 180, "PENDENTE": 99}
assert r1["n_tematico_esperado"] == 309

by_aid = {row["approach_id"]: row for row in r1["results"]}

LABELS = {
    "onto": "Ontologia (grafo)",
    "llm_gemini_representativo_google_scholar": "Gemini + Scholar",
    "llm_gemini_representativo_google_geral": "Gemini + Google Geral",
    "llm_gemini_representativo_ontologia": "Gemini + Ontologia",
    "llm_deepseek_representativo_google_scholar": "DeepSeek + Scholar",
    "llm_deepseek_representativo_google_geral": "DeepSeek + Google Geral",
    "llm_deepseek_representativo_ontologia": "DeepSeek + Ontologia",
    "llm_ollama_gemma2_representativo_google_scholar": "Gemma2:2b + Scholar",
    "llm_ollama_gemma2_representativo_google_geral": "Gemma2:2b + Google Geral",
    "llm_ollama_gemma2_representativo_ontologia": "Gemma2:2b + Ontologia",
    "emb_representativo_google_scholar": "Embedding + Scholar",
    "emb_representativo_google_geral": "Embedding + Google Geral",
    "emb_representativo_ontologia": "Embedding + Ontologia",
}
ORDER = list(LABELS.keys())

def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"

# ---------------------------------------------------------------------------
# Tabela principal (P/R/F1/tempo, base TP/FP/FN/TN)
# ---------------------------------------------------------------------------
main_header = "| Abordagem | TP | FP | FN | TN | Precision | Recall | F1 | Tempo médio (ms/URL) |"
main_sep    = "|---|--:|--:|--:|--:|--:|--:|--:|--:|"
main_rows = []
for aid in ORDER:
    row = by_aid[aid]
    main_rows.append(
        f"| {LABELS[aid]} | {row['TP']} | {row['FP']} | {row['FN']} | {row['TN']} | "
        f"{f(row['precision'])} | {f(row['recall'])} | {f(row['f1'])} | {row['time_ms']['mean_ms']:.1f} |"
    )

# ---------------------------------------------------------------------------
# Tabela complementar de diagnostico (Accuracy/Specificity/BA/MCC)
# ---------------------------------------------------------------------------
diag_header = "| Abordagem | Accuracy | Specificity | Balanced Accuracy | MCC |"
diag_sep    = "|---|--:|--:|--:|--:|"
diag_rows = []
for aid in ORDER:
    row = by_aid[aid]
    diag_rows.append(
        f"| {LABELS[aid]} | {f(row['accuracy'])} | {f(row['specificity'])} | "
        f"{f(row['balanced_accuracy'])} | {f(row['mcc'])} |"
    )

# ---------------------------------------------------------------------------
# McNemar (R2) e Bootstrap (R3) -- resumo textual a partir dos artefatos existentes
# ---------------------------------------------------------------------------
mcnemar_by_label = {c["label"]: c for c in r2["comparisons"]}
boot_by_label = r3["comparisons"]

md = []
md.append("# Consolidação final — Avaliação principal do classificador de URL / pré-download")
md.append("")
md.append(
    "> Síntese das Rodadas 0-3. **Não recalcula nada** — consolida resultados já "
    "produzidos e persistidos. Esta é a avaliação do **classificador de URL "
    "(pré-download) sobre o pool controlado de 408 URLs**, não uma avaliação "
    "end-to-end do focused crawler. Harvest Rate, Irrelevance Ratio, trajetória "
    "de crawling, cobertura de coleta e métricas fim-a-fim pertencem a outro "
    "nível analítico e **não devem ser inferidos a partir desta consolidação**."
)
md.append("")

md.append("## 1. Universo da avaliação")
md.append("")
md.append("- Pool total: **408 URLs**")
md.append("- Gold ACCEPT: **129**")
md.append("- Gold REJECT: **180**")
md.append("- Gold PENDENTE: **99** (excluído das métricas temáticas, nunca convertido em REJECT)")
md.append("- Universo temático (ACCEPT+REJECT): **309 URLs**")
md.append(
    "- As **13 abordagens foram avaliadas exatamente sobre as mesmas 309 URLs "
    "temáticas** (confirmado na Rodada 1 — `todas_abordagens_309 = True`)."
)
md.append(
    "- **Não houve predição PENDENTE de nenhuma abordagem dentro do universo "
    "temático de 309** — o único caso técnico PENDENTE (Gemini+Scholar, falha "
    "HTTP 500, Rodada 0) recai sobre uma URL cujo próprio gold é PENDENTE, "
    "portanto já estava fora do universo temático antes de qualquer contagem."
)
md.append("")

md.append("## 2. Síntese descritiva principal (Precision / Recall / F1 / tempo)")
md.append("")
md.append(main_header)
md.append(main_sep)
md.extend(main_rows)
md.append("")
md.append(
    "*Base de TP/FP/FN/TN: gold temático (129 ACCEPT + 180 REJECT = 309), "
    "predição da abordagem sobre a mesma URL. Tempo médio inclui todas as "
    "408 tentativas por abordagem, inclusive a única falha técnica (Rodada 0/1).*"
)
md.append("")

md.append("## 3. Métricas complementares de diagnóstico")
md.append("")
md.append(
    "*Accuracy, Specificity, Balanced Accuracy e MCC — apenas diagnóstico "
    "complementar. Não usadas isoladamente para declarar melhor classificador.*"
)
md.append("")
md.append(diag_header)
md.append(diag_sep)
md.extend(diag_rows)
md.append("")

md.append("## 4. Principais padrões observados")
md.append("")

md.append("### DeepSeek (3 variantes: Scholar, Google Geral, Ontologia)")
md.append("")
md.append(
    "- F1 muito próximo entre as três variantes (0,767–0,769), Precision na "
    "faixa 0,657–0,665, Recall na faixa 0,907–0,922 — o **melhor compromisso "
    "Precision/Recall observado no pool completo** entre as 13 abordagens."
)
md.append(
    "- McNemar (Rodada 2) entre as três variantes DeepSeek não encontrou "
    "evidência de diferença nas taxas de erro pareadas (p=1,000000 nas três "
    "comparações internas, `b` e `c` pequenos e quase idênticos)."
)
md.append(
    "- **Isso não deve ser interpretado como prova de equivalência** — apenas "
    "como ausência de evidência de diferença com os dados e o teste "
    "disponíveis (conforme cautela adotada na Rodada 3)."
)
md.append("")

md.append("### Gemini (3 variantes: Scholar, Google Geral, Ontologia)")
md.append("")
md.append(
    "- Recall muito alto e quase idêntico entre as três variantes (0,9845), "
    "o maior do pool entre as abordagens LLM/Embedding — mas Precision "
    "consideravelmente mais baixa (0,555–0,562) que DeepSeek."
)
md.append(
    "- Aceita a maioria das URLs como ACCEPT (307/408 nas três variantes), "
    "priorizando recall às custas de seletividade."
)
md.append("")

md.append("### Ollama / gemma2:2b (3 variantes: Scholar, Google Geral, Ontologia)")
md.append("")
md.append(
    "- F1 competitivo (0,688–0,727), próximo ao segundo melhor grupo do pool, "
    "com Precision (0,580–0,645) e Recall (0,829–0,845) intermediários entre "
    "DeepSeek e Gemini."
)
md.append(
    "- **Custo temporal muito superior** às demais abordagens (ver seção 5) — "
    "qualidade relativamente competitiva não compensa, por si só, esse custo "
    "sem uma análise de trade-off explícita, que não é o objetivo desta rodada."
)
md.append("")

md.append("### Embedding (3 variantes: Scholar, Google Geral, Ontologia)")
md.append("")
md.append(
    "- Recall elevado (0,922–0,977), Precision muito baixa (0,441–0,451) — "
    "aceita a grande maioria das URLs (362–380/408), com baixa seletividade."
)
md.append("")

md.append("### Ontologia (grafo)")
md.append("")
md.append(
    "- Recall muito alto (0,961) e a **menor Precision de todo o pool** "
    "(0,425) — aceita quase tudo (388/408), com seletividade muito baixa. "
    "Também a abordagem mais rápida (17,2 ms/URL em média)."
)
md.append("")

md.append("### Trade-off Precision × Recall (padrão geral)")
md.append("")
md.append(
    "As abordagens que mais aceitam URLs (Ontologia, Embedding, Gemini) "
    "maximizam Recall às custas de Precision; DeepSeek é a família que "
    "apresenta o equilíbrio mais favorável entre as duas dimensões, "
    "refletido no maior F1 do pool completo."
)
md.append("")

md.append("## 5. Comparações pareadas (Rodadas 2 e 3) — resumo consolidado")
md.append("")

md.append("### DeepSeek × Gemini (`deepseek_geral` × `gemini_ontologia`)")
md.append("")
mc = mcnemar_by_label["deepseek_geral_x_gemini_ontologia"]
bt = boot_by_label["deepseek_geral_x_gemini_ontologia"]["diffs_summary"]
md.append(
    f"- DeepSeek apresentou **maior Precision** ({f(by_aid['llm_deepseek_representativo_google_geral']['precision'])} "
    f"vs. {f(by_aid['llm_gemini_representativo_ontologia']['precision'])}) e **maior F1** "
    f"({f(by_aid['llm_deepseek_representativo_google_geral']['f1'])} vs. "
    f"{f(by_aid['llm_gemini_representativo_ontologia']['f1'])}); Gemini apresentou **maior Recall** "
    f"({f(by_aid['llm_gemini_representativo_ontologia']['recall'])} vs. "
    f"{f(by_aid['llm_deepseek_representativo_google_geral']['recall'])})."
)
md.append(
    f"- McNemar (Rodada 2): diferença pareada **estatisticamente sustentada** "
    f"(p exato bilateral = {mc['p_valor_exato_bilateral']:.6f}; b={mc['b_A_correto_B_incorreto']}, "
    f"c={mc['c_A_incorreto_B_correto']}; significativo também com correção de Holm)."
)
md.append(
    f"- Bootstrap pareado estratificado (Rodada 3): IC95% **sem cruzar zero** para "
    f"Precision ([{bt['precision']['ic95_lo']:+.4f}, {bt['precision']['ic95_hi']:+.4f}]), "
    f"Recall ([{bt['recall']['ic95_lo']:+.4f}, {bt['recall']['ic95_hi']:+.4f}]) e "
    f"F1 ([{bt['f1']['ic95_lo']:+.4f}, {bt['f1']['ic95_hi']:+.4f}])."
)
md.append(
    "- Decomposição das discordâncias por classe (Rodada 2): em **ACCEPT**, "
    "Gemini acerta onde DeepSeek erra 9 vezes contra 0 no sentido inverso; em "
    "**REJECT**, DeepSeek acerta onde Gemini erra 41 vezes contra 2 no sentido "
    "inverso — Gemini mais forte em recuperar ACCEPT relevantes, DeepSeek mais "
    "forte em rejeitar corretamente REJECT irrelevantes."
)
md.append("")

md.append("### DeepSeek × Ollama (`deepseek_geral` × `ollama_ontologia`)")
md.append("")
mc2 = mcnemar_by_label["deepseek_geral_x_ollama_ontologia"]
bt2 = boot_by_label["deepseek_geral_x_ollama_ontologia"]["diffs_summary"]
md.append(
    f"- A vantagem agregada de DeepSeek observada nas métricas pontuais "
    f"(F1 {f(by_aid['llm_deepseek_representativo_google_geral']['f1'])} vs. "
    f"{f(by_aid['llm_ollama_gemma2_representativo_ontologia']['f1'])}) **não foi sustentada** pelo "
    f"McNemar (p exato bilateral = {mc2['p_valor_exato_bilateral']:.6f}; b={mc2['b_A_correto_B_incorreto']}, "
    f"c={mc2['c_A_incorreto_B_correto']})."
)
md.append(
    f"- Bootstrap (Rodada 3): IC95% **incluindo zero** para Precision "
    f"([{bt2['precision']['ic95_lo']:+.4f}, {bt2['precision']['ic95_hi']:+.4f}]) e F1 "
    f"([{bt2['f1']['ic95_lo']:+.4f}, {bt2['f1']['ic95_hi']:+.4f}]). "
    f"**Recall** foi a dimensão com diferença mais consistente a favor de "
    f"DeepSeek, com IC95% não cruzando zero "
    f"([{bt2['recall']['ic95_lo']:+.4f}, {bt2['recall']['ic95_hi']:+.4f}])."
)
md.append(
    "- **Não se emprega linguagem de equivalência** — a ausência de diferença "
    "sustentada em Precision/F1 não implica que os classificadores sejam "
    "equivalentes; apenas que os dados atuais não sustentam distingui-los "
    "nessas duas métricas especificamente."
)
md.append("")

md.append("## 6. Eficiência temporal (ordens de grandeza, ms/URL, todas as tentativas incluídas)")
md.append("")
md.append("| Família | Tempo médio aproximado |")
md.append("|---|---|")
md.append("| Ontologia (grafo) | ~17 ms/URL — a mais rápida |")
md.append("| Embedding (3 variantes) | ~67-70 ms/URL — muito rápido |")
md.append("| Gemini (3 variantes) | ~620-635 ms/URL — centenas de ms |")
md.append("| DeepSeek (3 variantes) | ~1070-1140 ms/URL — ordem de 1 segundo |")
md.append("| Ollama/gemma2:2b (3 variantes) | ~25.000-30.500 ms/URL — dezenas de segundos |")
md.append("")
md.append(
    "Não foram calculados custo monetário nem tokens: a Rodada 0 confirmou "
    "que esses dados não foram persistidos nesta reexecução (infraestrutura "
    "de telemetria existe no código, mas não foi acionada/salva)."
)
md.append("")

md.append("## 7. Conclusão provisória da avaliação principal")
md.append("")
md.append(
    "Sobre o pool controlado de 408 URLs (309 com gold temático), a família "
    "**DeepSeek** apresentou o **melhor compromisso observado entre Precision "
    "e Recall**, refletido no maior F1 entre as 13 abordagens — sem que isso "
    "implique escolher definitivamente qual das três variantes DeepSeek "
    "(Scholar, Google Geral ou Ontologia) é superior às demais, já que o "
    "McNemar não sustentou diferença nas taxas de erro pareadas entre elas. "
    "**Gemini** priorizou Recall de forma consistente nas três variantes, "
    "aceitando mais URLs irrelevantes em troca de recuperar mais URLs "
    "relevantes — um trade-off estatisticamente sustentado (McNemar e "
    "bootstrap) quando comparado a DeepSeek. **Ollama/gemma2:2b** mostrou "
    "qualidade relativamente competitiva em algumas métricas pontuais, "
    "porém com custo temporal ordens de grandeza superior às demais "
    "abordagens, e sua vantagem/desvantagem agregada frente a DeepSeek não "
    "foi estatisticamente sustentada, exceto em Recall. **Ontologia e "
    "Embedding** alcançaram Recall elevado, mas com baixa seletividade "
    "(Precision baixa), aceitando a maioria das URLs do pool."
)
md.append("")
md.append(
    "**Esta conclusão é provisória.** A seleção final entre as abordagens "
    "— e, em particular, entre as três variantes DeepSeek — ainda depende da "
    "análise de robustez no subconjunto não visto, a ser conduzida em outra "
    "sessão. Nenhuma abordagem é aqui declarada vencedora definitiva."
)
md.append("")

md.append("## 8. Nível de avaliação — escopo explícito")
md.append("")
md.append(
    "Esta consolidação avalia **especificamente o classificador de URL "
    "(pré-download) sobre um pool fixo e anotado de 408 URLs**. Não constitui "
    "avaliação end-to-end do focused crawler. Harvest Rate, Irrelevance "
    "Ratio, trajetória de crawling, cobertura de coleta e métricas fim-a-fim "
    "pertencem a outro nível analítico, tratado separadamente, e **não devem "
    "ser inferidos a partir desta tabela**."
)
md.append("")

md.append("## 9. Artefatos das Rodadas 0-3 usados nesta consolidação")
md.append("")
md.append("- Rodada 0 (auditoria): sem artefatos numéricos persistidos além do relatório textual da sessão.")
md.append(f"- Rodada 1: `{R1.relative_to(ROOT)}` (+ `metrics_r1_full.csv`, `rankings_r1.json`, `confirmacao_n_tematico.txt`)")
md.append(f"- Rodada 2: `{R2.relative_to(ROOT)}` (+ `mcnemar_r2.csv`, discordâncias CSV)")
md.append(f"- Rodada 3: `{R3.relative_to(ROOT)}` (+ `bootstrap_r3.csv`)")
md.append("")

(OUT_DIR / "consolidacao_url_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
json_out = {
    "escopo": (
        "Avaliacao do classificador de URL (pre-download) sobre pool "
        "controlado de 408 URLs. NAO e avaliacao end-to-end do focused "
        "crawler. Harvest Rate/Irrelevance Ratio/trajetoria de "
        "crawling/cobertura pertencem a outro nivel analitico."
    ),
    "universo": {
        "pool_total": 408,
        "gold_ACCEPT": 129,
        "gold_REJECT": 180,
        "gold_PENDENTE": 99,
        "universo_tematico": 309,
        "todas_abordagens_avaliadas_sobre_mesmas_309": True,
        "predicao_pendente_dentro_do_tematico": 0,
    },
    "sintese_principal": [
        {
            "approach_id": aid,
            "label": LABELS[aid],
            "TP": by_aid[aid]["TP"], "FP": by_aid[aid]["FP"],
            "FN": by_aid[aid]["FN"], "TN": by_aid[aid]["TN"],
            "precision": by_aid[aid]["precision"],
            "recall": by_aid[aid]["recall"],
            "f1": by_aid[aid]["f1"],
            "tempo_medio_ms": by_aid[aid]["time_ms"]["mean_ms"],
            "diagnostico_complementar": {
                "accuracy": by_aid[aid]["accuracy"],
                "specificity": by_aid[aid]["specificity"],
                "balanced_accuracy": by_aid[aid]["balanced_accuracy"],
                "mcc": by_aid[aid]["mcc"],
            },
        }
        for aid in ORDER
    ],
    "comparacoes_pareadas": {
        "deepseek_geral_x_gemini_ontologia": {
            "mcnemar": mcnemar_by_label["deepseek_geral_x_gemini_ontologia"],
            "bootstrap_diffs_summary": boot_by_label["deepseek_geral_x_gemini_ontologia"]["diffs_summary"],
        },
        "deepseek_geral_x_ollama_ontologia": {
            "mcnemar": mcnemar_by_label["deepseek_geral_x_ollama_ontologia"],
            "bootstrap_diffs_summary": boot_by_label["deepseek_geral_x_ollama_ontologia"]["diffs_summary"],
        },
        "deepseek_internas": {
            k: mcnemar_by_label[k] for k in (
                "deepseek_geral_x_deepseek_scholar",
                "deepseek_geral_x_deepseek_ontologia",
                "deepseek_scholar_x_deepseek_ontologia",
            )
        },
    },
    "conclusao_provisoria": (
        "DeepSeek apresentou o melhor compromisso Precision/Recall observado "
        "(maior F1 do pool), sem eleger uma variante especifica como vencedora "
        "(McNemar nao sustentou diferenca entre as 3 variantes DeepSeek). "
        "Gemini priorizou Recall as custas de Precision (diferenca sustentada "
        "por McNemar e bootstrap frente a DeepSeek). Ollama teve qualidade "
        "competitiva em algumas metricas mas custo temporal muito superior; "
        "vantagem/desvantagem agregada frente a DeepSeek nao sustentada, "
        "exceto Recall. Ontologia e Embedding tiveram Recall alto e Precision "
        "baixa. Conclusao provisoria -- selecao final depende da analise de "
        "robustez no subconjunto nao visto (proxima sessao)."
    ),
    "artefatos_fonte": {
        "rodada_1": str(R1.relative_to(ROOT)).replace("\\", "/"),
        "rodada_1_csv": "out_eval/pool_url_metrics_r1/metrics_r1_full.csv",
        "rodada_1_rankings": "out_eval/pool_url_metrics_r1/rankings_r1.json",
        "rodada_1_confirmacao_n": "out_eval/pool_url_metrics_r1/confirmacao_n_tematico.txt",
        "rodada_2": str(R2.relative_to(ROOT)).replace("\\", "/"),
        "rodada_2_csv": "out_eval/pool_url_metrics_r2/mcnemar_r2.csv",
        "rodada_2_discordancias_gemini": "out_eval/pool_url_metrics_r2/discordancias_deepseek_geral_x_gemini_ontologia.csv",
        "rodada_2_discordancias_ollama": "out_eval/pool_url_metrics_r2/discordancias_deepseek_geral_x_ollama_ontologia.csv",
        "rodada_3": str(R3.relative_to(ROOT)).replace("\\", "/"),
        "rodada_3_csv": "out_eval/pool_url_metrics_r3/bootstrap_r3.csv",
    },
}
(OUT_DIR / "consolidacao_url_final.json").write_text(
    json.dumps(json_out, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("Gerado:")
print(" -", OUT_DIR / "consolidacao_url_final.md")
print(" -", OUT_DIR / "consolidacao_url_final.json")
