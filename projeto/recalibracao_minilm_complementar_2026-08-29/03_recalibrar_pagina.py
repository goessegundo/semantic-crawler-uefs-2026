"""
Recalibracao complementar do MiniLM (estagio Pagina / pos-download), 2026-08-29.

Busca ao vivo o HTML das URLs do piloto que ainda respondem (o conteudo
original de 2026-07 nunca foi salvo em disco -- limitacao ja documentada),
extrai o texto com focused_crawler.textproc.extract_clean_text (MESMA funcao
do pipeline, sem alteracao), calcula o score do MiniLM para as 3 variantes de
texto representativo, e varre o limiar F1-otimo contra pilot_gold.csv.

NAO altera nenhum artefato historico. Toda saida fica nesta pasta nova.
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, r"<PROJECT_ROOT>")
import requests

from focused_crawler.textproc import extract_clean_text, assess_content
from focused_crawler.scoring.embedding import EmbeddingScorer

BASE = Path(r"<PROJECT_ROOT>")
OUT = Path(r"<PROJECT_ROOT>\recalibracao_minilm_complementar_2026-08-29")
GOLD = BASE / "pilot_gold.csv"
DOMAIN = "Transtorno do Espectro Autista (TEA)"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PesquisaAcademicaUEFS/1.0)"}

REP_TEXTS = {
    "google_scholar": BASE / "representativo_google_scholar.txt",
    "google_geral": BASE / "representativo_google_geral.txt",
    "ontologia": BASE / "representativo_ontologia.txt",
}

gold = {}
with GOLD.open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        lbl = r["final_label"].strip().upper()
        if lbl in ("ACCEPT", "REJECT"):
            gold[r["url"]] = lbl

print(f"Gold piloto (ACCEPT/REJECT): {len(gold)} URLs")

# ---------------------------------------------------------------------
# 1. Buscar HTML ao vivo e extrair texto limpo (uma vez, reaproveitado nas 3 variantes)
# ---------------------------------------------------------------------
page_texts = {}   # url -> texto limpo
fetch_log = []
for i, url in enumerate(gold.keys(), 1):
    status = "ok"
    text = ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=True)
        if 200 <= resp.status_code < 400 and resp.text:
            clean = extract_clean_text(resp.text)
            processable, reason = assess_content(clean.text)
            if processable:
                text = clean.text
                page_texts[url] = text
            else:
                status = f"insuficiente:{reason}"
        else:
            status = f"http_{resp.status_code}"
    except Exception as e:
        status = f"erro:{type(e).__name__}"
    fetch_log.append((url, status, len(text)))
    if i % 20 == 0:
        print(f"  ... {i}/{len(gold)} processadas ({len(page_texts)} com texto valido)")
    time.sleep(0.2)  # cortesia minima entre requisicoes

print(f"\nTotal com texto extraido e valido para classificacao: {len(page_texts)}/{len(gold)}")

with (OUT / "fetch_log_pagina_2026-08-29.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["url", "status", "clean_text_chars"])
    w.writerows(fetch_log)

# ---------------------------------------------------------------------
# 2. Calcular score de pagina para as 3 variantes (max_seq_length=128, fiel ao historico)
# ---------------------------------------------------------------------
results = {}
for variant, rep_path in REP_TEXTS.items():
    rep_text = rep_path.read_text(encoding="utf-8").strip()
    scorer = EmbeddingScorer(domain=DOMAIN, representative_text=rep_text, threshold=0.54)
    scorer._model.max_seq_length = 128

    rows = []
    for url, text in page_texts.items():
        _dec, det = scorer.score_page(text)
        score = det["score_embedding"]
        rows.append((url, score, gold[url] == "ACCEPT"))

    results[variant] = rows
    out_csv = OUT / f"scores_pagina_piloto_{variant}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "score_embedding_pagina", "gold_accept"])
        for url, score, is_accept in rows:
            w.writerow([url, f"{score:.6f}", int(is_accept)])
    print(f"[{variant}] {len(rows)} paginas pontuadas -> {out_csv.name}")

# ---------------------------------------------------------------------
# 3. Varredura F1-otima por variante
# ---------------------------------------------------------------------
def metrics_at(rows, thr):
    tp=fp=fn=tn=0
    for _, score, is_accept in rows:
        pred = score >= thr
        if pred and is_accept: tp+=1
        elif pred and not is_accept: fp+=1
        elif not pred and is_accept: fn+=1
        else: tn+=1
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec  = tp/(tp+fn) if (tp+fn) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1, tp, fp, fn, tn

summary_path = OUT / "resumo_recalibracao_pagina.md"
with summary_path.open("w", encoding="utf-8") as out:
    out.write("# Recalibracao complementar MiniLM -- estagio Pagina (2026-08-29)\n\n")
    out.write(f"Metodo: busca ao vivo do HTML das URLs do piloto (o conteudo original de 2026-07 "
              f"nao foi preservado), extracao com `textproc.extract_clean_text` (funcao inalterada "
              f"desde antes do piloto), varredura de limiar (passo 0.002) sobre `pilot_gold.csv`. "
              f"max_seq_length=128 (fiel ao valor historico). Universo: {len(page_texts)}/{len(gold)} "
              f"URLs do piloto ainda disponiveis e com conteudo suficiente hoje (2026-08-29).\n\n")
    out.write("| Variante | Limiar F1-otimo | Precision | Recall | F1 | tp | fp | fn | tn | n |\n")
    out.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for variant, rows in results.items():
        best = max((metrics_at(rows, t/1000) + (t/1000,) for t in range(0, 1001, 2)), key=lambda x: x[2])
        p, r_, f1, tp, fp, fn, tn, thr = best
        out.write(f"| {variant} | {thr:.3f} | {p:.4f} | {r_:.4f} | {f1:.4f} | {tp} | {fp} | {fn} | {tn} | {len(rows)} |\n")
        print(f"[{variant}] limiar F1-otimo={thr:.3f}  P={p:.4f} R={r_:.4f} F1={f1:.4f}  (n={len(rows)})")

    out.write("\n## Comparacao com o limiar historico congelado (0.54), aplicado as 3 variantes\n\n")
    out.write("| Variante | Precision@0.54 | Recall@0.54 | F1@0.54 |\n|---|---|---|---|\n")
    for variant, rows in results.items():
        p, r_, f1, *_ = metrics_at(rows, 0.54)
        out.write(f"| {variant} | {p:.4f} | {r_:.4f} | {f1:.4f} |\n")

print(f"\nResumo salvo em: {summary_path}")
