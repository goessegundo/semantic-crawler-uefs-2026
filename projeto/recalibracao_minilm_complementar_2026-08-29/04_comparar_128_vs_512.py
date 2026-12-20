"""
Compara max_seq_length=128 vs 512 dentro da MESMA recalibracao complementar
(mesmo conteudo buscado ao vivo em 2026-08-29, mesmas 166 URLs do piloto),
para as 3 variantes de texto representativo, nos dois estagios (URL e Pagina).

Cacheia o conteudo buscado em disco (nesta pasta nova) para permitir reuso
sem nova busca de rede. NAO altera nenhum artefato historico.
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, r"<PROJECT_ROOT>")
import requests

from focused_crawler.discovery import ProvenanceStore, LinkRecord, canonicalize
from focused_crawler.textproc import extract_clean_text, assess_content
from focused_crawler.scoring.embedding import EmbeddingScorer

BASE = Path(r"<PROJECT_ROOT>")
OUT = Path(r"<PROJECT_ROOT>\recalibracao_minilm_complementar_2026-08-29")
PILOT_DIR = BASE / "experimento_pilot" / "emb_representativo_google_scholar"
DISCOVERIES = PILOT_DIR / "discoveries_1783788383541.jsonl"
SEEDS = PILOT_DIR / "inputs" / "seeds.txt"
GOLD = BASE / "pilot_gold.csv"
DOMAIN = "Transtorno do Espectro Autista (TEA)"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PesquisaAcademicaUEFS/1.0)"}
CACHE_PATH = OUT / "cache_page_texts_2026-08-29.json"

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

# ---------------------------------------------------------------------
# 0. Cache de conteudo de pagina (reaproveita se ja existir; senao busca e salva)
# ---------------------------------------------------------------------
if CACHE_PATH.exists():
    page_texts = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    print(f"Cache reaproveitado: {len(page_texts)} paginas com texto valido")
else:
    page_texts = {}
    for i, url in enumerate(gold.keys(), 1):
        text = ""
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=True)
            if 200 <= resp.status_code < 400 and resp.text:
                clean = extract_clean_text(resp.text)
                processable, _ = assess_content(clean.text)
                if processable:
                    text = clean.text
        except Exception:
            pass
        if text:
            page_texts[url] = text
        if i % 20 == 0:
            print(f"  ... {i}/{len(gold)} ({len(page_texts)} validas)")
        time.sleep(0.2)
    CACHE_PATH.write_text(json.dumps(page_texts, ensure_ascii=False), encoding="utf-8")
    print(f"Cache salvo: {len(page_texts)} paginas com texto valido -> {CACHE_PATH.name}")

# ---------------------------------------------------------------------
# 1. Reconstrucao de proveniencia para o estagio URL (igual ao script 01)
# ---------------------------------------------------------------------
prov = ProvenanceStore()
seed_urls = [canonicalize(u.strip()) for u in SEEDS.read_text(encoding="utf-8").splitlines() if u.strip()]
for su in seed_urls:
    prov.add_seed(su)
with DISCOVERIES.open(encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        lr = LinkRecord(
            target_url=canonicalize(d["target_url"]), source_url=d.get("source_url", ""),
            source_title=d.get("source_title", ""), source_depth=d.get("source_depth", 0),
            target_depth=d.get("target_depth", 0), anchor_text=d.get("anchor_text", ""),
            link_title=d.get("link_title", ""), surrounding_text=d.get("surrounding_text", ""),
        )
        prov.add_link(lr, seed_origins=d.get("seed_origins", []))

# ---------------------------------------------------------------------
# 2. Funcoes de metricas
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

def best_threshold_row(rows):
    return max((metrics_at(rows, t/1000) + (t/1000,) for t in range(0, 1001, 2)), key=lambda x: x[2])

# ---------------------------------------------------------------------
# 3. Rodar as duas condicoes (128 e 512) para URL e Pagina, nas 3 variantes
# ---------------------------------------------------------------------
all_results = {}  # (stage, seq_len, variant) -> rows

for seq_len in (128, 512):
    for variant, rep_path in REP_TEXTS.items():
        rep_text = rep_path.read_text(encoding="utf-8").strip()
        scorer = EmbeddingScorer(domain=DOMAIN, representative_text=rep_text, threshold=0.5)
        scorer._model.max_seq_length = seq_len

        # URL
        url_rows = []
        for url, label in gold.items():
            ctx = prov.context_for(url, depth=0)
            _dec, det = scorer.score(url, anchor_text=ctx.anchor_text(), context_text=ctx.embedding_context())
            url_rows.append((url, det["score_embedding"], label == "ACCEPT"))
        all_results[("url", seq_len, variant)] = url_rows

        # Pagina
        page_rows = []
        for url, text in page_texts.items():
            _dec, det = scorer.score_page(text)
            page_rows.append((url, det["score_embedding"], gold[url] == "ACCEPT"))
        all_results[("pagina", seq_len, variant)] = page_rows

        print(f"[seq_len={seq_len}] {variant}: URL n={len(url_rows)}, Pagina n={len(page_rows)} -- OK")

# ---------------------------------------------------------------------
# 4. Relatorio comparativo
# ---------------------------------------------------------------------
out_path = OUT / "comparacao_128_vs_512.md"
with out_path.open("w", encoding="utf-8") as out:
    out.write("# Comparacao max_seq_length=128 vs 512 -- recalibracao complementar MiniLM (2026-08-29)\n\n")
    out.write(f"Mesmo conteudo buscado ao vivo em 2026-08-29 (cache: `{CACHE_PATH.name}`), "
              f"mesmas 166 URLs do piloto, mesma reconstrucao de proveniencia. "
              f"Universo Pagina: {len(page_texts)}/166 URLs com conteudo valido.\n\n")

    for stage in ("url", "pagina"):
        out.write(f"## Estagio {stage.upper()}\n\n")
        out.write("| Variante | seq_len | Limiar F1-otimo | Precision | Recall | F1 |\n")
        out.write("|---|---|---|---|---|---|\n")
        for variant in REP_TEXTS:
            for seq_len in (128, 512):
                rows = all_results[(stage, seq_len, variant)]
                p, r_, f1, tp, fp, fn, tn, thr = best_threshold_row(rows)
                out.write(f"| {variant} | {seq_len} | {thr:.3f} | {p:.4f} | {r_:.4f} | {f1:.4f} |\n")
        out.write("\n")

    out.write("## Resumo do efeito isolado de 512 tokens (F1 no limiar proprio de cada condicao)\n\n")
    out.write("| Estagio | Variante | F1 (128, limiar proprio) | F1 (512, limiar proprio) | Delta F1 |\n")
    out.write("|---|---|---|---|---|\n")
    for stage in ("url", "pagina"):
        for variant in REP_TEXTS:
            f1_128 = best_threshold_row(all_results[(stage, 128, variant)])[2]
            f1_512 = best_threshold_row(all_results[(stage, 512, variant)])[2]
            out.write(f"| {stage} | {variant} | {f1_128:.4f} | {f1_512:.4f} | {f1_512-f1_128:+.4f} |\n")

print(f"\nRelatorio salvo em: {out_path}")
