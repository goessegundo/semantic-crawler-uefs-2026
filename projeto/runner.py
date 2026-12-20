from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

# Garante saída UTF-8 mesmo em terminais Windows com codepage cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler import downloader
from focused_crawler import checkpoint as _ckpt
from focused_crawler.telemetry import TelemetryCollector
from focused_crawler.discovery import (
    canonicalize,
    extract_link_records,
    ProvenanceStore,
    LinkContext,
)
from focused_crawler.scoring import (
    GraphOntologyScorer,
    LLMScorer,
    EmbeddingScorer,
    PageClassifier,
    SemanticProfileGenerator,
)
from focused_crawler.extraction import (
    StructuredExtractor,
    LLMStructuredExtractor,
    StructuredRecord,
)


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def now_ms() -> int:
    return int(time.time() * 1000)


def read_seeds(path: Path) -> List[Tuple[str, Optional[str]]]:
    seeds: List[Tuple[str, Optional[str]]] = []
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "," in s:
                url, anchor = s.split(",", 1)
                seeds.append((url.strip(), anchor.strip() or None))
            else:
                seeds.append((s, None))
    return seeds


def fetch_page(url: str, timeout_s: float = 10.0) -> str:
    """
    Compatibilidade: retorna apenas o texto da página.
    Para telemetria completa de download, use focused_crawler.downloader.download.
    """
    return downloader.download(url, timeout_s).html


# ---------------------------------------------------------------------------
# Reconstrução determinística de estado no resume (E2E-1B, item 1 e item 2)
# ---------------------------------------------------------------------------

def _read_completed_urls(jsonl_path: Path) -> set:
    """
    Lê decisions_<rid>.jsonl já persistido (se existir) e retorna o conjunto
    de URLs com linha de decisão COMPLETA (JSON válido nessa linha).

    Uma linha truncada por uma interrupção a meio da escrita (JSON inválido)
    é ignorada propositalmente: nesse caso a URL correspondente NÃO entra no
    conjunto retornado e será reprocessada no resume — mais seguro do que
    arriscar excluir da fila uma URL cuja persistência não se confirma.
    """
    done: set = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            u = row.get("url")
            if u:
                done.add(u)
    return done


def _read_cost_reconciliation(ledger_path: Path) -> Dict[str, float]:
    """
    Reconstrói os acumuladores financeiros e contagens de chamada a partir
    do LEDGER append-only de chamadas LLM (llm_ledger_<rid>.jsonl) — fonte
    de verdade financeira (E2E-6-hardening). Cada linha é escrita e
    fsync'ada por TelemetryCollector.record() imediatamente após o retorno
    de UMA chamada LLM real, ANTES de qualquer processamento posterior da
    visita (download, extração, expansão, gravação em decisions.jsonl) —
    portanto captura também o custo de chamadas cuja visita nunca chegou a
    ser concluída/persistida (crash entre a chamada e o fim da visita):
    dinheiro genuinamente gasto na DeepSeek, que decisions_<rid>.jsonl
    (baseado em VISITAS concluídas, não em CHAMADAS) jamais registraria.

    Soma TODAS as linhas válidas, sem nenhuma filtragem/deduplicação por
    URL: cada linha tem um call_id gerado uma única vez, no momento em que
    aquela chamada específica retornou — nunca há reemissão do mesmo
    call_id. Se uma URL é reprocessada após crash (a visita anterior nunca
    completou), a nova tentativa gera uma chamada NOVA com um call_id NOVO;
    o custo da chamada abandonada pré-crash e o da nova chamada pós-resume
    são dois eventos de cobrança REAIS e DISTINTOS — somar ambos não é
    dupla contagem do mesmo evento, é contagem correta de dois gastos que
    de fato ocorreram.

    Linhas truncadas (JSON inválido — processo morto a meio da escrita) são
    ignoradas: mais seguro subestimar por uma fração de centavo do que
    falhar a reconciliação inteira.
    """
    budget_usd = 0.0
    actual_usd = 0.0
    n_calls_url = 0
    n_calls_page = 0
    if not ledger_path.exists():
        return {"budget_usd": budget_usd, "actual_usd": actual_usd,
                "n_calls_url": n_calls_url, "n_calls_page": n_calls_page}
    with ledger_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            budget_usd += float(rec.get("estimated_cost_budget") or 0.0)
            actual_usd += float(rec.get("estimated_cost_actual") or 0.0)
            if rec.get("stage") == "pre":
                n_calls_url += 1
            elif rec.get("stage") == "post":
                n_calls_page += 1
    return {"budget_usd": budget_usd, "actual_usd": actual_usd,
            "n_calls_url": n_calls_url, "n_calls_page": n_calls_page}


def _read_saved_idx(pages_dir: Optional[Path]) -> int:
    """
    Reconstrói o próximo índice seguro de `page_<idx>.html` a partir dos
    arquivos REALMENTE presentes em pages_dir, em vez de confiar cegamente
    em `saved_idx` do checkpoint (que pode estar defasado, exatamente como
    `processed`/orçamento — E2E-6-hardening, item 7). Sem isto, um resume
    após crash entre checkpoints poderia reiniciar `saved_idx` num valor
    menor que o real e SOBRESCREVER snapshots já salvos com conteúdo de
    outra URL.
    """
    if pages_dir is None or not pages_dir.exists():
        return 0
    max_idx = 0
    for f in pages_dir.glob("page_*.html"):
        try:
            idx = int(f.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        max_idx = max(max_idx, idx)
    return max_idx


def _read_seen_final_urls(downloads_path: Path) -> set:
    """
    Lê downloads_<rid>.jsonl já persistido (se existir) e retorna o conjunto
    de canonical_final_url já observados — usado para reconstruir
    seen_final_urls no resume (E2E-1B, item 2), já que esse índice só existe
    em memória durante a execução e não é (nem precisa ser) persistido no
    checkpoint.
    """
    seen: set = set()
    if not downloads_path.exists():
        return seen
    with downloads_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fu = rec.get("final_url")
            if fu:
                seen.add(canonicalize(fu))
    return seen


def _reconcile_resume_frontier(
    queue: Deque[Tuple[str, int, int]],
    visited: set,
    disco_meta: dict,
    already_done: set,
    discoveries_path: Path,
) -> None:
    """
    Reconstrói, de forma determinística e in-place, links descobertos
    (discoveries_<rid>.jsonl, is_new=True) DEPOIS do último checkpoint salvo
    mas ANTES da interrupção (E2E-1B, item 1).

    O checkpoint só é atualizado a cada checkpoint_every URLs, enquanto
    discoveries_<rid>.jsonl é gravado (e, desde a E2E-1B, flushed) a cada
    link extraído. Sem esta reconciliação, uma URL descoberta nesse
    intervalo seria permanentemente perdida da fronteira após o resume: o
    checkpoint não a conhece (foi descoberta depois dele) e ela não tem
    linha de decisão (nunca chegou a ser processada).

    Idempotente e não-destrutivo: URLs já presentes na fila restaurada
    (corretamente capturadas pelo checkpoint) ou já concluídas (already_done)
    são ignoradas. Apenas ACRESCENTA ao final da fila, na ordem de descoberta
    persistida — não reordena nem remove nada da fila existente.
    """
    if not discoveries_path.exists():
        return
    queue_urls = {item[0] for item in queue}
    with discoveries_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec.get("is_new"):
                continue
            target = rec.get("target_url")
            if not target or target in already_done or target in queue_urls:
                continue
            depth = int(rec.get("target_depth", 0))
            via_tunnel = bool(rec.get("discovered_via_tunnel"))
            tunnel_level = int(rec.get("tunnel_level", 0)) if via_tunnel else 0
            queue.append((target, depth, tunnel_level))
            queue_urls.add(target)
            visited.add(target)
            disco_meta.setdefault(target, {
                "via_tunnel": via_tunnel,
                "parent_post": rec.get("parent_post_decision", ""),
            })


# ---------------------------------------------------------------------------
# Pipeline de crawl — uma abordagem por instância
# ---------------------------------------------------------------------------

class CrawlerPipeline:
    """
    Pipeline completo e autossuficiente para uma única abordagem.

    Cada instância encapsula:
      - Scorer de URL   (GraphOntologyScorer | LLMScorer | EmbeddingScorer)
      - PageClassifier  (usa o mesmo scorer do nível de URL)
      - Extrator        (heurístico para onto/emb; LLM para llm quando --extract-llm)
      - Fila e fronteira próprias (nenhum estado compartilhado entre abordagens)

    Saídas por execução:
      decisions_<RID>.csv      — url, depth, mode, score, decision, t_ms,
                                  decision_page, score_page, t_ms_page,
                                  anchor_text, html_path
      decisions_<RID>.jsonl    — idem em JSONL
      structured_<RID>.jsonl   — StructuredRecords (se --extract ou --extract-llm)
      pages_<RID>/             — HTMLs (se --save-pages)
    """

    # Colunas do CSV — iguais para os três modos (comparação simétrica).
    # Estado técnico (status) é registrado separadamente da decisão temática
    # (decision). Falha técnica nunca vira REJECT: fica como status=FAILED com
    # decision vazio (null). Colunas *_compat preservam os scripts atuais.
    CSV_FIELDS = [
        "visit_id", "url", "canonical_url", "depth", "mode", "timestamp_iso",
        # Nível 1 — pré-download (avalia a URL candidata ORIGINAL)
        "pre_status", "pre_decision", "pre_score", "pre_reason", "t_ms", "pre_cost",
        "pre_cost_budget", "pre_cost_actual",
        # Download — final_url/redirected documentam redirecionamento;
        # original_url é alias explícito de "url" para proveniência auditável.
        # canonical_final_url/final_url_duplicate são instrumentação pura
        # (E2E-1, item 6): permitem IDENTIFICAR destinos finais repetidos
        # alcançados por URLs originais distintas, SEM alterar deduplicação,
        # contagem de max_urls ou política de expansão — nenhuma decisão do
        # pipeline usa estes campos. A decisão metodológica sobre qual unidade
        # deve contar no orçamento/métricas fica PENDENTE para E2E-2.
        "download_status", "download_reason", "download_ms",
        "content_type", "is_pdf", "original_url", "final_url", "redirected",
        "canonical_final_url", "final_url_duplicate",
        # Nível 2 — pós-download (representação única da página, sem blocos)
        "post_status", "post_decision", "post_score", "post_reason", "t_ms_page", "post_cost",
        "post_cost_budget", "post_cost_actual",
        "total_url_ms",
        "clean_text_chars", "sent_text_chars", "language", "in_scope",
        # Política de expansão / retenção
        "stored", "expanded", "discovered_via_tunnel", "tunnel_level", "parent_post_decision",
        # Proveniência / conteúdo — parent_url é a 1ª origem conhecida (via
        # ProvenanceStore); vazio para seeds (sem página de origem).
        "anchor_text", "parent_url", "html_path",
        # Compatibilidade: decision=pre_decision, score=pre_score, decision_page=post_decision
        "decision", "score", "decision_page",
    ]

    def __init__(
        self,
        mode: str,
        output_dir: Path,
        # Scorers
        scorer,
        page_classifier: Optional[PageClassifier],
        # Extratores
        extractor: Optional[StructuredExtractor],
        llm_extractor: Optional[LLMStructuredExtractor],
        # Parâmetros de crawl
        threshold: float,
        max_urls: int,
        expand_depth: int,
        save_pages: bool,
        dry_run: bool,
        rep_stem: str = "",
        expansion_policy: str = "observe_only",
        max_links_per_page: int = 0,
        target_language=None,
        telemetry=None,
        # Coleta prolongada (opt-in; default off → experimento controlado inalterado)
        rate_limiter=None,
        robots=None,
        checkpoint_path=None,
        checkpoint_every: int = 0,
        max_runtime_s: float = 0.0,
        resume: bool = False,
        shutdown_check=None,
        max_api_cost_usd: Optional[float] = None,
    ) -> None:
        self.mode = mode
        self.rep_stem = rep_stem
        self.output_dir = output_dir
        self.scorer = scorer
        self.page_classifier = page_classifier
        self.extractor = extractor
        self.llm_extractor = llm_extractor
        self.threshold = threshold
        self.max_urls = max_urls
        self.max_api_cost_usd = max_api_cost_usd
        self.expand_depth = expand_depth
        self.save_pages = save_pages
        self.dry_run = dry_run
        self.expansion_policy = expansion_policy  # hard | observe_only | tunnel
        self.max_tunnel_links = 10
        # Limite de links enfileirados por página (0 = sem limite). Evita que um
        # hub (ex.: portal gov.br) domine a fronteira e traz diversidade de domínios.
        self.max_links_per_page = max_links_per_page
        # Filtro de escopo por idioma (opt-in; None = sem filtro). Página cujo
        # conteúdo é CONFIDENTEMENTE de outro idioma fica fora do escopo: não
        # retida e não expandida. Idêntico para todas as abordagens.
        self.target_language = target_language
        self.telemetry = telemetry
        self.rate_limiter = rate_limiter
        self.robots = robots
        self.checkpoint_path = checkpoint_path
        self.checkpoint_every = checkpoint_every
        self.max_runtime_s = max_runtime_s
        self.resume = resume
        self.shutdown_check = shutdown_check

    def _resolve_resume_and_rid(self) -> Tuple[bool, dict, int]:
        """
        Decide se esta chamada retoma um checkpoint existente e resolve o
        run_id (rid). Extraído de run() (E2E-1B, item 3) para que o chamador
        (ex.: crawl_massive.py) conheça o rid ANTES de iniciar a execução —
        necessário para nomear/criar o manifest de proveniência desde o
        início, e não apenas ao final. Chamar isto e depois passar o
        resultado para run(seeds, _resolved=...) garante que o MESMO rid é
        usado em ambos (rid não pode ser recalculado, pois now_ms() não é
        determinístico entre duas chamadas).
        """
        resuming = bool(self.resume and self.checkpoint_path
                        and _ckpt.checkpoint_exists(self.checkpoint_path))
        snap = _ckpt.load_checkpoint(self.checkpoint_path) if resuming else {}
        rid = snap["rid"] if resuming else now_ms()
        return resuming, snap, rid

    def run(
        self,
        seeds: List[Tuple[str, Optional[str]]],
        _resolved: Optional[Tuple[bool, dict, int]] = None,
    ) -> dict:
        """
        Executa o crawl completo.
        Retorna metadados da execução (caminhos, contagens).

        _resolved: opcional, (resuming, snap, rid) já calculado via
        _resolve_resume_and_rid() pelo chamador (ver docstring do método).
        Quando omitido (uso padrão, todo o código pré-E2E-1B), o cálculo é
        feito aqui mesmo — comportamento idêntico ao anterior.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        resuming, snap, rid = (
            _resolved if _resolved is not None else self._resolve_resume_and_rid()
        )
        fmode = "a" if resuming else "w"

        csv_path      = self.output_dir / f"decisions_{rid}.csv"
        jsonl_path    = self.output_dir / f"decisions_{rid}.jsonl"
        struct_path   = self.output_dir / f"structured_{rid}.jsonl"
        downloads_path = self.output_dir / f"downloads_{rid}.jsonl"
        pages_dir     = self.output_dir / f"pages_{rid}" if self.save_pages else None

        # ── Ledger financeiro append-only (E2E-6-hardening) ─────────────────
        # Fonte de verdade financeira: uma linha por chamada LLM REALMENTE
        # efetuada, escrita e fsync'ada por TelemetryCollector.record() logo
        # após o retorno da API (dentro de LLMScorer._record_call, mesmo
        # stack synchronous — sem gap de processamento entre "custo
        # conhecido" e "custo persistido"). Sempre em modo append (mesmo em
        # execução nova, onde não há arquivo prévio): nunca deve truncar
        # registro financeiro. Ver _read_cost_reconciliation().
        llm_ledger_path = self.output_dir / f"llm_ledger_{rid}.jsonl"
        if self.telemetry is not None:
            self.telemetry.open_ledger(llm_ledger_path)

        if pages_dir:
            pages_dir.mkdir(exist_ok=True)

        has_extractor = self.extractor or self.llm_extractor
        struct_f = struct_path.open(fmode, encoding="utf-8") if has_extractor else None
        downloads_f = downloads_path.open(fmode, encoding="utf-8")
        discoveries_path = self.output_dir / f"discoveries_{rid}.jsonl"
        discoveries_f = discoveries_path.open(fmode, encoding="utf-8")

        csv_f  = csv_path.open(fmode, newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=self.CSV_FIELDS)
        if not resuming:
            writer.writeheader()
        jsonl_f = jsonl_path.open(fmode, encoding="utf-8")

        def save_row(row: dict) -> None:
            writer.writerow(row)
            jsonl_f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Fila FIFO e proveniência. Item da fila: (url, depth, tunnel_level).
        if resuming:
            prov = ProvenanceStore.from_dict(snap.get("provenance", {}))
            queue = deque(tuple(x) for x in snap.get("queue", []))
            visited = set(snap.get("visited", []))
            disco_meta = snap.get("disco_meta", {})
            depth_counts = {int(k): v for k, v in snap.get("depth_counts", {}).items()}
            processed = snap.get("processed", 0)
            saved_idx = max(snap.get("saved_idx", 0), _read_saved_idx(pages_dir))
            counters = snap.get("counters", {})
            pre_total_ms = snap.get("pre_total_ms", 0)
            download_total_ms = snap.get("download_total_ms", 0)
            post_total_ms = snap.get("post_total_ms", 0)
            started_at = snap.get("started_at", time.strftime("%Y-%m-%dT%H:%M:%S"))

            # ── Idempotência de resume (E2E-1B, item 1) ─────────────────────
            # O checkpoint só é salvo a cada checkpoint_every URLs (e ao
            # encerrar normalmente) — mas decisions_<rid>.jsonl e
            # downloads_<rid>.jsonl são gravados incrementalmente, a CADA
            # URL, com flush() imediato (ver abaixo). Se o processo cair
            # ENTRE dois checkpoints, o checkpoint salvo ainda lista, na sua
            # fila, URLs que já foram processadas e persistidas depois dele —
            # essa é a janela de inconsistência. Corrigimos reconstruindo o
            # estado por-URL a partir dos ARTEFATOS JÁ PERSISTIDOS (fonte de
            # verdade mais confiável que o checkpoint para granularidade por
            # URL), não do checkpoint em si:
            #   1) already_done  = URLs com linha de decisão já gravada
            #      (decisions_<rid>.jsonl) -> removidas da fila retomada,
            #      nunca reprocessadas/reclassificadas.
            #   2) reconciliação de descobertas: links descobertos
            #      (discoveries_<rid>.jsonl, is_new=True) DEPOIS do último
            #      checkpoint mas ANTES da queda não estão na fila salva
            #      (stale) — sem isto, seriam perdidos permanentemente da
            #      fronteira. Reconstruídos aqui.
            #   3) seen_final_urls (E2E-1B, item 2) — não persistido no
            #      checkpoint; reconstruído a partir de downloads_<rid>.jsonl.
            # Uma linha truncada por uma interrupção A MEIO da escrita é
            # ignorada (JSON inválido) — nesse caso a URL correspondente NÃO
            # entra em already_done e É reprocessada: mais seguro arriscar
            # uma observação repetida do que perder silenciosamente uma URL
            # cuja gravação ficou incompleta.
            already_done = _read_completed_urls(jsonl_path)
            seen_final_urls = _read_seen_final_urls(downloads_path)
            if already_done:
                before = len(queue)
                queue = deque((u, d, t) for (u, d, t) in queue if u not in already_done)
                skipped = before - len(queue)
                if skipped:
                    print(f"[RESUME] {skipped} URL(s) já concluída(s) e persistida(s) "
                          f"removida(s) da fila retomada (idempotência).")
            _reconcile_resume_frontier(queue, visited, disco_meta, already_done, discoveries_path)
            processed = max(processed, len(already_done))
            # ── Reconciliação do orçamento financeiro (E2E-6-hardening) ─────
            # Fonte de verdade: llm_ledger_<rid>.jsonl (não decisions.jsonl
            # nem o checkpoint). O ledger captura TODA chamada LLM realmente
            # efetuada — inclusive a de uma visita que crashou ANTES de
            # produzir uma linha em decisions.jsonl (dinheiro já gasto na
            # DeepSeek, que decisions.jsonl jamais veria). Soma sem
            # deduplicação: cada linha tem um call_id próprio, gerado uma
            # única vez por chamada real — uma URL reprocessada após crash
            # gera uma chamada NOVA (novo call_id), cujo custo é uma cobrança
            # real distinta, corretamente somada à da chamada abandonada
            # pré-crash. O max() com o valor do checkpoint é apenas defesa em
            # profundidade/otimização (o checkpoint nunca deveria estar à
            # frente do ledger).
            cost_recon = _read_cost_reconciliation(llm_ledger_path)
            budget_base = max(cost_recon["budget_usd"], snap.get("api_cost_budget_usd", 0.0))
            actual_base = max(cost_recon["actual_usd"], snap.get("api_cost_actual_usd", 0.0))
            n_calls_url_base = max(cost_recon["n_calls_url"], snap.get("n_calls_url", 0))
            n_calls_page_base = max(cost_recon["n_calls_page"], snap.get("n_calls_page", 0))
            print(f"[RESUME] Orçamento retomado: budget=US${budget_base:.6f} "
                  f"actual=US${actual_base:.6f} calls_url={n_calls_url_base} "
                  f"calls_page={n_calls_page_base}")
        else:
            prov = ProvenanceStore()
            queue = deque()
            visited = set()
            disco_meta = {}
            for raw_url, anchor in seeds:
                curl = canonicalize(raw_url)
                if curl in visited:
                    continue
                prov.add_seed(curl, anchor)
                visited.add(curl)
                disco_meta[curl] = {"via_tunnel": False, "parent_post": ""}
                queue.append((curl, 0, 0))
            depth_counts = {}
            processed = 0
            saved_idx = 0
            counters = {
                "downloads_attempted": 0, "downloads_succeeded": 0,
                "pages_post_classified": 0, "pages_post_accepted": 0,
                "pages_stored": 0, "pages_expanded": 0, "technical_failures": 0,
                "technical_failures_by_reason": {},
            }
            pre_total_ms = download_total_ms = post_total_ms = 0
            started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            # Instrumentação pura (E2E-1, item 6): índice de destinos finais
            # já observados NESTE run_id, para sinalizar final_url_duplicate.
            # Execução nova (não-resume): não há histórico anterior.
            seen_final_urls: set = set()
            # Orçamento financeiro (E2E-6): execução nova, sem histórico prévio.
            budget_base = actual_base = 0.0
            n_calls_url_base = n_calls_page_base = 0

        n_calls_page = n_calls_page_base  # incrementado por visita, abaixo

        def _cost_now() -> float:
            return self.telemetry.snapshot()["cost"] if self.telemetry else 0.0

        def _cost_snapshot() -> Dict[str, float]:
            return (self.telemetry.snapshot() if self.telemetry
                    else {"cost": 0.0, "cost_actual": 0.0, "cost_budget": 0.0})

        def _budget_used_now() -> float:
            return budget_base + _cost_snapshot()["cost_budget"]

        def _make_state() -> dict:
            return {
                "rid": rid, "started_at": started_at, "processed": processed,
                "saved_idx": saved_idx,
                "queue": [list(x) for x in queue],
                "visited": sorted(visited),
                "provenance": prov.to_dict(),
                "disco_meta": disco_meta,
                "depth_counts": {str(k): v for k, v in depth_counts.items()},
                "counters": counters,
                "pre_total_ms": pre_total_ms,
                "download_total_ms": download_total_ms,
                "post_total_ms": post_total_ms,
                # E2E-6 — orçamento financeiro: persistido por conveniência/
                # inspeção; o resume NÃO depende deste valor sozinho (usa
                # max() com a reconciliação a partir de decisions.jsonl, ver
                # _read_cost_reconciliation) — checkpoint antigo sem estes
                # campos continua legível (snap.get(..., default) no resume).
                "api_cost_budget_usd": _budget_used_now(),
                "api_cost_actual_usd": actual_base + _cost_snapshot()["cost_actual"],
                "n_calls_url": processed,
                "n_calls_page": n_calls_page,
            }

        def _checkpoint() -> None:
            if self.checkpoint_path:
                _ckpt.save_checkpoint(self.checkpoint_path, _make_state())

        run_start = time.time()

        stop_reason = "queue_empty"
        while queue and self._urls_allowed(processed):
            # Parada graciosa da coleta prolongada (opt-in).
            if self.shutdown_check is not None and self.shutdown_check():
                stop_reason = "shutdown"; break
            if self.max_runtime_s and (time.time() - run_start) > self.max_runtime_s:
                stop_reason = "max_runtime"; break
            # Orçamento financeiro (E2E-6): checado no limite ENTRE visitas —
            # nunca no meio de uma visita já em andamento (URL classifier já
            # chamado, mas Página ainda não) — ver _score_url/pós-download
            # abaixo, que sempre completam a visita corrente até o fim uma
            # vez iniciada. Atomicidade por visita (item 9): overshoot máximo
            # estrutural = custo de exatamente 1 visita (1 chamada URL + no
            # máximo 1 chamada Página), nunca mais.
            if self.max_api_cost_usd is not None and _budget_used_now() >= self.max_api_cost_usd:
                stop_reason = "max_api_cost"; break

            url, depth, tunnel_level = queue.popleft()
            depth_counts[depth] = depth_counts.get(depth, 0) + 1
            url_t0 = now_ms()
            timestamp_iso = time.strftime("%Y-%m-%dT%H:%M:%S")
            snap_a = _cost_snapshot()

            meta = disco_meta.get(url, {"via_tunnel": False, "parent_post": ""})

            # Sinais de proveniência agregados (âncora, contexto, origem).
            ctx = prov.context_for(url, depth)
            canonical_url = canonicalize(url)
            parent_url = ctx.source_urls[0] if ctx.source_urls else ""
            # Chave determinística e inequívoca por evento de processamento
            # (E2E-1B, item 4): liga decisions.csv/jsonl <-> downloads.jsonl
            # <-> discoveries.jsonl (via discovering_visit_id) <-> llm_calls
            # (via url) sem depender de o leitor inferir "mesmo rid + mesma
            # URL" pelo nome dos arquivos. url já é canônica ao entrar na
            # fila (seeds e links descobertos passam por canonicalize()) —
            # visit_id = f"{rid}:{url}" é único porque cada URL só é
            # dequeued/processada uma vez por rid (gate por 'visited' +
            # idempotência de resume acima garantem isso).
            visit_id = f"{rid}:{url}"

            # ── Nível 1: Pré-classificação (URL + contexto) ────────────────
            t0 = now_ms()
            pre_score, pre_decision, pre_status, pre_reason = self._score_url(url, ctx)
            t_ms = now_ms() - t0
            snap_b = _cost_snapshot()
            pre_cost = round(snap_b["cost"] - snap_a["cost"], 8)
            pre_cost_budget = round(snap_b["cost_budget"] - snap_a["cost_budget"], 8)
            pre_cost_actual = round(snap_b["cost_actual"] - snap_a["cost_actual"], 8)

            html            = ""
            html_path       = ""
            download_status = "NOT_RUN"
            download_reason = ""
            post_decision   = None
            post_status     = "NOT_RUN"
            post_score      = 0.0
            post_details: dict = {}
            tP              = 0

            allow_expand = (
                not self.dry_run
                and self._depth_allowed(depth)
                and pre_decision == "ACCEPT"
            )
            # Download desacoplado de --save-pages: baixa quando o conteúdo é
            # necessário (pós-classificação, extração, expansão ou persistência).
            content_needed = (
                self.page_classifier is not None
                or bool(has_extractor)
                or allow_expand
                or self.save_pages
            )
            need_download = (pre_decision == "ACCEPT") and content_needed

            # Politeness (opt-in): robots.txt e rate limiting (coleta prolongada).
            if need_download and self.robots is not None and not self.robots.allowed(url):
                download_status = "SKIPPED_ROBOTS"
                need_download = False
            if need_download and self.rate_limiter is not None:
                self.rate_limiter.wait(url)

            # ── Download (com telemetria) ──────────────────────────────────
            dl = None
            if need_download:
                dl = downloader.download(url)
                html = dl.html
                download_status = dl.download_status
                if download_status == "FAILED":
                    download_reason = dl.error_type or "download_failed"
                    print(f"[WARN] Falha ao baixar {url}: "
                          f"{dl.error_type} {dl.error_message or ''}")

            # ── Nível 2: Pós-classificação (conteúdo, representação única) ──
            # Chamado sempre que o download foi COMPLETED, mesmo sem texto
            # (ex.: PDF/binário) — o PageClassifier decide PENDENTE/FAILED de
            # forma uniforme (reason="empty_text"/"pdf_no_extractable_text"),
            # em vez de deixar esses casos silenciosamente como
            # post_status="NOT_RUN" e fora da contagem de falhas técnicas.
            # PDF (Content-Type ou extensão da URL) é extraído por
            # extract_pdf_text, mas passa pelo MESMO filtro de suficiência e
            # dispatch único ao scorer que HTML — mesma representação para
            # todas as abordagens.
            if self.page_classifier and download_status == "COMPLETED":
                t0 = now_ms()
                post_decision, post_status, post_score, post_details = self._classify_page(
                    html, url,
                    is_pdf=dl.is_pdf if dl is not None else False,
                    raw_bytes=dl.raw_bytes if dl is not None else None,
                )
                tP = now_ms() - t0

            # ── Retenção no corpus (pós-decisão) e política de expansão ─────
            stored = self._retention_decision(pre_decision, post_status, post_decision)
            do_expand, expand_mode = self._expansion_decision(
                depth, pre_decision, post_status, post_decision, html, tunnel_level
            )

            # ── Filtro de escopo por idioma (opt-in) ───────────────────────
            # Página CONFIDENTEMENTE de outro idioma fica fora do escopo:
            # não retida no corpus e não expandida (poda o ramo de outro idioma).
            # Idioma desconhecido ('') recebe o benefício da dúvida (permanece).
            page_lang = post_details.get("language", "")
            in_scope = not (self.target_language and page_lang
                            and page_lang != self.target_language)
            if not in_scope:
                stored = False
                do_expand = False

            # ── Custo/tempo por URL e contadores da execução ───────────────
            snap_c = _cost_snapshot()
            post_cost = round(snap_c["cost"] - snap_b["cost"], 8)
            post_cost_budget = round(snap_c["cost_budget"] - snap_b["cost_budget"], 8)
            post_cost_actual = round(snap_c["cost_actual"] - snap_b["cost_actual"], 8)
            if post_status != "NOT_RUN":
                n_calls_page += 1
            download_ms = dl.download_ms if dl is not None else 0
            total_url_ms = now_ms() - url_t0

            if need_download:
                counters["downloads_attempted"] += 1
            if download_status == "COMPLETED":
                counters["downloads_succeeded"] += 1
            if post_status == "COMPLETED":
                counters["pages_post_classified"] += 1
                if post_decision == "ACCEPT":
                    counters["pages_post_accepted"] += 1
            if stored:
                counters["pages_stored"] += 1
            if do_expand:
                counters["pages_expanded"] += 1
            post_reason = post_details.get("reason", "") if post_status == "FAILED" else ""
            if "FAILED" in (pre_status, download_status, post_status):
                counters["technical_failures"] += 1
                by_reason = counters.setdefault("technical_failures_by_reason", {})
                for reason in (pre_reason, download_reason, post_reason):
                    if reason:
                        by_reason[reason] = by_reason.get(reason, 0) + 1
            pre_total_ms += t_ms
            download_total_ms += download_ms
            post_total_ms += tP

            # ── Extração estruturada (apenas páginas retidas no corpus) ─────
            if struct_f and html and stored:
                rec = self._extract(
                    html, url, depth,
                    pre_score, pre_decision or "",
                    post_score, post_decision or "",
                )
                if rec is not None:
                    struct_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

            # ── Salvar HTML (evidência bruta de aquisição) ──────────────────
            # Política (E2E-6-hardening, item 8): salva toda página baixada
            # com SUCESSO e efetivamente analisada pelo classificador de
            # Página — independentemente da decisão ACCEPT/REJECT (não mais
            # condicionado a `stored`, que restringia a páginas retidas no
            # corpus). Reprodutibilidade/auditoria da aquisição, não do
            # corpus. Quando não há page_classifier ativo (fora do escopo da
            # execução definitiva), preserva o comportamento histórico
            # (condicionado a `stored`).
            page_downloaded_and_analyzed = (
                html and download_status == "COMPLETED" and self.page_classifier is not None
            )
            save_snapshot = (
                page_downloaded_and_analyzed if self.page_classifier is not None
                else bool(html and stored)
            )
            if pages_dir and save_snapshot:
                saved_idx += 1
                fpath = pages_dir / f"page_{saved_idx:04d}.html"
                try:
                    fpath.write_text(html, encoding="utf-8", errors="ignore")
                    html_path = str(fpath)
                except Exception as e:
                    print(f"[WARN] Falha ao salvar HTML {url}: {e}")

            # ── Expansão da fronteira (política + proveniência) ────────────
            # Links relativos são resolvidos contra final_url (a página
            # REALMENTE acessada após redirecionamento), não a URL original —
            # caso contrário um redirect de /old-path para /new/section/ faria
            # href="img.png" resolver incorretamente contra o path antigo.
            if do_expand and html:
                link_base = (dl.final_url if dl is not None and dl.final_url else url)
                _src_title, link_records = extract_link_records(html, link_base, depth)
                cap = (self.max_links_per_page if self.max_links_per_page > 0
                       else len(link_records))
                if expand_mode == "tunnel":
                    cap = min(cap, self.max_tunnel_links)
                link_records = link_records[:cap]
                child_tunnel = tunnel_level + 1 if expand_mode == "tunnel" else 0
                seed_origins = ctx.seed_origins or [url]
                for lr in link_records:
                    is_new = lr.target_url not in visited
                    prov.add_link(lr, seed_origins)
                    drec = lr.to_record(seed_origins, is_new)
                    drec["discovered_via_tunnel"] = (expand_mode == "tunnel")
                    drec["tunnel_level"] = child_tunnel
                    drec["parent_post_decision"] = post_decision or ""
                    # E2E-1B, item 4: liga esta descoberta ao evento de
                    # processamento (visita) da página que a originou.
                    drec["discovering_visit_id"] = visit_id
                    discoveries_f.write(json.dumps(drec, ensure_ascii=False) + "\n")
                    if is_new:
                        visited.add(lr.target_url)
                        disco_meta[lr.target_url] = {
                            "via_tunnel": (expand_mode == "tunnel"),
                            "parent_post": post_decision or "",
                        }
                        queue.append((lr.target_url, depth + 1, child_tunnel))

            # ── Instrumentação de destino final duplicado (E2E-1, item 6) ───
            # Puramente informativa: não afeta dedup/queue/expansão/retenção.
            canonical_final_url = (
                canonicalize(dl.final_url) if dl is not None and dl.final_url else ""
            )
            final_url_duplicate = bool(
                canonical_final_url and canonical_final_url in seen_final_urls
            )
            if canonical_final_url:
                seen_final_urls.add(canonical_final_url)

            # ── Registro ──────────────────────────────────────────────────
            save_row({
                "visit_id":        visit_id,
                "url":             url,
                "canonical_url":   canonical_url,
                "depth":           depth,
                "mode":            self.mode,
                "timestamp_iso":   timestamp_iso,
                "pre_status":      pre_status,
                "pre_decision":    pre_decision or "",
                "pre_score":       f"{pre_score:.4f}",
                "pre_reason":      pre_reason or "",
                "t_ms":            t_ms,
                "pre_cost":        f"{pre_cost:.8f}",
                "pre_cost_budget": f"{pre_cost_budget:.8f}",
                "pre_cost_actual": f"{pre_cost_actual:.8f}",
                "download_status": download_status,
                "download_reason": download_reason,
                "download_ms":     download_ms,
                "content_type":    (dl.content_type or "") if dl is not None else "",
                "is_pdf":          dl.is_pdf if dl is not None else False,
                "original_url":    url,
                "final_url":       (dl.final_url or "") if dl is not None else "",
                "redirected":      bool(
                    dl is not None and dl.final_url
                    and canonicalize(dl.final_url) != canonicalize(url)
                ),
                "canonical_final_url": canonical_final_url,
                "final_url_duplicate": final_url_duplicate,
                "post_status":     post_status,
                "post_decision":   post_decision or "",
                "post_score":      f"{post_score:.4f}",
                "post_reason":     post_reason,
                "t_ms_page":       tP,
                "post_cost":       f"{post_cost:.8f}",
                "post_cost_budget": f"{post_cost_budget:.8f}",
                "post_cost_actual": f"{post_cost_actual:.8f}",
                "total_url_ms":    total_url_ms,
                "clean_text_chars":      post_details.get("clean_text_chars", ""),
                "sent_text_chars":       post_details.get("sent_text_chars", ""),
                "language":              post_details.get("language", ""),
                "in_scope":               in_scope,
                "stored":                 stored,
                "expanded":               do_expand,
                "discovered_via_tunnel":  meta.get("via_tunnel", False),
                "tunnel_level":           tunnel_level,
                "parent_post_decision":   meta.get("parent_post", ""),
                "anchor_text":     ctx.anchor_text(),
                "parent_url":      parent_url,
                "html_path":       html_path,
                # compatibilidade
                "decision":        pre_decision or "",
                "score":           f"{pre_score:.4f}",
                "decision_page":   post_decision or "",
            })
            # Flush imediato (E2E-1B, item 1): a garantia de idempotência do
            # resume ("uma unidade já concluída e persistida antes da
            # interrupção não pode ser reprocessada") só vale se "persistida"
            # significar realmente em disco, não apenas no buffer interno do
            # processo Python — que se perde tanto em um crash quanto em um
            # kill de processo real. O custo de um flush() por URL é
            # desprezível frente ao I/O de rede já feito por URL.
            csv_f.flush()
            jsonl_f.flush()

            # ── Telemetria de download ─────────────────────────────────────
            if dl is not None:
                drec = dl.to_record()
                drec["depth"] = depth
                drec["snapshot_path"] = html_path or None
                drec["visit_id"] = visit_id
                downloads_f.write(json.dumps(drec, ensure_ascii=False) + "\n")
                downloads_f.flush()
            discoveries_f.flush()

            processed += 1

            # Checkpoint periódico (coleta prolongada, opt-in). csv_f/jsonl_f/
            # downloads_f/discoveries_f já foram flushed por URL acima; o
            # flush aqui permanece por segurança/clareza e cobre struct_f
            # (extração estruturada, fora do escopo da garantia de
            # idempotência desta rodada).
            if (self.checkpoint_path and self.checkpoint_every
                    and processed % self.checkpoint_every == 0):
                if struct_f:
                    struct_f.flush()
                _checkpoint()

        # E2E-3A: correção do stop_reason. O loop acima só chega até aqui
        # sem ter passado por um `break` (shutdown/max_runtime/max_api_cost)
        # quando sua condição `queue and self._urls_allowed(processed)` se
        # torna falsa naturalmente — ou seja, quando a fila esvaziou OU
        # quando o orçamento de URLs foi atingido. Antes desta correção,
        # stop_reason nunca era reatribuído nesse caso e ficava
        # incorretamente "queue_empty" mesmo com URLs restantes na fila
        # (achado do piloto E2E: queue_remaining=260 com
        # stop_reason="queue_empty").
        # Reclassifica para "max_urls" apenas quando nenhum `break` alterou
        # stop_reason (preserva shutdown/max_runtime/max_api_cost intactos,
        # verificados primeiro por já terem interrompido o loop), a fila
        # ainda tem itens, E max_urls não está em modo ilimitado (E2E-6,
        # item 10: `self.max_urls < 0` nunca deve ser reportado como causa da
        # parada, já que não é um teto ativo) — só nesse caso a causa real
        # foi o orçamento de URLs, não a fila vazia. Se a fila E o orçamento
        # se esgotaram na mesma iteração final, prevalece "queue_empty"
        # (fila vazia é a condição mais fundamental de parada).
        if (stop_reason == "queue_empty" and queue
                and self.max_urls >= 0 and processed >= self.max_urls):
            stop_reason = "max_urls"

        # Checkpoint final (coleta prolongada) — persiste a fronteira restante.
        if self.checkpoint_path:
            for _f in (csv_f, jsonl_f, downloads_f, discoveries_f):
                _f.flush()
            if struct_f:
                struct_f.flush()
            _checkpoint()
        if stop_reason != "queue_empty":
            print(f"[MASSIVE] Interrompido ({stop_reason}); "
                  f"fila restante={len(queue)}. Retome com resume=True.")

        csv_f.close()
        jsonl_f.close()
        if struct_f:
            struct_f.close()
        downloads_f.close()
        discoveries_f.close()

        n_accept = 0
        n_failed = 0
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("pre_decision") == "ACCEPT":
                    n_accept += 1
                if row.get("pre_status") == "FAILED":
                    n_failed += 1

        for d in sorted(depth_counts):
            print(f"[{self.mode.upper()}] Depth {d}: {depth_counts[d]} URLs")
        print(f"[{self.mode.upper()}] Concluido - processadas={processed} | "
              f"pre-ACCEPT={n_accept} | pre-FAILED={n_failed}")

        # ── Telemetria de custo e tempo (por execução) ─────────────────────
        # llm_calls_<rid>.jsonl: snapshot completo (todas as chamadas deste
        # processo), escrito só ao final — NÃO crash-safe, mantido por
        # compatibilidade/conveniência de leitura (contém TODOS os campos de
        # LLMCall). O ledger (llm_ledger_<rid>.jsonl, aberto no início de
        # run() e fechado logo abaixo) é a fonte financeira de verdade
        # crash-safe — ver _read_cost_reconciliation().
        llm_calls_path = None
        telemetry_summary: dict = {}
        if self.telemetry is not None:
            llm_calls_path = self.output_dir / f"llm_calls_{rid}.jsonl"
            self.telemetry.write_jsonl(llm_calls_path)
            telemetry_summary = self.telemetry.summary()
            self.telemetry.close_ledger()

        execution = {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "stop_reason": stop_reason,
            "queue_remaining": len(queue),
            "urls_discovered": len(visited),
            "urls_pre_classified": processed,
            "urls_pre_accepted": n_accept,
            "pre_total_ms": pre_total_ms,
            "download_total_ms": download_total_ms,
            "post_total_ms": post_total_ms,
            **counters,
            "llm": telemetry_summary,
            # E2E-6 — orçamento financeiro: acumuladores finais (base
            # reconciliada de execuções anteriores, se resume, + esta
            # execução), contagens de chamada e overshoot estrutural sobre
            # max_api_cost_usd (None quando nenhum orçamento foi configurado).
            "api_cost_budget_usd": _budget_used_now(),
            "api_cost_actual_usd": actual_base + _cost_snapshot()["cost_actual"],
            "n_calls_url": processed,
            "n_calls_page": n_calls_page,
            "max_api_cost_usd": self.max_api_cost_usd,
            "api_cost_overshoot_usd": (
                max(0.0, round(_budget_used_now() - self.max_api_cost_usd, 8))
                if self.max_api_cost_usd is not None else None
            ),
        }
        telemetry_path = self.output_dir / f"telemetry_{rid}.json"
        telemetry_path.write_text(
            json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "mode":           self.mode,
            "run_id":         rid,
            "decisions_csv":  str(csv_path),
            "decisions_jsonl": str(jsonl_path),
            "structured_jsonl": str(struct_path) if has_extractor else None,
            "downloads_jsonl": str(downloads_path),
            "discoveries_jsonl": str(discoveries_path),
            "telemetry_json": str(telemetry_path),
            "llm_calls_jsonl": str(llm_calls_path) if llm_calls_path else None,
            "llm_ledger_jsonl": str(llm_ledger_path) if self.telemetry is not None else None,
            "pages_dir":      str(pages_dir) if pages_dir else None,
            "processed":      processed,
            "execution":      execution,
        }

    # ------------------------------------------------------------------
    # Métodos internos
    # ------------------------------------------------------------------

    def _score_url(
        self, url: str, ctx: LinkContext
    ) -> Tuple[float, Optional[str], str, str]:
        """
        Pré-classificação da URL. Retorna (score, decision, status, reason):
          decision ∈ {"ACCEPT", "REJECT"} ou None (falha técnica)
          status   ∈ {"COMPLETED", "FAILED"}
          reason   — motivo da falha técnica (vazio quando status=="COMPLETED")

        Cada abordagem recebe os sinais aplicáveis à sua interface:
          - Ontologia: URL + âncora + contexto agregado (unificado com embedding
            em 2026-07-10 — antes só via a URL);
          - Embedding: URL + âncora + contexto agregado;
          - LLM: URL + âncora + título do link + contexto + título da origem.

        Falha técnica NUNCA vira REJECT — devolve decision=None, status="FAILED".
        """
        scorer = self.scorer

        # Seam de testabilidade / futuro protocolo de scorer.
        if hasattr(scorer, "classify_url"):
            return scorer.classify_url(url, ctx)

        try:
            if isinstance(scorer, GraphOntologyScorer):
                score = scorer.score(
                    url,
                    anchor_text=ctx.anchor_text(),
                    context_text=ctx.embedding_context(),
                )
                decision = "ACCEPT" if score >= self.threshold else "REJECT"
                return score, decision, "COMPLETED", ""

            if isinstance(scorer, EmbeddingScorer):
                decision, details = scorer.score(
                    url,
                    anchor_text=ctx.anchor_text(),
                    context_text=ctx.embedding_context(),
                )
                score = details.get("score_embedding", 0.0) if details else 0.0
                if decision not in ("ACCEPT", "REJECT"):
                    return score, None, "FAILED", "scorer_failed"
                return score, decision, "COMPLETED", ""

            if isinstance(scorer, LLMScorer):
                decision, meta = scorer.score(  # LLM não produz score contínuo
                    url,
                    anchor_text=ctx.anchor_text(),
                    link_title=ctx.link_title_text(),
                    surrounding_text=ctx.surrounding_text(),
                    source_title=ctx.source_title_text(),
                )
                if decision not in ("ACCEPT", "REJECT"):
                    reason = (meta or {}).get("reason", "scorer_failed")
                    return 0.0, None, "FAILED", reason
                return 0.0, decision, "COMPLETED", ""
        except Exception as e:
            print(f"[WARN] Falha na pré-classificação de {url}: {e}")
            return 0.0, None, "FAILED", "exception"

        return 0.0, None, "FAILED", "scorer_unrecognized"

    def _classify_page(
        self, html: str, url: str,
        is_pdf: bool = False, raw_bytes: Optional[bytes] = None,
    ) -> Tuple[Optional[str], str, float, dict]:
        """
        Pós-classificação do conteúdo (representação única da página, sem
        segmentação em blocos). Retorna (decision, status, score, details):
          decision ∈ {"ACCEPT", "REJECT"} ou None
          status   ∈ {"COMPLETED", "FAILED"}
          details  — clean_text_chars, sent_text_chars, language, reason (se FAILED)

        Texto vazio/insuficiente/bloqueado (CAPTCHA, login, paywall), PDF sem
        texto extraível/ilegível, falha de extração ou falha do scorer NUNCA
        viram REJECT — ficam como status="FAILED" com o motivo em
        details["reason"] (PENDENTE).
        """
        try:
            decision, details = self.page_classifier.classify(
                html, url, is_pdf=is_pdf, raw_bytes=raw_bytes)
        except Exception as e:
            print(f"[WARN] Falha na pós-classificação de {url}: {e}")
            return None, "FAILED", 0.0, {}

        det = details or {}
        score = float(det.get("score", det.get("score_embedding", 0.0)) or 0.0)
        if decision not in ("ACCEPT", "REJECT"):
            return None, "FAILED", score, det
        return decision, "COMPLETED", score, det

    def _retention_decision(
        self, pre_decision: Optional[str], post_status: str, post_decision: Optional[str]
    ) -> bool:
        """
        Página é retida no corpus (repositório) pela PÓS-decisão (conteúdo
        confirmado). O fallback para a pré-decisão só é usado quando NÃO há
        PageClassifier ativo. Quando há PageClassifier ativo, retenção depende
        estritamente de post_status == COMPLETED e post_decision == ACCEPT —
        falha técnica (download FAILED, texto vazio, erro de extração/scorer,
        post_status NOT_RUN/FAILED) NUNCA retém a página, mesmo que a
        pré-decisão tenha sido ACCEPT.
        """
        if self.page_classifier is not None:
            return post_status == "COMPLETED" and post_decision == "ACCEPT"
        return pre_decision == "ACCEPT"

    def _depth_allowed(self, depth: int) -> bool:
        """
        `expand_depth < 0` remove o teto de profundidade (modo ilimitado);
        caso contrário preserva o comportamento histórico `depth < expand_depth`.
        """
        return self.expand_depth < 0 or depth < self.expand_depth

    def _urls_allowed(self, processed: int) -> bool:
        """
        `max_urls < 0` remove o teto de URLs processadas (modo ilimitado);
        caso contrário preserva o comportamento histórico
        `processed < max_urls` — incluindo `max_urls=0` (zero visitas, NÃO
        alterado silenciosamente: `0 < 0` é falso, loop nunca roda).
        """
        return self.max_urls < 0 or processed < self.max_urls

    def _expansion_decision(
        self,
        depth: int,
        pre_decision: Optional[str],
        post_status: str,
        post_decision: Optional[str],
        html: str,
        tunnel_level: int,
    ) -> Tuple[bool, str]:
        """
        Decide a expansão conforme a política. Retorna (expand, mode) com
        mode ∈ {"normal", "tunnel", "none"}.

          - observe_only: expande toda página baixada pré-ACCEPT (pós não trava);
          - hard:         expande apenas pós-ACCEPT;
          - tunnel:       pós-ACCEPT normal; pós-REJECT expande de forma limitada
                          (no máximo 1 pós-REJECT consecutivo no caminho).
        """
        if self.dry_run or not self._depth_allowed(depth) or not html or pre_decision != "ACCEPT":
            return False, "none"

        policy = self.expansion_policy
        if policy == "observe_only":
            return True, "normal"

        if policy == "hard":
            if self.page_classifier is None:
                return True, "normal"
            return (post_status == "COMPLETED" and post_decision == "ACCEPT"), "normal"

        if policy == "tunnel":
            if (self.page_classifier is not None
                    and post_status == "COMPLETED" and post_decision == "REJECT"):
                if tunnel_level >= 1:
                    return False, "none"
                return True, "tunnel"
            return True, "normal"

        return True, "normal"

    def _extract(
        self,
        html: str,
        url: str,
        depth: int,
        score: float,
        decision: str,
        score_page: float,
        decision_page: str,
    ) -> Optional[StructuredRecord]:
        """Extração estruturada — LLM tem prioridade se disponível."""
        rec = None
        if self.llm_extractor:
            rec = self.llm_extractor.extract(
                html=html, url=url, depth=depth,
                score_url=score, decision_url=decision,
                score_page=score_page, decision_page=decision_page,
            )
        if rec is None and self.extractor:
            rec = self.extractor.extract(
                html=html, url=url, depth=depth,
                score_url=score, decision_url=decision,
                score_page=score_page, decision_page=decision_page,
            )
        if rec is not None:
            rec.mode = self.mode
            rec.rep_stem = getattr(self, "rep_stem", "")
        return rec


# ---------------------------------------------------------------------------
# Factory — constrói o pipeline correto para cada modo
# ---------------------------------------------------------------------------

def build_pipeline(a: argparse.Namespace) -> CrawlerPipeline:
    mode = a.mode

    # Coletor de telemetria compartilhado entre pré e pós-classificação LLM.
    telemetry = TelemetryCollector()

    # ── Scorer de URL ──────────────────────────────────────────────────────
    if mode == "ontology":
        print("[ONTO] Carregando GraphOntologyScorer...")
        scorer = GraphOntologyScorer(
            owl_path=a.owl,
            pt_only=a.pt_only,
            domain_keywords=a.domain.split(),
        )

    elif mode == "llm":
        rep_text = _load_rep_text(a)
        print("[LLM] Inicializando LLMScorer (URL/pré-download)...")
        scorer = LLMScorer(
            domain=a.domain,
            representative_text=rep_text,
            model_name=a.llm_model,
            provider=a.llm_provider,
            base_url=a.llm_base_url,
            telemetry=telemetry,
        )

    elif mode == "embedding":
        rep_text = _load_rep_text(a)
        print("[EMB] Inicializando EmbeddingScorer...")
        scorer = EmbeddingScorer(
            domain=a.domain,
            representative_text=rep_text,
            model_name=a.emb_model,
            threshold=a.emb_threshold,
        )

    else:
        raise SystemExit(f"[ERRO] Modo desconhecido: {mode!r}")

    # ── PageClassifier ──────────────────────────────────────────────────────
    # Default (compatibilidade total com o experimento comparativo já
    # congelado): reusa o MESMO scorer do nível URL — comportamento idêntico
    # ao anterior à E2E-1, usado sempre que --page-rep-file não é informado
    # (run_experiments.py nunca informa esse argumento).
    #
    # Quando mode=="llm" e --page-rep-file é informado, constrói um SEGUNDO
    # LLMScorer independente (mesmo provider/modelo/prompt/parsing/timeout —
    # nada disso muda) com um texto representativo PRÓPRIO para a
    # pós-classificação. Isto é o que permite, pela primeira vez, executar
    # URL=representativo_google_geral.txt / Página=representativo_google_scholar.txt
    # em uma única execução (E2E-0, achado bloqueante §2).
    page_clf = None
    if a.classify_pages:
        page_scorer = scorer
        page_rep_file = getattr(a, "page_rep_file", None)
        if mode == "llm" and page_rep_file:
            page_rep_text = Path(page_rep_file).read_text(encoding="utf-8")
            print(f"[LLM] Inicializando LLMScorer (Página/pós-download) — "
                  f"texto representativo próprio: {page_rep_file}")
            page_scorer = LLMScorer(
                domain=a.domain,
                representative_text=page_rep_text,
                model_name=a.llm_model,
                provider=a.llm_provider,
                base_url=a.llm_base_url,
                telemetry=telemetry,
            )
        print(f"[PAGE] Inicializando PageClassifier ({mode})... "
              f"PDF textual: {'HABILITADO (exploratório)' if a.enable_pdf_text else 'desabilitado (default)'}")
        page_clf = PageClassifier(scorer=page_scorer, threshold=a.page_threshold,
                                  enable_pdf_text=a.enable_pdf_text)

    # ── Extratores ────────────────────────────────────────────────────────
    extractor     = StructuredExtractor() if a.extract else None
    llm_extractor = None

    if a.extract_llm:
        # LLM mode usa o próprio provedor; outros modos usam o provedor configurado
        provider = a.llm_provider if mode == "llm" else a.llm_provider
        print(f"[LLM-EXT] Inicializando LLMStructuredExtractor ({provider})...")
        llm_extractor = LLMStructuredExtractor(
            provider=provider,
            model_name=a.llm_model,
            base_url=a.llm_base_url,
        )

    rep_stem = Path(a.rep_file).stem if getattr(a, "rep_file", None) else ""

    return CrawlerPipeline(
        mode=mode,
        output_dir=Path(a.output_dir),
        scorer=scorer,
        page_classifier=page_clf,
        extractor=extractor,
        llm_extractor=llm_extractor,
        threshold=a.threshold,
        max_urls=a.max_urls,
        max_api_cost_usd=getattr(a, "max_api_cost_usd", None),
        expand_depth=a.expand_depth,
        save_pages=a.save_pages,
        dry_run=a.dry_run,
        rep_stem=rep_stem,
        expansion_policy=a.expansion_policy,
        max_links_per_page=a.max_links_per_page,
        target_language=getattr(a, "language", None),
        telemetry=telemetry,
    )


def _load_rep_text(a: argparse.Namespace) -> str:
    if a.gen_profile:
        gen = SemanticProfileGenerator(
            domain=a.domain,
            provider=a.llm_provider,
            model_name=a.llm_model,
            base_url=a.llm_base_url,
        )
        return gen.generate_and_save(output_path=a.profile_out, overwrite=False)
    return Path(a.rep_file).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Focused crawler — uma abordagem por execução.\n"
            "Para comparar as três abordagens use run_experiments.py."
        )
    )

    # Modo
    p.add_argument(
        "--mode",
        choices=["ontology", "llm", "embedding"],
        required=True,
        help="Abordagem de classificação: ontology | llm | embedding.",
    )

    # Seeds e domínio
    p.add_argument("--seeds",  required=True, help="Arquivo de seeds URL[,ANCHOR].")
    p.add_argument("--domain", required=True, help="Descrição/keywords do domínio.")

    # Ontologia
    p.add_argument("--owl",       help="Arquivo OWL (obrigatório para --mode ontology).")
    p.add_argument("--threshold", type=float, default=0.24,
                   help="Limiar de aceitação ontológica na pré-classificação (URL). "
                        "Default: 0.24 (F1-ótimo recalibrado — ver "
                        "CALIBRACAO_LIMIARES_CONTEXTO.md).")
    p.add_argument("--pt-only",   action="store_true")

    # LLM
    p.add_argument("--rep-file",    help="Texto representativo (.txt) para LLM/Embedding "
                                          "(URL/pré-download).")
    p.add_argument("--page-rep-file", default=None,
                   help="Texto representativo (.txt) PRÓPRIO para o classificador de "
                        "Página/pós-download (apenas --mode llm). Se omitido (default), "
                        "a Página reusa o MESMO LLMScorer da URL — comportamento idêntico "
                        "ao pré-E2E-1. Mesmo provider/modelo/prompt/parsing/timeout da URL; "
                        "apenas o texto representativo muda.")
    p.add_argument("--gen-profile", action="store_true",
                   help="Gera o perfil semântico via LLM (substitui --rep-file).")
    p.add_argument("--profile-out", default="representativo_gerado.txt")
    p.add_argument("--llm-provider", choices=["gemini", "ollama", "deepseek_api"],
                   default="gemini")
    p.add_argument("--llm-model",   default="models/gemini-3.1-flash-lite",
                   help="Modelo LLM (default depende do provider escolhido via --llm-provider; "
                        "para gemini default=models/gemini-3.1-flash-lite, baseline histórico "
                        "models/gemini-2.5-flash-lite). Passe explicitamente para ollama/deepseek_api.")
    p.add_argument("--llm-base-url", default=None)

    # Embedding
    p.add_argument("--emb-model",
                   default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--emb-threshold", type=float, default=0.18,
                   help="Limiar de aceitação de embedding na pré-classificação (URL). "
                        "Default: 0.18 (F1-ótimo recalibrado — ver "
                        "CALIBRACAO_LIMIARES_CONTEXTO.md).")

    # Crawl
    p.add_argument("--max-urls",     type=int,   default=50,
                   help="Teto de URLs processadas (processed < max_urls). "
                        "Negativo (ex.: -1) = sem teto explícito (ilimitado). Default: 50.")
    p.add_argument("--max-api-cost-usd", type=float, default=None,
                   help="Orçamento financeiro (USD) das chamadas LLM, tarifa oficial "
                        "peak+cache-real do deepseek-v4-flash — critério de parada "
                        "checado no limite ENTRE visitas (nunca no meio de uma). "
                        "Default: None (sem orçamento financeiro).")
    p.add_argument("--expand-depth", type=int,   default=0,
                   help="Teto de profundidade de expansão (depth < expand_depth). "
                        "Negativo (ex.: -1) = sem teto explícito (ilimitado). Default: 0.")
    p.add_argument("--expansion-policy", choices=["hard", "observe_only", "tunnel"],
                   default="observe_only",
                   help="Política de expansão (default: observe_only). "
                        "hard=expande só pós-ACCEPT; observe_only=pós não trava a "
                        "expansão; tunnel=pós-REJECT expande de forma limitada.")
    p.add_argument("--max-links-per-page", type=int, default=0,
                   help="Máximo de links enfileirados por página (0=sem limite). "
                        "Evita que um hub domine a fronteira e traz diversidade de domínios.")
    p.add_argument("--language", default=None,
                   help="Filtro de escopo por idioma (ex.: pt). Página de outro idioma "
                        "detectado fica fora do escopo (não retida, não expandida). "
                        "Default: sem filtro.")
    p.add_argument("--dry-run",      action="store_true")
    p.add_argument("--output-dir",   required=True)

    # Classificador de página
    p.add_argument("--classify-pages", action="store_true")
    p.add_argument("--page-threshold", type=float, default=0.20,
                   help="Limiar pós-classificação (página) genérico — runner.py roda uma "
                        "única abordagem por invocação, então não distingue onto/emb como "
                        "run_experiments.py (--onto-page-threshold/--emb-page-threshold). "
                        "Ao invocar runner.py diretamente para ontologia ou embedding, "
                        "passe explicitamente 0.24 (ontologia) ou 0.54 (embedding) — "
                        "valores F1-ótimos recalibrados, ver CALIBRACAO_LIMIARES_CONTEXTO.md. "
                        "Este default genérico (0.20) NÃO é calibrado para nenhuma abordagem.")
    p.add_argument("--enable-pdf-text", action="store_true",
                   help="Habilita extração/classificação de PDF textual (pypdf). "
                        "Default: DESABILITADO — PDF fica fora do escopo processável "
                        "(post_status=FAILED, reason=pdf_disabled, PENDENTE, nunca "
                        "ACCEPT/REJECT). Uso exploratório apenas; ver "
                        "NOTA_METODOLOGICA.md, adendo 2026-07-11.")

    # Extração
    p.add_argument("--extract",     action="store_true",
                   help="Extração estruturada heurística.")
    p.add_argument("--extract-llm", action="store_true",
                   help="Extração estruturada via LLM.")

    # Saída de páginas
    p.add_argument("--save-pages", action="store_true")

    a = p.parse_args()

    # Validações
    if a.mode == "ontology" and not a.owl:
        raise SystemExit("[ERRO] --mode ontology requer --owl.")
    if a.mode in ("llm", "embedding") and not a.rep_file and not a.gen_profile:
        raise SystemExit(
            "[ERRO] --mode llm/embedding requer --rep-file ou --gen-profile."
        )

    seeds = read_seeds(Path(a.seeds))
    if not seeds:
        raise SystemExit("[ERRO] Nenhuma seed válida encontrada.")

    pipeline = build_pipeline(a)
    result = pipeline.run(seeds)

    print(f"\n[RUNNER] Saídas em: {result['decisions_csv']}")
    if result.get("structured_jsonl"):
        print(f"[RUNNER] Extração: {result['structured_jsonl']}")
    if result.get("pages_dir"):
        print(f"[RUNNER] Páginas: {result['pages_dir']}")


if __name__ == "__main__":
    main()
