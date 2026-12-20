#!/usr/bin/env python
"""
Orquestra execuções independentes do focused crawler para comparação metodológica.

Cada abordagem (ontology, llm, embedding) roda de forma completamente isolada.
Para LLM é possível comparar múltiplos providers (Gemini, DeepSeek, Ollama) via
--llm-providers; e múltiplos textos representativos via --rep-files-llm /
--rep-files-emb.  Uma pipeline independente é criada por combinação
provider × rep_file.

Estrutura de saída com múltiplos providers:
  <experiment_dir>/
    onto/
    llm_gemini_<stem>/
    llm_deepseek_<stem>/
    emb_<stem>/
    eval/
    rep_sensitivity/
    manifest.json

Uso — Gemini + DeepSeek (comparação de providers):
  python run_experiments.py \\
      --seeds seeds.txt \\
      --domain "Transtorno do Espectro Autista (TEA)" \\
      --owl dominio.owl \\
      --rep-file representativo.txt \\
      --llm-providers gemini deepseek_api \\
      --deepseek-model deepseek-v4-flash \\
      --max-urls 100 --expand-depth 1 \\
      --experiment-dir experimento_01 \\
      --save-pages --classify-pages --extract \\
      --relevance-judgments relevance_judgments.csv

Uso — múltiplos representativos (análise de sensibilidade da fonte):
  python run_experiments.py \\
      --seeds seeds.txt \\
      --domain "Transtorno do Espectro Autista (TEA)" \\
      --owl dominio.owl \\
      --rep-files-llm rep_scholar.txt rep_google.txt \\
      --rep-files-emb rep_scholar.txt rep_google.txt \\
      --llm-providers gemini deepseek_api \\
      --max-urls 100 --expand-depth 1 \\
      --experiment-dir experimento_02 \\
      --save-pages --classify-pages --extract \\
      --relevance-judgments relevance_judgments.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler.repository import Repository
from focused_crawler import provenance


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _common_params(a: argparse.Namespace) -> dict:
    """Parâmetros de crawl comuns a todas as abordagens (para o config.json)."""
    return {
        "max_urls": a.max_urls,
        "expand_depth": a.expand_depth,
        "expansion_policy": a.expansion_policy,
        "max_links_per_page": a.max_links_per_page,
        "language": a.language,
        "page_threshold_default": a.page_threshold,
        "onto_page_threshold": a.onto_page_threshold if a.onto_page_threshold is not None else a.page_threshold,
        "emb_page_threshold": a.emb_page_threshold if a.emb_page_threshold is not None else a.page_threshold,
        "save_pages": a.save_pages,
        "classify_pages": a.classify_pages,
        "enable_pdf_text": a.enable_pdf_text,
        "extract": a.extract,
        "extract_llm": a.extract_llm,
    }


def _run(cmd: list[str], label: str) -> subprocess.CompletedProcess:
    print(f"\n{'='*60}")
    print(f"[{_ts()}] INICIANDO: {label}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"[WARN] {label} terminou com código {result.returncode}")
    return result


def _find_csv(directory: Path) -> Optional[Path]:
    csvs = sorted(directory.glob("decisions_*.csv"), key=lambda p: p.stat().st_mtime)
    return csvs[-1] if csvs else None


def _find_jsonl(directory: Path, prefix: str = "structured_") -> Optional[Path]:
    files = sorted(
        directory.glob(f"{prefix}*.jsonl"),
        key=lambda p: p.stat().st_mtime,
    )
    return files[-1] if files else None


def _safe_stem(path: str) -> str:
    """Retorna o stem do arquivo, sanitizado para uso como nome de diretório."""
    return Path(path).stem.replace(" ", "_")


def _auto_import_db(out_dir: Path, info: dict) -> Optional[str]:
    """
    Cria e popula um repositório SQLite exclusivo para a variante em out_dir.
    Retorna o caminho do .db ou None se não houver structured_*.jsonl.
    """
    jsonl = _find_jsonl(out_dir, "structured_")
    if not jsonl:
        return None

    db_path = out_dir / "repository.db"
    try:
        with Repository(db_path) as repo:
            repo.import_jsonl(jsonl, verbose=False)
        print(f"[REPO] Repositório criado: {db_path} "
              f"({db_path.stat().st_size // 1024} KB)")
        return str(db_path)
    except Exception as exc:
        print(f"[REPO] Falha ao criar repositório em {db_path}: {exc}")
        return None


def _provider_slug(provider: str, model: str = "") -> str:
    """
    Gera um slug legível para o subdiretório.
      deepseek_api / deepseek-chat  → deepseek
      gemini / models/gemini-2.5-flash → gemini
      ollama / gemma3:4b            → ollama_gemma3
    """
    base = provider.replace("_api", "")
    if base == "ollama" and model:
        # gemma3:4b → gemma3, llama3.2:latest → llama3
        model_slug = model.split(":")[0].replace("/", "_").replace(".", "")
        return f"ollama_{model_slug}"
    return base


def _run_llm_variant(
    python: str,
    exp_dir: Path,
    rep_file: str,
    common: list[str],
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str],
    gen_profile: bool,
    profile_out: str,
    domain: str,
    relevance_judgments: Optional[str],
    manifest_approaches: dict,
    a: Optional[argparse.Namespace] = None,
    experiment_run_id: str = "",
) -> None:
    stem = _safe_stem(rep_file)
    slug = _provider_slug(llm_provider, llm_model)
    # O slug do provider/modelo é sempre incluído no subdiretório (mesmo em
    # execuções com um único provider), para que invocações separadas
    # apontando para o mesmo --experiment-dir nunca colidam em "llm_<stem>".
    subdir_name = f"llm_{slug}_{stem}"
    out_dir = exp_dir / subdir_name
    out_dir.mkdir(exist_ok=True)

    prov = provenance.record_run_provenance(
        out_dir,
        experiment_run_id=experiment_run_id,
        approach_id=subdir_name,
        approach="llm",
        domain=domain,
        params=_common_params(a),
        input_paths=[a.seeds, rep_file],
        provider=llm_provider,
        model=llm_model,
        representative_source=Path(rep_file).name,
    )

    cmd = [python, "runner.py",
           "--mode", "llm",
           "--llm-provider", llm_provider,
           "--llm-model", llm_model,
           "--rep-file", rep_file,
           "--page-threshold", str(a.page_threshold if a else 0.20),
           "--output-dir", str(out_dir),
           ] + common
    if gen_profile:
        cmd += ["--gen-profile", "--profile-out", profile_out]
    if llm_base_url:
        cmd += ["--llm-base-url", llm_base_url]

    _run(cmd, f"LLM ({llm_provider} / {llm_model}) ← {stem}")

    csv = _find_csv(out_dir)
    manifest_approaches[subdir_name] = {
        "mode": "llm",
        "provider": llm_provider,
        "provider_slug": slug,
        "output_dir": str(out_dir),
        "decisions_csv": str(csv) if csv else None,
        "model": llm_model,
        "rep_file": rep_file,
        "rep_stem": stem,
        "run_id": prov["run_id"],
        "config_json": str(out_dir / "config.json"),
        "inputs": prov["inputs"],
    }
    db = _auto_import_db(out_dir, manifest_approaches[subdir_name])
    if db:
        manifest_approaches[subdir_name]["repository_db"] = db

    _run_report(python, exp_dir, subdir_name,
                manifest_approaches[subdir_name], domain)


def _run_emb_variant(
    python: str,
    exp_dir: Path,
    rep_file: str,
    common: list[str],
    emb_model: str,
    emb_threshold: float,
    page_threshold: float,
    gen_profile: bool,
    profile_out: str,
    domain: str,
    manifest_approaches: dict,
    a: Optional[argparse.Namespace] = None,
    experiment_run_id: str = "",
) -> None:
    stem = _safe_stem(rep_file)
    subdir_name = f"emb_{stem}"
    out_dir = exp_dir / subdir_name
    out_dir.mkdir(exist_ok=True)

    prov = provenance.record_run_provenance(
        out_dir,
        experiment_run_id=experiment_run_id,
        approach_id=subdir_name,
        approach="embedding",
        domain=domain,
        params={**_common_params(a), "emb_model": emb_model, "emb_threshold": emb_threshold},
        input_paths=[a.seeds, rep_file],
        provider=None,
        model=emb_model,
        representative_source=Path(rep_file).name,
    )

    cmd = [python, "runner.py",
           "--mode", "embedding",
           "--emb-model", emb_model,
           "--emb-threshold", str(emb_threshold),
           "--page-threshold", str(page_threshold),
           "--rep-file", rep_file,
           "--output-dir", str(out_dir),
           ] + common
    if gen_profile:
        cmd += ["--gen-profile", "--profile-out", profile_out]

    _run(cmd, f"Embedding ({emb_model}) ← {stem}")

    csv = _find_csv(out_dir)
    manifest_approaches[subdir_name] = {
        "mode": "embedding",
        "output_dir": str(out_dir),
        "decisions_csv": str(csv) if csv else None,
        "model": emb_model,
        "threshold": emb_threshold,
        "page_threshold": page_threshold,
        "rep_file": rep_file,
        "rep_stem": stem,
        "run_id": prov["run_id"],
        "config_json": str(out_dir / "config.json"),
        "inputs": prov["inputs"],
    }
    db = _auto_import_db(out_dir, manifest_approaches[subdir_name])
    if db:
        manifest_approaches[subdir_name]["repository_db"] = db

    _run_report(python, exp_dir, subdir_name,
                manifest_approaches[subdir_name], domain)


def _run_report(
    python: str,
    exp_dir: Path,
    label: str,
    info: dict,
    domain: str,
) -> None:
    csv_path = info.get("decisions_csv")
    if not csv_path or not Path(csv_path).exists():
        return
    out_dir = Path(info["output_dir"])
    structured = _find_jsonl(out_dir, "structured_")
    metrics_json = exp_dir / "eval" / "summary_metrics.json"

    rep_stem = info.get("rep_stem", "")
    title = f"Relatório {label.upper()}"
    if rep_stem:
        title += f" [{rep_stem}]"
    title += f" – {domain[:35]}"

    cmd = [python, "report_run.py", "--decisions", csv_path, "--title", title]
    if structured and structured.exists():
        cmd += ["--structured", str(structured)]
    if metrics_json.exists():
        cmd += ["--metrics", str(metrics_json)]
    _run(cmd, f"Relatório {label}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Executa crawls independentes por abordagem e texto representativo."
    )

    # Argumentos compartilhados
    p.add_argument("--seeds", required=True)
    p.add_argument("--domain", required=True)
    p.add_argument("--max-urls", type=int, default=100)
    p.add_argument("--expand-depth", type=int, default=0)
    p.add_argument("--expansion-policy", choices=["hard", "observe_only", "tunnel"],
                   default="observe_only",
                   help="Política de expansão idêntica em todas as abordagens "
                        "(default: observe_only).")
    p.add_argument("--max-links-per-page", type=int, default=0,
                   help="Máximo de links enfileirados por página (0=sem limite). "
                        "Idêntico em todas as abordagens.")
    p.add_argument("--language", default=None,
                   help="Filtro de escopo por idioma (ex.: pt), idêntico em todas as "
                        "abordagens. Página de outro idioma fica fora do escopo.")
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--save-pages", action="store_true")
    p.add_argument("--classify-pages", action="store_true")
    p.add_argument("--enable-pdf-text", action="store_true",
                   help="Habilita extração/classificação de PDF textual (pypdf), "
                        "repassado a todas as abordagens. Default: DESABILITADO — PDF "
                        "fica fora do escopo processável (PENDENTE, reason=pdf_disabled). "
                        "Uso exploratório apenas; ver NOTA_METODOLOGICA.md, adendo "
                        "2026-07-11.")
    p.add_argument("--page-threshold", type=float, default=0.20,
                   help="Limiar pós-classificação (página) default, usado por LLM e como "
                        "fallback para ontologia/embedding quando --onto-page-threshold / "
                        "--emb-page-threshold não são passados.")
    p.add_argument("--onto-page-threshold", type=float, default=0.24,
                   help="Limiar pós-classificação (página) específico para ontologia. "
                        "Default: 0.24 (F1-ótimo recalibrado pós-remoção de chunks — "
                        "ver CALIBRACAO_LIMIARES_CONTEXTO.md). Se omitido, usa este "
                        "default em vez de --page-threshold.")
    p.add_argument("--emb-page-threshold", type=float, default=0.54,
                   help="Limiar pós-classificação (página) específico para embedding. "
                        "Default: 0.54 (F1-ótimo recalibrado pós-remoção de chunks — "
                        "ver CALIBRACAO_LIMIARES_CONTEXTO.md). Se omitido, usa este "
                        "default em vez de --page-threshold.")
    p.add_argument("--extract", action="store_true",
                   help="Extração estruturada heurística.")
    p.add_argument("--extract-llm", action="store_true",
                   help="Extração estruturada via LLM.")

    # Ontologia
    p.add_argument("--owl", help="Arquivo OWL (obrigatório para modo ontologia).")
    p.add_argument("--threshold", type=float, default=0.24,
                   help="Limiar de aceitação ontológica na pré-classificação (URL). "
                        "Default: 0.24 (F1-ótimo recalibrado — ver "
                        "CALIBRACAO_LIMIARES_CONTEXTO.md).")
    p.add_argument("--pt-only", action="store_true")

    # Textos representativos
    p.add_argument(
        "--rep-file",
        help="Texto representativo único compartilhado (LLM e Embedding). "
             "Ignorado se --rep-files-llm / --rep-files-emb forem fornecidos.",
    )
    p.add_argument(
        "--rep-files-llm",
        nargs="+",
        metavar="REP_FILE",
        help="Um ou mais textos representativos para LLM. "
             "Uma pipeline independente é criada para cada arquivo.",
    )
    p.add_argument(
        "--rep-files-emb",
        nargs="+",
        metavar="REP_FILE",
        help="Um ou mais textos representativos para Embedding. "
             "Uma pipeline independente é criada para cada arquivo.",
    )
    p.add_argument("--gen-profile", action="store_true",
                   help="Gera perfil semântico via LLM (substitui --rep-file).")
    p.add_argument("--profile-out", default="representativo_gerado.txt")

    # LLM — providers
    p.add_argument(
        "--llm-providers",
        nargs="+",
        choices=["gemini", "ollama", "deepseek_api"],
        default=["gemini"],
        metavar="PROVIDER",
        help="Um ou mais LLM providers. Ex: gemini deepseek_api. "
             "Uma pipeline independente por provider × rep_file.",
    )
    p.add_argument("--llm-model", default="models/gemini-3.1-flash-lite",
                   help="Modelo Gemini (default: models/gemini-3.1-flash-lite, "
                        "escolhido por custo/latência para reduzir custo antes da execução "
                        "prolongada de 48-72h. Baseline histórico: models/gemini-2.5-flash-lite; "
                        "ver NOTA_METODOLOGICA.md.")
    p.add_argument("--llm-base-url", default=None,
                   help="Base URL para proxy Gemini customizado.")
    p.add_argument("--deepseek-model", default="deepseek-v4-flash",
                   help="Modelo DeepSeek (default: deepseek-v4-flash; thinking já vem "
                        "desabilitado por padrão em LLMScorer.thinking=False). Baseline "
                        "histórico: deepseek-chat; ver NOTA_METODOLOGICA.md.")
    p.add_argument("--deepseek-base-url", default=None,
                   help="Base URL da API DeepSeek (deixe vazio para usar o padrão).")
    p.add_argument("--ollama-model", default="gemma2:2b",
                   help="Modelo Ollama local único (default: gemma2:2b — modelo local "
                        "oficial da execução principal). Ignorado se --ollama-models for "
                        "fornecido. Use 'ollama list' para ver os disponíveis.")
    p.add_argument("--ollama-models", nargs="+", default=None, metavar="MODEL",
                   help="Um ou mais modelos Ollama locais (default, quando omitido: "
                        "[gemma2:2b], via --ollama-model). Uma pipeline independente é "
                        "criada por modelo (e por rep_file), com subdiretórios não "
                        "ambíguos (ex.: llm_ollama_gemma2_<stem>). Quando fornecido, tem "
                        "precedência sobre --ollama-model. "
                        "Modelo oficial da execução PRINCIPAL: gemma2:2b (representante "
                        "local/baseline). llama3.2:3b foi avaliado em testes preliminares "
                        "— teve boa qualidade de classificação, mas timeouts recorrentes e "
                        "inviabilidade de custo temporal em escala com a representação "
                        "textual única (sem chunks); permanece registrado como análise "
                        "exploratória, EXCLUÍDO da execução principal — ver "
                        "NOTA_METODOLOGICA.md §6.4/adendo 2026-07-11. Pode ser passado "
                        "explicitamente (--ollama-models llama3.2:3b) para reexecutar essa "
                        "análise exploratória, fora da configuração oficial. gemma3:270m e "
                        "gemma3:1b foram descartados: teste real mostrou incapacidade de "
                        "discriminação (ACCEPT universal, mesmo em perguntas triviais) "
                        "independente do prompt.")
    p.add_argument("--ollama-base-url", default=None,
                   help="Base URL do servidor Ollama (default: http://localhost:11434).")

    # Embedding
    p.add_argument("--emb-model",
                   default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--emb-threshold", type=float, default=0.18,
                   help="Limiar de aceitação de embedding na pré-classificação (URL). "
                        "Default: 0.18 (F1-ótimo recalibrado — ver "
                        "CALIBRACAO_LIMIARES_CONTEXTO.md).")

    # Seleção de abordagens
    p.add_argument(
        "--approaches", nargs="+",
        choices=["ontology", "llm", "embedding"],
        default=["ontology", "llm", "embedding"],
        help="Abordagens a executar (default: todas).",
    )

    # Avaliação
    p.add_argument("--relevance-judgments",
                   help="CSV de classificação manual para avaliação automática.")
    p.add_argument("--skip-eval", action="store_true",
                   help="Pula avaliação comparativa.")

    a = p.parse_args()

    # Limiar pós-classificação por abordagem: usa o valor específico se dado,
    # senão cai para --page-threshold (fallback só relevante se o usuário
    # explicitamente desativar o default calibrado, o que a CLI não permite
    # hoje — na prática, --onto-page-threshold/--emb-page-threshold já vêm
    # com os valores F1-ótimos recalibrados como default, sem depender de o
    # usuário lembrar de passá-los). Ontologia e embedding têm escalas de
    # score diferentes (seção 11 de CALIBRACAO_LIMIARES_CONTEXTO.md), por
    # isso não devem compartilhar um único limiar de página calibrado.
    onto_page_threshold = (a.onto_page_threshold if a.onto_page_threshold is not None
                            else a.page_threshold)
    emb_page_threshold = (a.emb_page_threshold if a.emb_page_threshold is not None
                           else a.page_threshold)

    # Resolve listas de rep files — fallback para --rep-file quando não especificado
    rep_files_llm: list[str] = a.rep_files_llm or ([a.rep_file] if a.rep_file else [])
    rep_files_emb: list[str] = a.rep_files_emb or ([a.rep_file] if a.rep_file else [])

    # Monta configuração de cada provider LLM
    llm_provider_cfgs: list[dict] = []
    for prov in a.llm_providers:
        if prov == "deepseek_api":
            llm_provider_cfgs.append({
                "provider": "deepseek_api",
                "model": a.deepseek_model,
                "base_url": a.deepseek_base_url,
            })
        elif prov == "ollama":
            ollama_models = a.ollama_models if a.ollama_models else [a.ollama_model]
            for ollama_model in ollama_models:
                llm_provider_cfgs.append({
                    "provider": "ollama",
                    "model": ollama_model,
                    "base_url": a.ollama_base_url,
                })
        else:  # gemini
            llm_provider_cfgs.append({
                "provider": "gemini",
                "model": a.llm_model,
                "base_url": a.llm_base_url,
            })

    exp_dir = Path(a.experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    experiment_run_id = provenance.new_run_id()

    manifest: dict = {
        "experiment_dir": str(exp_dir.resolve()),
        "experiment_run_id": experiment_run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "approaches": {},
        "args": vars(a),
    }

    common = [
        "--seeds", a.seeds,
        "--domain", a.domain,
        "--max-urls", str(a.max_urls),
        "--expand-depth", str(a.expand_depth),
        "--expansion-policy", a.expansion_policy,
        "--max-links-per-page", str(a.max_links_per_page),
    ]
    if a.language:
        common += ["--language", a.language]
    if a.save_pages:
        common.append("--save-pages")
    if a.classify_pages:
        common.append("--classify-pages")
    if a.enable_pdf_text:
        common.append("--enable-pdf-text")
    if a.extract:
        common.append("--extract")
    if a.extract_llm:
        common.append("--extract-llm")

    # ------------------------------------------------------------------
    # 1. Ontologia (única — não usa texto representativo)
    # ------------------------------------------------------------------
    if "ontology" in a.approaches:
        if not a.owl:
            print("[EXPERIMENTO] --owl não fornecido; pulando execução ontológica.")
        else:
            onto_dir = exp_dir / "onto"
            onto_dir.mkdir(exist_ok=True)
            onto_prov = provenance.record_run_provenance(
                onto_dir,
                experiment_run_id=experiment_run_id,
                approach_id="onto",
                approach="ontology",
                domain=a.domain,
                params={**_common_params(a), "threshold": a.threshold, "pt_only": a.pt_only},
                input_paths=[a.seeds, a.owl],
            )
            cmd = [python, "runner.py",
                   "--mode", "ontology",
                   "--owl", a.owl,
                   "--threshold", str(a.threshold),
                   "--page-threshold", str(onto_page_threshold),
                   "--output-dir", str(onto_dir),
                   ] + common
            if a.pt_only:
                cmd.append("--pt-only")
            _run(cmd, "Ontologia")
            csv = _find_csv(onto_dir)
            manifest["approaches"]["onto"] = {
                "mode": "ontology",
                "output_dir": str(onto_dir),
                "decisions_csv": str(csv) if csv else None,
                "threshold": a.threshold,
                "page_threshold": onto_page_threshold,
                "run_id": onto_prov["run_id"],
                "config_json": str(onto_dir / "config.json"),
                "inputs": onto_prov["inputs"],
            }
            db = _auto_import_db(onto_dir, manifest["approaches"]["onto"])
            if db:
                manifest["approaches"]["onto"]["repository_db"] = db
            _run_report(python, exp_dir, "onto",
                        manifest["approaches"]["onto"], a.domain)

    # ------------------------------------------------------------------
    # 2. LLM — uma pipeline por (provider × rep_file)
    # ------------------------------------------------------------------
    if "llm" in a.approaches:
        if not rep_files_llm:
            print("[EXPERIMENTO] Nenhum rep file para LLM; use --rep-file ou --rep-files-llm.")
        for cfg in llm_provider_cfgs:
            for rep_file in rep_files_llm:
                _run_llm_variant(
                    python, exp_dir, rep_file, common,
                    cfg["provider"], cfg["model"], cfg["base_url"],
                    a.gen_profile, a.profile_out,
                    a.domain, a.relevance_judgments,
                    manifest["approaches"],
                    a=a, experiment_run_id=experiment_run_id,
                )

    # ------------------------------------------------------------------
    # 3. Embedding — uma pipeline por texto representativo
    # ------------------------------------------------------------------
    if "embedding" in a.approaches:
        if not rep_files_emb:
            print("[EXPERIMENTO] Nenhum rep file para Embedding; use --rep-file ou --rep-files-emb.")
        for rep_file in rep_files_emb:
            _run_emb_variant(
                python, exp_dir, rep_file, common,
                a.emb_model, a.emb_threshold, emb_page_threshold,
                a.gen_profile, a.profile_out,
                a.domain, manifest["approaches"],
                a=a, experiment_run_id=experiment_run_id,
            )

    # ------------------------------------------------------------------
    # 4. Avaliação comparativa — TODAS as variantes (provider × modelo ×
    #    texto representativo), não apenas a primeira de cada modo/provider.
    #    Cada combinação onto / llm_<provider>[_<modelo>]_<stem> / emb_<stem>
    #    é avaliada individualmente vs gold, sob seu approach_id (chave do
    #    manifest), para não colapsar llama3.2:3b e gemma2:2b numa única
    #    métrica "ollama".
    # ------------------------------------------------------------------
    if not a.skip_eval:
        approaches = manifest["approaches"]
        # Todas as variantes com CSV de decisões, rotuladas pelo approach_id
        # (chave do manifest = subdir_name, já único por provider/modelo/stem).
        all_variants = {
            key: info["decisions_csv"]
            for key, info in approaches.items()
            if info.get("decisions_csv")
        }

        # A avaliação só roda quando o gold está disponível
        if not a.relevance_judgments:
            print("\n[EXPERIMENTO] --relevance-judgments nao fornecido; "
                  "avaliacao vs gold sera executada manualmente apos anotacao do pool.")
        elif not all_variants:
            print("\n[EXPERIMENTO] Nenhum CSV de decisoes encontrado; avaliacao pulada.")
        else:
            eval_dir = exp_dir / "eval"
            eval_dir.mkdir(exist_ok=True)
            eval_cmd = [python, "evaluate_runs.py",
                        "--relevance-judgments", a.relevance_judgments,
                        "--output", str(eval_dir)]
            for key, csv_path in all_variants.items():
                eval_cmd += ["--decisions", f"{key}={csv_path}"]

            _run(eval_cmd, f"Avaliacao vs Gold ({' x '.join(sorted(all_variants))})")
            manifest["eval_dir"] = str(eval_dir)

    # ------------------------------------------------------------------
    # 5. Análise de sensibilidade (quando há múltiplas variantes por modo)
    # ------------------------------------------------------------------
    approaches = manifest["approaches"]
    llm_items  = [(k, v) for k, v in approaches.items() if v.get("mode") == "llm"]
    emb_items  = [(k, v) for k, v in approaches.items() if v.get("mode") == "embedding"]

    needs_sensitivity = (len(llm_items) > 1 or len(emb_items) > 1)

    if needs_sensitivity and not a.skip_eval:
        sens_dirs = []
        sens_labels = []

        for key, info in llm_items + emb_items:
            # Cria um "experimento virtual" com apenas esse subdiretório
            # apontando para compare_experiments.py. Usa a chave do manifest
            # (approach_id, já único por provider/modelo/stem) como rótulo,
            # para não colidir quando dois modelos Ollama usam o mesmo
            # texto representativo (ambos teriam mode="llm" + mesmo stem).
            out_dir = Path(info["output_dir"])
            sens_dirs.append(str(out_dir))
            sens_labels.append(key)

        if len(sens_dirs) >= 2:
            sens_out = exp_dir / "rep_sensitivity"
            sens_out.mkdir(exist_ok=True)
            sens_cmd = [python, "compare_experiments.py",
                        "--experiments"] + sens_dirs + [
                        "--labels"] + sens_labels + [
                        "--output", str(sens_out)]
            if a.relevance_judgments:
                sens_cmd += ["--relevance-judgments", a.relevance_judgments]
            _run(sens_cmd, "Análise de Sensibilidade — Textos Representativos")
            manifest["rep_sensitivity_dir"] = str(sens_out)

    # ------------------------------------------------------------------
    # 6. Manifesto
    # ------------------------------------------------------------------
    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest_path = exp_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"[{_ts()}] EXPERIMENTO CONCLUÍDO")
    print(f"  Diretório: {exp_dir.resolve()}")
    print(f"  Manifesto: {manifest_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
