Set-Location "<PROJECT_ROOT>"
Write-Host "=== EXECUCAO DEFINITIVA FINAL - Semantic Crawler TEA ===" -ForegroundColor Cyan
Write-Host "Comando congelado (protocolo E2E-6-hardening2, code_snapshot=09ea8c72...)" -ForegroundColor Cyan
Write-Host "Diretorio: coleta_definitiva_final/ (execucao interrompida anterior preservada em coleta_definitiva/)" -ForegroundColor Cyan
Write-Host ""

$pyArgs = @(
  "crawl_massive.py",
  "--mode", "llm",
  "--seeds", "seeds.txt",
  "--domain", "Transtorno do Espectro Autista (TEA)",
  "--rep-file", "representativo_google_geral.txt",
  "--page-rep-file", "representativo_google_scholar.txt",
  "--llm-provider", "deepseek_api",
  "--llm-model", "deepseek-v4-flash",
  "--expansion-policy", "hard",
  "--max-links-per-page", "0",
  "--max-urls", "-1",
  "--expand-depth", "-1",
  "--max-api-cost-usd", "10.00",
  "--save-pages",
  "--per-domain-delay", "1.0",
  "--global-delay", "0.0",
  "--respect-robots",
  "--checkpoint", "coleta_definitiva_final/checkpoint.json",
  "--checkpoint-every", "200",
  "--max-runtime-min", "2880",
  "--output-dir", "coleta_definitiva_final"
)

& ".\.venv\Scripts\python.exe" @pyArgs 2>&1 | Tee-Object -FilePath "coleta_definitiva_final_console.log"

Write-Host ""
Write-Host "=== EXECUCAO ENCERRADA (ver acima o motivo) ===" -ForegroundColor Yellow
