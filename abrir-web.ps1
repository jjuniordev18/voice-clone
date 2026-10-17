# Logica do app web do Voice Clone. Chamado por `abrir-web.bat` (duplo clique).
# Nao e para duplo clique direto (o Windows abre .ps1 no editor de texto).
#
# O servidor roda em PRIMEIRO PLANO: fechar esta janela mata o servidor junto
# (sem processo orfao preso na porta). O navegador abre sozinho quando o
# servidor responder.
$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $proj

$py = Join-Path $proj ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[ERRO] .venv nao encontrado em $proj\.venv" -ForegroundColor Red
    Read-Host "Pressione Enter para fechar"
    exit 1
}

# Licenca CPML (nao-comercial) do XTTS-v2 — ja aceita por voce.
$env:COQUI_TOS_AGREED = "1"

# Certificado combinado (certifi + raiz do Kaspersky) para baixar modelo.
$pem = Join-Path $proj "data\ca-bundle-combined.pem"
if (Test-Path $pem) { $env:REQUESTS_CA_BUNDLE = $pem }

# Porta do servidor (respeita uma porta já definida; senão usa 8000).
if (-not $env:VOICE_CLONE_PORT) { $env:VOICE_CLONE_PORT = "8000" }
$url = "http://127.0.0.1:$($env:VOICE_CLONE_PORT)"

Write-Host ""
Write-Host "=== Voice Clone (app web) ===" -ForegroundColor Cyan
Write-Host "Servidor: $url" -ForegroundColor Yellow
Write-Host "Se o navegador nao abrir sozinho, acesse $url manualmente."
Write-Host "Para parar: feche esta janela ou pressione Ctrl+C."
Write-Host ""

# Job de fundo: espera o servidor responder e entao abre o navegador.
# (VOICE_CLONE_NO_BROWSER=1 pula esta etapa — usado apenas em testes automatizados.)
$browserJob = $null
if (-not $env:VOICE_CLONE_NO_BROWSER) {
    $browserJob = Start-Job -ScriptBlock {
        param($statusUrl, $pageUrl)
        for ($i = 0; $i -lt 120; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $r = Invoke-WebRequest -Uri $statusUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
                if ($r.StatusCode -eq 200) { Start-Process $pageUrl; return }
            } catch { /* servidor ainda subindo */ }
        }
        Write-Host "[AVISO] o navegador nao abriu: o servidor nao respondeu em 60s." -ForegroundColor Yellow
    } -ArgumentList "$url/api/status", $url
}

# Servidor em primeiro plano (bloqueia ate voce fechar/Ctrl+C).
try {
    & $py -m voice_clone.web
} finally {
    if ($browserJob) {
        Stop-Job -Job $browserJob -ErrorAction SilentlyContinue
        Remove-Job -Job $browserJob -ErrorAction SilentlyContinue
    }
}
