# voice-clone — terminal de teste pronto para usar.
# Abre um PowerShell com o ambiente configurado (env vars do motor + CLI no PATH).
# Uso:  .\abrir-terminal-teste.ps1
$ErrorActionPreference = "Stop"
$proj = "C:\Users\Meu Computador\Projects\voice-clone"
Set-Location $proj

# Env vars obrigatorias do motor XTTS
$env:PYTHONIOENCODING = "utf-8"
$env:COQUI_TOS_AGREED = "1"
$env:REQUESTS_CA_BUNDLE = "$proj\data\ca-bundle-combined.pem"

# CLI no PATH (pode digitar "voice-clone" direto). O FFmpeg vendored e
# adicionado pelo proprio adaptador (synthesis.py), nao precisa aqui.
$env:PATH = "$proj\.venv\Scripts;" + $env:PATH

Write-Host ""
Write-Host "  voice-clone — terminal de teste" -ForegroundColor Cyan
Write-Host "  ==================================" -ForegroundColor Cyan
Write-Host "  Voz registrada: minha-voz (15.9s de amostra, WhatsApp)"
Write-Host "  Motor:          XTTS-v2, pt-BR, CPU"
Write-Host ""
Write-Host "  --- narre um roteiro ---" -ForegroundColor Yellow
Write-Host "  voice-clone narrate --voice minha-voz ``"
Write-Host "      --script out\e2e\roteiro.md ``"
Write-Host "      --out out\meu-teste --engine xtts"
Write-Host ""
Write-Host "  Opcoes uteis:  --speed 1.0   (0.25 a 4.0)"
Write-Host "                 --paragraph-pause 500   (ms entre paragrafos)"
Write-Host "                 --rate-limit 30   (sinteses por voz por minuto)"
Write-Host ""
Write-Host "  --- liste vozes ---" -ForegroundColor Yellow
Write-Host "  voice-clone voice list"
Write-Host ""
Write-Host "  --- adicione outra voz (exige --consent) ---" -ForegroundColor Yellow
Write-Host '  voice-clone voice add --name outra-voz --audio "C:\caminho\para\audio.wav" --consent'
Write-Host ""
Write-Host "  Os arquivos .wav/.mp3/.srt/.provenance.json aparecem em --out" -ForegroundColor DarkGray
Write-Host "  Sair: digite  exit  ou feche a janela." -ForegroundColor DarkGray
Write-Host ""

# Prompt interativo — voce digita os comandos acima.
powershell -NoExit -Command "Set-Location '$proj'"
