@echo off
rem ============================================================
rem  Voice Clone — app web (duplo clique para abrir)
rem  Abre o navegador em http://127.0.0.1:8000 quando pronto.
rem  Feche esta janela (ou Ctrl+C) para parar o servidor.
rem ============================================================
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0abrir-web.ps1"
