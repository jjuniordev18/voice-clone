# Task List: Voice Clone

> Plano completo: `plan.md` · Spec: `../SPEC.md`
> Ordem estrita por dependência. Cada tarefa deixa o sistema funcional.

## Phase 1: Fundação

- [x] **Task 1:** Esqueleto do projeto + toolchain ✅ *ruff/mypy limpos, pytest roda, sem torch* 
  - Acceptance: `pyproject.toml` com deps (TTS, pydub, pydantic, click/typer, pytest, ruff, mypy); `src/voice_clone/__init__.py`; ruff/mypy/pytest configurados; `.gitignore` cobre `data/`, `out/`, `scripts/`, `.venv`, `*.pyc`
  - Verify: `pip install -e ".[dev]"` ok · `ruff check .` · `pytest` roda
  - Files: `pyproject.toml`, `src/voice_clone/__init__.py`, `.gitignore`
  - Deps: — · Escopo: S

- [x] **Task 2:** `security` — erros, validação de caminho, magic-bytes de áudio ✅
- [x] **Task 3:** `security` — rate limit por voz + validação de roteiro ✅ *20 testes, cobertura 89%*

- [x] **Task 4:** `voice-profile` — registro com consentimento ✅ *15 testes, cobertura 96%*

### ▶ Checkpoint: Fundação ✅
- [x] `pytest` verde (35) · `ruff check .` limpo · `mypy` limpo
- [x] Consentimento bloqueia no **domínio** (`require_consent`, não só na CLI)

## Phase 2: Síntese + narração (vertical)

- [x] **Task 5:** Protocolo `Synthesizer` + `FakeSynthesizer` ✅ *8 testes, determinístico sem ML*

- [x] **Task 6:** Adaptador XTTS-v2 (heavy, opt-in) ✅ *fail fast: pacote `TTS` trava em <3.12; usei fork `coqui-tts`. Import lazy, sem download. Motor real pendente de `pip install ".[tts]"`.*

- [x] **Task 7:** `narration` — fila com retomada ✅ *14 testes, cobertura 98%, idempotência/retomada/fingerprint cobertos*

- [x] **Task 8:** `export` — wav/mp3 + SRT + proveniência ✅ *12 testes, cobertura 100%*

### ▶ Checkpoint: Fluxo core ✅
- [x] Extremo a extremo: `.md` → `.wav` + `.srt` com `FakeSynthesizer` (**sem ML**)
- [ ] **Revisão humana** antes da UI

## Phase 3: CLI + polish

- [x] **Task 9:** CLI — `voice add` e `narrate` ✅ *7 testes CliRunner, Annotated style, consentimento no domínio*

- [x] **Task 10:** Prosódia (`--speed`, `--paragraph-pause`) ✅ *ffmpeg atempo (timbre ok), pausa absoluta, SRT recalculado*

- [x] **Task 11:** Cobertura + verificação final ✅ *ruff/mypy/pytest limpos, cobertura 92% geral (security 91% · voice_profile 98% · narration 98% — todos ≥80%), rate limit ligado e persistente, Success Criteria da SPEC marcados*

### ▶ Checkpoint: Completo ✅
- [x] Todos os Success Criteria de `SPEC.md` atendidos (8 validados · 1 parcial `[~]`: fala real pt-BR depende do motor `coqui-tts` a instalar)
- [ ] Revisão humana final *(pendente — aguardando você ouvir/ver os artefatos e aprovar)*
