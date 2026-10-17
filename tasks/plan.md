# Implementation Plan: Voice Clone

## Overview

CLI local em Python que registra a voz do usuário (com consentimento), narra
roteiros `.md`/`.txt` nessa voz usando XTTS-v2 em CPU, e emite `.wav` + `.srt`
com marca de proveniência. Segurança (validação de fronteira, consentimento,
rate limit) é a fundação, não uma camada posterior.

## Architecture Decisions

- **Motor atrás de protocolo `Synthesizer`** — XTTS-v2 (ou qualquer outro) fica
  atrás de uma interface. Permite mockar nos testes (CPU não roda em CI/TDD) e
  trocar o motor sem reescrever `narration`/`export`.
- **Consentimento como gate no domínio, não na UI** — `voice_profile` é a única
  porta de entrada; `synthesis` recusa voz sem consentimento. Não depende de a
  CLI estar entre o usuário e o código (abrausar a UI não burla).
- **Validação numa só fronteira** — todo input de arquivo/caminho passa por
  `security.validate_*`. Módulos de domínio recebem dados já validados. Evita
  reinterpretação duplicada (princípio do AGENTS.md do REA: dononor de cada
  interpretação).
- **Fila baseada em manifest** — `narration` usa estado em disco
  (`out/.manifest.json`) para retomada idempotente. Sem dependência de banco.
- **Marca de proveniência via ffmetadata/INFO** — grava evidência de
  sinteticidade + voz de origem + timestamp no próprio áudio (exigência da skill).

## Task List

### Phase 1: Fundação (segurança + perfil de voz)

- [ ] **Task 1:** Esqueleto do projeto + toolchain
  - Acceptance: `pyproject.toml` com deps, `src/voice_clone/__init__.py`,
    ruff/mypy/pytest configurados; `.gitignore` cobre `data/`, `out/`, `scripts/`, `.venv`
  - Verify: `pip install -e ".[dev]"` ok; `ruff check .` e `pytest` rodam (0 testes)
  - Files: `pyproject.toml`, `src/voice_clone/__init__.py`, `.gitignore`
  - Deps: None | Scope: S

- [ ] **Task 2:** Módulo `security` — erros, validação de caminho, magic-bytes de áudio
  - Acceptance: `ValidationError` tipada; `validate_path_out` impede traversal;
    `validate_reference_audio` rejeita tipo/tamanho inválidos **sem confiar na extensão**
  - Verify: `pytest tests/test_security.py` — inclui abuse cases
    (path traversal, arquivo 10GB simulado, extensão falsa)
  - Files: `src/voice_clone/security.py`, `tests/test_security.py`
  - Deps: Task 1 | Scope: M

- [ ] **Task 3:** Módulo `security` — rate limit por voz + validação de roteiro
  - Acceptance: rate limit falha fechada por voz (janela/min); `validate_script`
    limita tamanho e trata como dado (não template)
  - Verify: `pytest tests/test_security.py` — teste de exceder rate limit,
    roteiro gigante rejeitado
  - Files: `src/voice_clone/security.py`, `tests/test_security.py`
  - Deps: Task 2 | Scope: S

- [ ] **Task 4:** Módulo `voice-profile` — registro com consentimento
  - Acceptance: `add_voice(name, audios, consent)` persiste perfil + consentimento
    com timestamp/escopo; `get_voice` retorna `ConsentRequired` se faltar
  - Verify: `pytest tests/test_voice_profile.py` — inclui "sem consentimento →
    recusa"
  - Files: `src/voice_clone/voice_profile.py`, `tests/test_voice_profile.py`
  - Deps: Task 3 | Scope: M

### Checkpoint: Fundação
- [ ] `pytest` verde; `ruff`/`mypy` limpos; consentimento bloqueia por domínio

### Phase 2: Síntese + narração (fatiamento vertical)

- [ ] **Task 5:** Protocolo `Synthesizer` + fake para testes
  - Acceptance: dataclass/Protocol `Synthesizer.synthesize(text, voice) -> Audio`;
    `FakeSynthesizer` grava silêncio determinístico (sem ML)
  - Verify: `pytest` — narração já testável sem modelo
  - Files: `src/voice_clone/synthesis.py`, `tests/test_synthesis.py`
  - Deps: Task 4 | Scope: S

- [ ] **Task 6:** Adaptador XTTS-v2 (heavy, opt-in)
  - Acceptance: `XTTSSynthesizer` implementa o protocolo; download/cache do modelo;
    marcado `@pytest.mark.heavy`, pulado sem `RUN_HEAVY=1`
  - Verify: `RUN_HEAVY=1 pytest -m heavy` (manual, CPU) **ou** unit test do
    caminho de erro (modelo ausente → mensagem clara)
  - Files: `src/voice_clone/synthesis.py`, `tests/test_synthesis.py`
  - Deps: Task 5 | Scope: M

- [ ] **Task 7:** Módulo `narration` — fila com retomada
  - Acceptance: divide roteiro em blocos (parágrafos), narra em ordem, grava
    manifest; roteiros prontos **não** reprocessados na 2ª execução
  - Verify: `pytest tests/test_narration.py` — teste de retomada idempotente
  - Files: `src/voice_clone/narration.py`, `tests/test_narration.py`
  - Deps: Task 5 | Scope: M

- [ ] **Task 8:** Módulo `export` — wav/mp3 + SRT sincronizado + proveniência
  - Acceptance: concatena blocos, emite `.wav`/`.mp3`, gera `.srt` com timestamps
    reais; grava marca de proveniência (voz + timestamp + "sintético")
  - Verify: `pytest tests/test_export.py` — SRT parseável, marca presente,
    duração coerente
  - Files: `src/voice_clone/export.py`, `tests/test_export.py`
  - Deps: Task 7 | Scope: M

### Checkpoint: Fluxo core
- [ ] Roteiro `.md` → `.wav` + `.srt` via `FakeSynthesizer` (extremo a extremo, sem ML)
- [ ] Revisão humana antes da UI

### Phase 3: CLI + prosódia + polish

- [ ] **Task 9:** CLI — `voice add` e `narrate`
  - Acceptance: `voice-clone voice add` exige consentimento; `narrate` valida
    tudo pela fronteira e usa fila; erros legíveis (exit code != 0)
  - Verify: `pytest tests/test_cli.py` (CliRunner) + smoke manual
  - Files: `src/voice_clone/cli.py`, `tests/test_cli.py`
  - Deps: Task 8 | Scope: M

- [ ] **Task 10:** Controles de prosódia (velocidade, pausa entre parágrafos)
  - Acceptance: flags `--speed`, `--paragraph-pause` aplicadas no export
  - Verify: `pytest tests/test_export.py` — duração muda conforme esperado
  - Files: `src/voice_clone/export.py`, `src/voice_clone/cli.py`
  - Deps: Task 8 | Scope: S

- [ ] **Task 11:** Cobertura + verificação final
  - Acceptance: cobertura ≥80% em `security`, `voice_profile`, `narration`;
    `ruff`, `mypy`, `pytest` todos limpos
  - Verify: `pytest --cov` relatório; `npm`-equivalente do check completo
  - Files: config/pyproject, testes
  - Deps: Task 9, 10 | Scope: S

### Checkpoint: Completo
- [ ] Todos os Success Criteria da SPEC.md atendidos
- [ ] Revisão humana

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| XTTS-v2 muito lento em CPU | Med | Fatiar em blocos + fila retomável; motor atrás de protocolo p/ trocar |
| Modelo de ~2GB na 1ª execução | Med | Cache único, mensagem clara, doc; `FakeSynthesizer` mantém dev/teste sem ML |
| `coqui-ai/TTS` instável em Win/3.12 | Alto | Testar instalação **antes** do Task 6; fallback: adaptador outro motor |
| Sem GPU = sem heavy testes em CI | Baixo | Testes unitários cobrem contrato; heavy é opt-in local |
| Consentimento burlado por caminho alternativo | Alto | Gate no domínio (`voice_profile`/`synthesis`), não na CLI; teste de abuso |

## Open Questions
- (nenhum bloqueante — os 2 da SPEC foram respondidos: CPU aceita, download ok)
