# Spec: Voice Clone, narrador de roteiros com clonagem de voz local

## Objective

CLI local (Python) que clona a voz do próprio usuário a partir de áudios de
referência fornecidos por ele e narra roteiros de texto, gerando áudio (wav/mp3)
e legendas SRT sincronizadas.

**Usuário:** dono da voz, narrando os próprios roteiros (caso legítimo do vídeo
de referência: "clona minha voz e narra meus roteiros").

**Sucesso:** rodar um comando que converta um arquivo `.txt`/`.md` em áudio
narrado na voz registrada + `.srt`, com marca de proveniência, validando todas
as entradas e registrando consentimento por voz.

**Uso indevido fora de escopo por design:** o app só opera sobre vozes
previamente registradas com consentimento explícito; não há caminho para clonar
voz de terceiros sem esse registro.

Além da CLI, há uma interface web local (`voice-clone-web`): uma página com
botões que roda no navegador em `localhost` e reutiliza o mesmo domínio já
testado (gate de consentimento, validação por magic-bytes, rate limit,
motor XTTS-v2, exportação wav/mp3/SRT/proveniência). A síntese em CPU demora
minutos, então roda numa thread de fundo e o browser acompanha o progresso por
polling. Uso pessoal/não-comercial (licença CPML do XTTS-v2).

## Tech stack

- Python 3.12.10 (instalado via winget em
  `C:\Users\Meu Computador\AppData\Local\Programs\Python\Python312\python.exe`)
- Motor de síntese: XTTS-v2 (`TTS`, fork mantido `coqui-ai/TTS`), escolhido por
  suportar pt-BR e clonagem zero-shot, rodando em CPU (sem GPU)
- `pydub` + ffmpeg 9.0.1 (já instalado) para conversão/edição de áudio
- `pydantic` para validação de input na fronteira (equivalente Python de `zod`)
- Interface web: `fastapi` + `uvicorn` (+ `python-multipart` p/ upload); página
  única servida de `static/index.html` (HTML/CSS/JS sem build)
- `pytest` para testes
- Sem dependência de rede em runtime: modelos baixados uma vez e cacheados

## Commands

```bash
# Ambiente (uma vez)
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"          # CLI
python -m pip install -e ".[dev,tts,web]"  # + motor real + interface web

# Motor real: torch CPU (sem GPU) + codec + transformers 4.x
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install torchcodec six
# transformers 5.x QUEBRA o XTTS-v2 em CPU (past_key_values chega como None
# no passo de decode -> "AttributeError: 'NoneType' object has no attribute
# 'get_seq_length'"). A serie 4.x mantem a API esperada pelo coqui-tts.
python -m pip install "transformers>=4.57,<5"

# Desenvolvimento
voice-clone --help                 # CLI
voice-clone voice add --name eu --audio ref/*.wav --consent
voice-clone narrate --voice eu --script roteiro.md --out out/

# Interface web local (abre http://127.0.0.1:8000 no navegador)
voice-clone-web                     # ou: duplo clique em abrir-web.bat

# Verificação
pytest --cov=voice_clone --cov-report=term-missing
ruff check . && ruff format --check .
mypy voice_clone
```

## Project structure

```
Projects/voice-clone/
├── SPEC.md                  # este documento
├── .gitignore               # não versiona data/, out/, vendor/ (~219 MB), .venv/
├── .github/workflows/ci.yml # CI: ruff + mypy + pytest (sintaxe validada; sem remoto ainda)
├── tasks/
│   ├── plan.md              # plano técnico (Phase 2)
│   └── todo.md              # lista de tarefas (Phase 3)
├── pyproject.toml           # packaging + deps + config de lint/type
├── abrir-web.bat            # launcher da interface web (duplo clique)
├── abrir-web.ps1            # lógica do launcher (chamado pelo .bat)
├── src/voice_clone/
│   ├── security.py          # módulo `security`: validação, rate limit, consent gate
│   ├── voice_profile.py     # módulo `voice-profile`
│   ├── synthesis.py         # módulo `synthesis`
│   ├── narration.py         # módulo `narration`
│   ├── export.py            # módulo `export`
│   ├── cli.py               # módulo `cli`
│   ├── web.py               # módulo `web`: FastAPI sobre o domínio (pool + jobs)
│   └── static/index.html    # interface web (HTML/CSS/JS sem build)
├── tests/
│   ├── test_security.py
│   ├── test_voice_profile.py
│   ├── test_narration.py
│   ├── test_export.py
│   └── test_web.py
├── scripts/                 # validadores E2E (web/features/E2E) — versionados
├── data/vozes/              # perfis + áudios de referência (gitignored)
├── vendor/ffmpeg-shared/    # FFmpeg de terceiros (gitignored, ~219 MB)
└── out/                     # áudio + srt + histórico gerados (gitignored)
```

## Code style

```python
def validate_reference_audio(path: Path, *, max_bytes: int = 50 * 1024 * 1024) -> ReferenceAudio:
    """Valida áudio de referência na fronteira. Levanta ValidationError, nunca retorna None."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValidationError(f"arquivo não encontrado: {resolved.name}")
    if resolved.stat().st_size > max_bytes:
        raise ValidationError(f"áudio excede {max_bytes // (1024 * 1024)}MB")
    ...
```

- Tipagem completa (`from __future__ import annotations`), sem `Any` em APIs públicas
- Erros de domínio: exceção `ValidationError` tipada, nunca `print` de erro
- Todo input de arquivo/usuário passa por função `validate_*` no módulo `security`
- Nomes: `snake_case` funções/variáveis, `PascalCase` tipos, constantes `UPPER_SNAKE`

## Testing strategy

- **pytest**, testes em `tests/`, espelhando módulos
- Nível unitário: validação de input, gating de consentimento, parsing SRT,
  fila de narração (retomada), limites de rate, sem carregar o modelo
- Nível integração (opt-in): `@pytest.mark.heavy` gera áudio real com modelo;
  roda só quando `RUN_HEAVY=1`, porque a CPU é lenta e não deve bloquear o
  loop TDD
- Cobertura alvo: ≥80% nos módulos `security`, `voice_profile`, `narration`
- Modelo de síntese isolado atrás de protocolo `Synthesizer` para mock

## Boundaries

- **Always:** validar todo input na fronteira; registrar consentimento por voz
  antes de sintetizar; marcar proveniência no áudio de saída; rodar testes antes
  de commit; auditoria de dependências antes de release
- **Ask first:** adicionar dependência; trocar motor de síntese; schema de dados
  persistido; expor qualquer interface de rede
- **Never:** commitar segredos (nenhum esperado); clonar voz sem consentimento
  registrado; logar conteúdo de áudio/roteiro em telemetria; executar input de
  caminho sem resolver/validar

## Security (da skill `security-and-hardening`)

**Threat model: trust boundaries**

1. **Áudio de referência** (arquivo do usuário): validação de tipo/tamanho/
   duração magic-bytes, nunca confiar na extensão
2. **Roteiro de texto** (arquivo do usuário): limitar tamanho, tratar como
   dado, não como template/eval
3. **Caminhos de saída**: resolver, impedir traversal, criar dirs com
   permissão restrita
4. **Consentimento**: dado persistido com timestamp + escopo; gate obrigatório
   no caminho de síntese (não só na UI)

**Abuse cases primeiro:** "e se eu apontar para `/etc`", "e se o roteiro tiver
10GB", "e se eu clonar a voz de alguém sem consentimento", "e se o nome de voz
contiver path traversal". Cada um vira teste.

**Controles:**

- Rate limit por voz (nº de sínteses/min): falha fechada
- Validação com `pydantic` em toda fronteira
- Áudio de saída com marca de proveniência (chunk INFO/ffmetadata) indicando
  "sintético + voz de origem + timestamp"
- Dados de consentimento: reter só o necessário, com data de expiração

## Success criteria

Legenda: `[x]` validado por teste/smoke · `[~]` parcial.

- [x] `voice-clone voice add` registra voz só com consentimento confirmado
- [x] `voice-clone narrate` falha com erro claro se voz não registrada/sem consentimento
- [x] Roteiro `.md` → `.wav` + `.mp3` + `.srt` sincronizado, em pt-BR, validado
      com o motor real `coqui-tts`/XTTS-v2 sobre voz clonada de amostra real
      (CLI `voice add` → `narrate --engine xtts`, exit 0; wav 12s de fala pt-BR,
      SRT de 2 blocos sincronizado, sidecar de proveniência `synthetic: true`)
- [x] Áudio de entrada inválido (tipo/tamanho/traversal) é rejeitado com `ValidationError`
- [x] Síntese bloqueada para voz sem consentimento (testada)
- [x] Rate limit por voz ativo e testado, persistente em disco (`state_path`),
      ligado ao `narrate` com `--rate-limit`
- [x] `pytest` verde, cobertura ≥80% nos módulos de segurança/perfil/narração
      (security 91% · voice_profile 98% · narration 98% · total 92%)
- [x] Marca de proveniência presente no arquivo gerado (sidecar + tags ID3)
- [x] Retomada de fila: roteiros já prontos não são reprocessados
- [x] Interface web local (`voice-clone-web`) narra pela voz registrada,
      validada de ponta a ponta com o motor real `XTTS-v2` via HTTP
      (`scripts/web_validate.py`: `voice add` → `narrate` → 4 artefatos servidos,
      proveniência `synthetic: true`; consentimento/rate limit re-aplicados no
      servidor). Cobertura da camada web 89% (15 testes)
- [x] Tom/estilo da voz por presets (neutro, dramático, profissional,
      brincadeira, calmo, misterioso), aplicados via `rubberband` (pitch) +
      `atempo` (velocidade) numa única passada de FFmpeg e registrados na
      proveniência (`tone`, `tone_pitch`, `effective_speed`). XTTS-v2 não aceita
      emoção nativa, então o estilo é aproximado por prosódia
- [x] Cancelar e pausar a geração com controle cooperativo entre blocos
      (`NarrationControl`/`NarrationCancelledError` no domínio; endpoints
      `/api/jobs/{id}/cancel|pause|resume` na web). Testado de forma
      determinística com um sintetizador gated (sem corrida de timing)
- [x] Blocos por duração (1/2 min) com re-narração de um bloco só: corte por
      tempo usando taxa medida no motor real (7,75 chars/s); `drop_block`
      invalida um bloco e o manifest reaproveita os demais
- [x] `sanitize_for_tts` entrega só pontuação falável: o ponto vira vírgula,
      porque no motor real ele não é prosódia — 2 pontos no meio de uma frase de
      95 chars custavam **+6.081 ms** e o ponto final, +650 ms (o XTTS falava/
      pausava). Depois da troca o mesmo texto ficou 7.329 ms contra 7.702 ms sem
      pontuação, ou seja, dentro do ruído. Separador de milhar some (`1.000` →
      `1000`, e não "um vírgula zero"), decimal vira vírgula portuguesa (`3,14`)
      e abreviação vira `Dr,` (leitura "doutor" intacta). Vírgula no fim do bloco
      sai, para o bloco tocado sozinho não terminar com entonação suspensa
- [x] Validação E2E das features novas com o motor real
      (`scripts/features_validate.py`: saneamento + tom + corte por tempo)
- [x] Pré-escuta rápida: narrar só a 1ª frase (~20 s, `preview_script`) com o
      tom/velocidade escolhidos, antes de pagar o roteiro inteiro (minutos em
      CPU). Usa o mesmo pipeline, o mesmo pool e a mesma validação (consentimento
      no domínio, rate limit); só o trecho escolhido muda. Fica fora do histórico.
      Corta a frase no texto cru — sem abrir frase dentro de reticência (`Olá...
      tudo bem?` é uma frase só) — e só então saneia a frase escolhida, então não
      diverge da narração real: vira `Olá, tudo bem?`, e não `Olá,`
- [x] Pool de workers limitado: `VOICE_CLONE_MAX_WORKERS` restrito a [1, 4],
      padrão 1, com fila consumida por esse pool; `/api/narrate` devolve
      `queue_ahead`. O XTTS usa todos os núcleos, então duas narrações
      simultâneas desacelerariam ambas. Teste prova que o 2º job fica `queued`
      enquanto o 1º segura o gate
- [x] Histórico persistente: cada narração concluída grava `job.meta.json` e o
      lifespan recarrega no startup (`/api/history` + painel na UI), então
      reiniciar o servidor mantém as narrações prontas. Metadado corrompido é
      ignorado (best-effort)
- [x] Filtro e exportação do histórico: a barra acima da lista filtra por voz,
      tom, data ou trecho do roteiro (busca em `data-busca` por linha, com aviso
      próprio quando nada bate) e o botão `⬇ Tudo (ZIP)` baixa
      `GET /api/history/export` com tudo que está concluído — áudios, SRT,
      proveniência, blocos e metadados, sob `<job-id>/`. O ZIP é montado em
      arquivo temporário (nada de dezenas de MB em RAM) e apagado após o envio
      pelo `background` do `FileResponse`; só entram jobs `done` com pasta
      própria e nenhum caminho vem da URL. Histórico vazio → 404.
- [x] Reaproveitamento de síntese: `POST /api/narrate` guarda uma chave
      (sha256 de texto+voz+tom+velocidade+pausa+corte) no job e, quando o
      mesmo conjunto já terminou em outro job, o worker **copia** os arquivos
      prontos em vez de sintetizar (`job.message` vira
      "concluído (reaproveitada)"; a cópia tem pasta própria, então excluir
      uma narração não apaga a outra). Com o motor real medido ao vivo: 9,3 s
      (inclui carga do modelo) → 0,44 s no mesmo texto. A chave vive no
      `job.meta.json` (sobrevive a restart) e pré-escutas nunca reaproveitam;
      qualquer falha na cópia limpa a pasta e cai na síntese normal. Testes
      cobrem contagem de chamadas ao motor, parâmetro diferente, restart e
      pré-escuta.
- [x] Versionamento + CI: Git com `.gitignore` corrigido (`scripts/` era ignorado
      embora guarde os validadores; `vendor/` de ~219 MB não era) e workflow
      `.github/workflows/ci.yml` com ruff, mypy e pytest + gate de cobertura 85%
      (cobertura medida: 91%). *O workflow foi validado sintaticamente, não
      executado: o repositório ainda não tem remoto.*

- [x] Recuperação de jobs antigos: os jobs anteriores à persistência não tinham
      `job.meta.json`, mas gravam voz, tom, velocidade, data, blocos e duração no
      `narracao.provenance.json`. O startup relê esse sidecar e os traz de volta
      marcados como `recovered`. O roteiro e o corte por duração não estão no
      sidecar e seguem desconhecidos; a UI diz "roteiro não registrado" em vez de
      fingir roteiro vazio. Pasta sem áudio (narração abortada) fica de fora.
      Verificado contra os dados reais: 5 narrações visíveis (1 com meta + 4
      recuperadas) e a 6ª pasta, que só tem `blocks/` vazio, corretamente fora.

- [x] Exclusão e tom no histórico: `DELETE /api/history/{id}` tira a narração da
      memória e apaga a pasta. O `rmtree` só roda com o caminho do job em memória
      **e** conferido dentro de `_OUT_ROOT` — id desconhecido ou com `../` → 404,
      job em andamento → 409, pasta fora da área → 409. A linha do histórico passou
      a mostrar o tom como rótulo legível (`tom Neutro`), inclusive o padrão que
      antes sumia, e os 4 botões da linha empilham em telas estreitas (medido a
      320px: quebra em 3 linhas, `scrollWidth == clientWidth`) em vez de estourar
      a largura da página.

- [x] Oito escolhas de tema: escuro (padrão), Café, Pôr do sol, Aurora, Oceano,
      Mata, Claro e Automático. São só variáveis CSS em `html[data-theme]` —
      nenhum seletor novo por componente, custo de render zero — e o glow do
      fundo, o logo, a barra de progresso e a onda do canvas seguem o acento do
      tema (a aurora tem ainda um 3º véu rosa no fundo e gradiente teal→violeta
      no botão primário, via `--acc-btn` para não ganhar especificidade sobre
      `.btn.warn`). O Claro é o único de fundo branco: linhas, enchimentos,
      trilho da barra e barras da onda viram alpha **preto** com os mesmos pesos
      (`--fill-*`, `--edge-*`, `--track`, `--grid`, `--wave-rest`) e os status
      ganham versão escura. O Automático segue o `prefers-color-scheme` do
      Windows — já resolvido no `<head>` antes do 1º paint e ao vivo via
      `matchMedia` quando o sistema troca. Contraste medido (WCAG): menor ratio
      4.60 (Claro, `--ok` sobre `--bg`), todos acima do AA 4.5; acentos claros
      trocam o branco do botão por `--btn-txt` escuro. Escolha em
      `localStorage("vc-tema")`, por swatches com `aria-pressed` (sem `<select>`:
      o popup nativo do Windows ignora `color-scheme`). Medido a 375px: sem
      estouro de página com os 8 swatches.

## Open questions

### 1. Transformers 5.x incompatível — solução implementada

O `coqui-tts` 0.28.0 declara `transformers>=4.57` SEM teto superior. O pip
instala a série 5.x, cuja API de cache entrega `past_key_values=None` no
passo de decode do XTTS-v2, estourando com:

```
AttributeError: 'NoneType' object has no attribute 'get_seq_length'
```

**Fix implementado:**

- Pin explícito em `pyproject.toml`: `transformers>=4.57,<5`
- Função `check_tts_environment()` em `synthesis.py` que diagnostica o
  ambiente antes de carregar o modelo
- Fallback claro na API `/api/status` com `engine_issues` listando problemas
- Aviso na UI web com comando `pip install` copiável
- Script `scripts/check_env.py` para diagnóstico offline

2. **Modelo em CPU:** XTTS-v2 gera em tempo real (~1-3x) mas é pesado. Aceitável
   para uso assíncrono em lote? (Alternativa mais leve: refazer para um TTS não
   clonador de pt-BR, que perderia a clonagem.)
2. **Volume esperado:** narração por lote de roteiros longos em CPU pode levar
   dezenas de minutos. Confirma uso em background/fila?
3. **Acessibilidade da UI:** os 9 campos de formulário já têm `<label for>`
   vinculado (no checkbox de consentimento, `aria-labelledby` reaproveita o texto
   visível), então leitores de tela anunciam cada campo por nome. Falta uma parte
   que o DevTools não acusa: o drop zone de upload é um `<div>` com handler de
   clique e o `<input type=file>` está `hidden`, então **teclado não consegue
   enviar o áudio de referência**. A correção envolve dar foco ao drop zone sem
   disparar o diálogo duas vezes (o handler atual repassa o clique ao input), e
   ficou fora do escopo desta etapa.
