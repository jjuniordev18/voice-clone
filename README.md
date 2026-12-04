# Voice Clone

Narre roteiros na sua própria voz, no seu PC. Clonagem de voz local e offline
com XTTS-v2 (pt-BR): registre uma voz com consentimento, escreva o roteiro e
ouça o resultado — nada sai da máquina.

> Use apenas vozes com autorização (a sua, ou com permissão expressa de quem
> fala). O app exige consentimento registrado para operar e se recusa a
> narrar sem ele.

## Recursos

- Registro de voz com consentimento obrigatório e rate limit persistente
  (30 sínteses por minuto, por voz).
- Narração em segundo plano com fila, progresso por bloco, pausar/cancelar
  e re-narrar um bloco só.
- Pré-escuta rápida da primeira frase com o tom escolhido.
- Tons de voz (neutro, calmo, animado, dramático…) por pós-processamento
  (rubberband), aplicados só no export final.
- Exportação wav, mp3, SRT e proveniência (JSON com voz, tom, velocidade,
  blocos e data).
- Histórico persistente (sobrevive a reiniciar o servidor), com filtro por
  voz/tom/texto, exclusão e exportação em ZIP.
- Reaproveitamento de síntese: mesmo texto + voz + tom + velocidade copia o
  áudio pronto em vez de sintetizar de novo (medido: 9,3 s → 0,44 s).
- Blindagem contra o "som estranho": o texto chega ao XTTS só com o que ele
  vocaliza com segurança (travessões viram pausa de vírgula; emoji, símbolos
  e zero-width de copy-paste saem), e cada bloco sintetizado é validado — se
  o decoder degenerar em silêncio/ruído, o bloco é re-sintetizado até 3
  vezes com parâmetros de geração mais estáveis antes de falhar com erro
  acionável.
- Oito escolhas de tema, incluindo Claro e Automático (segue o modo do
  Windows).
- Interface web (FastAPI) e linha de comando (Typer).

## Requisitos

- Python 3.12 ou superior.
- FFmpeg no PATH (ou um build compartilhado em `vendor/ffmpeg-shared/bin`,
  como descreve o SPEC.md).
- Cerca de 4 GB de RAM livres: o XTTS-v2 baixa os pesos no primeiro uso.
- CPU resolve. Medido num Ryzen 7 5700G: cerca de 7,75 caracteres por
  segundo de síntese.

## Instalação

```powershell
git clone https://github.com/jjuniordev18/voice-clone.git
cd voice-clone
python -m venv .venv
.venv\Scripts\activate
pip install -e .

# Motor de síntese real (só para narrar de verdade)
pip install -e ".[tts]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torchcodec six
pip install "transformers>=4.57,<5"
```

> **Atenção ao `transformers`:** a série 5.x quebra o XTTS-v2 em CPU. O passo de
> decode entrega `past_key_values=None` e o modelo estoura com
> `AttributeError: 'NoneType' object has no attribute 'get_seq_length'`.
> Mantenha a série 4.x (`>=4.57,<5`), que é o que o `coqui-tts` espera.
> O pin já está na extra `[tts]` do `pyproject.toml`.
```

## Uso

### Interface web

```powershell
python -m uvicorn voice_clone.web:app --host 127.0.0.1 --port 8000
```

Abra <http://127.0.0.1:8000>. Registre a voz com 15 a 30 segundos de fala
clara, escreva o roteiro e clique em **Gerar narração**.

### Linha de comando

```powershell
voice-clone voice add --name minha-voz --audio ref.mp3 --consent
voice-clone narrate --voice minha-voz --script roteiro.txt --out narracoes
```

## Configuração

| Variável | Padrão | O que faz |
| --- | --- | --- |
| `VOICE_CLONE_ENGINE` | `xtts` | `xtts` (motor real) ou `fake` (demo e testes) |
| `VOICE_CLONE_MAX_WORKERS` | `1` | Fila de narrações simultâneas (1 a 4; o XTTS usa todos os núcleos) |
| `VOICE_CLONE_SYNTH_TIMEOUT_S` | `1800` | Timeout de uma síntese, em segundos |
| `VOICE_CLONE_HOST` | `127.0.0.1` | Endereço do servidor web |
| `VOICE_CLONE_PORT` | `8000` | Porta do servidor web |

## API

| Método e rota | Função |
| --- | --- |
| `GET /api/status` | Motor, ffmpeg e vozes registradas |
| `GET/POST /api/voices`, `DELETE /api/voices/{name}` | Listar, registrar e excluir vozes |
| `POST /api/narrate` | Enfileira uma narração (devolve `job_id`) |
| `POST /api/preview` | Pré-escuta curta da primeira frase |
| `GET /api/jobs/{id}` | Estado; `POST .../cancel`, `.../pause`, `.../resume` |
| `GET /api/jobs/{id}/blocks` | Blocos; `POST .../blocks/{n}/regenerate` refaz um só |
| `GET /api/history`, `DELETE /api/history/{id}` | Histórico e exclusão |
| `GET /api/history/export` | ZIP com tudo que está concluído |
| `GET /api/tones`, `GET /api/files/{id}/{kind}` | Tons e arquivos gerados |

## Onde ficam os dados

- `data/vozes/` — perfis, áudios de referência e consentimento. Biométrico:
  não versiona.
- `out/web/` — narrações (wav, mp3, SRT, blocos, metadados). Não versiona.

## Desenvolvimento

```powershell
pytest                      # 267 testes (inclui diagnóstico de ambiente)
ruff check src tests scripts
ruff format --check src tests scripts
mypy
```

O SPEC.md guarda as decisões de projeto e o histórico do que já foi
validado.

## Licença

Código sob licença MIT (ver `LICENSE`). Uso pessoal e não comercial: a voz
clonada e os áudios gerados são responsabilidade de quem narra.
