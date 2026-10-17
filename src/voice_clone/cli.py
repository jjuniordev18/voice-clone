"""Módulo cli — interface de terminal (Task 9).

Comandos:
- `voice add`   : registra voz exige consentimento explícito
- `narrate`     : narra um roteiro → wav + mp3 + srt + proveniência

Validação na fronteira: todo input passa por security/voice_profile antes de
tocar o domínio. Erros viram exit code != 0 com mensagem legível.

Usa `Annotated` do typer (forma moderna) — evita B008 de `typer.Option` em
defaults e deixa as opções explícitas na assinatura.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from voice_clone.export import TONE_PRESETS, export_narration
from voice_clone.narration import NarrationQueue
from voice_clone.security import ValidationError, VoiceRateLimiter
from voice_clone.synthesis import FakeSynthesizer, Synthesizer, XTTSSynthesizer
from voice_clone.voice_profile import VoiceStore

app = typer.Typer(help="Voice Clone — narra roteiros na sua voz, local e com proveniência.")
voice_app = typer.Typer(help="Gerenciar vozes registradas.")
app.add_typer(voice_app, name="voice")

_DEFAULT_DATA_DIR = Path("data") / "vozes"

NameOpt = Annotated[str, typer.Option("--name", help="Nome único da voz.")]
AudioOpt = Annotated[
    list[Path], typer.Option("--audio", help="Caminho de um ou mais áudios de referência.")
]
ConsentOpt = Annotated[
    bool, typer.Option("--consent", help="Confirma consentimento para usar esta voz.")
]
VoiceOpt = Annotated[str, typer.Option("--voice", help="Nome da voz registrada.")]
ScriptOpt = Annotated[Path, typer.Option("--script", help="Arquivo .md/.txt do roteiro.")]
OutOpt = Annotated[Path, typer.Option("--out", help="Diretório de saída.")]
EngineOpt = Annotated[str, typer.Option("--engine", help="'xtts' (real) ou 'fake' (demo).")]
DataDirOpt = Annotated[Path, typer.Option("--data-dir")]
SpeedOpt = Annotated[
    float,
    typer.Option("--speed", help="Velocidade da fala (0.25 a 4.0; 1.0 = normal)."),
]
PauseOpt = Annotated[
    int,
    typer.Option("--paragraph-pause", help="Pausa (ms) entre parágrafos."),
]
RateLimitOpt = Annotated[
    int,
    typer.Option("--rate-limit", help="Máx. de sínteses por voz na janela (padrão 30/min)."),
]
ToneOpt = Annotated[
    str,
    typer.Option(
        "--tone",
        help="Tom/estilo: neutro, dramatico, profissional, brincadeira, calmo, misterioso.",
    ),
]
BlockSecondsOpt = Annotated[
    int,
    typer.Option(
        "--block-seconds",
        help="Corte por duração (0=por parágrafo; 60/120=~1/2 min por bloco).",
    ),
]


def _get_synthesizer(engine: str) -> Synthesizer:
    """Seleciona o motor de síntese. `fake` = sem ML (testes/demo)."""
    if engine == "fake":
        return FakeSynthesizer()
    if engine == "xtts":
        return XTTSSynthesizer()
    raise ValidationError(f"motor desconhecido: {engine!r} (use 'xtts' ou 'fake')")


@voice_app.command("add")
def voice_add(
    name: NameOpt,
    audio: AudioOpt,
    consent: ConsentOpt = False,
    data_dir: DataDirOpt = _DEFAULT_DATA_DIR,
) -> None:
    """Registra uma voz com consentimento explícito."""
    store = VoiceStore(root=data_dir)
    try:
        profile = store.add_voice(name=name, audios=audio, consent=consent)
    except ValidationError as exc:
        typer.echo(f"Erro: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Voz registrada: {profile.name} (consentimento: {profile.consent_scope})")


@app.command("narrate")
def narrate(
    voice: VoiceOpt,
    script: ScriptOpt,
    out: OutOpt,
    engine: EngineOpt = "xtts",
    speed: SpeedOpt = 1.0,
    paragraph_pause: PauseOpt = 0,
    tone: ToneOpt = "neutro",
    block_seconds: BlockSecondsOpt = 0,
    rate_limit: RateLimitOpt = 30,
    data_dir: DataDirOpt = _DEFAULT_DATA_DIR,
) -> None:
    """Narrá o roteiro na voz registrada → wav + mp3 + srt + proveniência."""
    store = VoiceStore(root=data_dir)
    try:
        # Gate de consentimento no DOMÍNIO — não só na interface.
        profile = store.require_consent(voice)

        # Rate limit ATIVO e PERSISTENTE (critério #6): sem state em disco, um
        # CLI one-shot reiniciaria o contador a cada execução e seria no-op.
        limiter = VoiceRateLimiter(
            max_events=rate_limit, window_seconds=60.0,
            state_path=store.root / ".ratelimit.json",
        )
        limiter.check_and_record(profile.name)

        if not script.is_file():
            raise ValidationError(f"roteiro não encontrado: {script}")
        text = script.read_text(encoding="utf-8")

        # Falha rápida: valida tom e corte ANTES da síntese cara (CPU, minutos).
        if tone not in TONE_PRESETS:
            raise ValidationError(
                f"tom desconhecido: {tone!r} (use um de {sorted(TONE_PRESETS)})"
            )
        if block_seconds < 0 or (0 < block_seconds < 10):
            raise ValidationError(
                "corte por tempo inválido: use 0 (por parágrafo) ou ≥10 segundos"
            )

        synthesizer = _get_synthesizer(engine)
        # Resolve os áudios de referência a partir do perfil persistido.
        ref_paths = tuple(
            store.root / profile.name / fname for fname in profile.reference_audios
        )

        queue = NarrationQueue(out_dir=out / "blocks", synthesizer=synthesizer)
        blocks = queue.narrate(
            script=text,
            voice_name=profile.name,
            reference_audios=ref_paths,
            split_target_seconds=block_seconds,
        )

        base = out / script.stem
        # `export_narration` valida `tone` no domínio (falha fechada p/ tom inválido).
        result = export_narration(
            blocks,
            base,
            voice_name=profile.name,
            speed=speed,
            paragraph_pause_ms=paragraph_pause,
            tone=tone,
        )
    except ValidationError as exc:
        typer.echo(f"Erro: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        # Motor não instalado / falha de carga (XTTS).
        typer.echo(f"Erro: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("Narração concluída:")
    typer.echo(f"  wav: {result.wav_path}")
    typer.echo(f"  mp3: {result.mp3_path}")
    typer.echo(f"  srt: {result.srt_path}")
    typer.echo(f"  proveniência: {result.provenance_path}")


if __name__ == "__main__":
    app()
