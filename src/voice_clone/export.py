"""Módulo export, wav/mp3 + SRT + marca de proveniência + prosódia (Task 8/10).

Concatena os blocos narrados, aplica prosódia (velocidade via ffmpeg `atempo`,
pausa entre parágrafos), emite `.wav` e `.mp3`, gera `.srt` com timings reais
do áudio final, e grava uma marca de proveniência (sidecar JSON + tags ID3
no mp3) que deixa explícito que o áudio é sintético, de qual voz, e quando.

Proveniência é exigência da skill security-and-hardening: áudio sintético deve
ser identificável como tal. Recusa exportar sem `voice_name` (falha fechada).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydub import AudioSegment

from voice_clone.narration import BlockResult
from voice_clone.security import ValidationError

__all__ = [
    "TONE_PRESETS",
    "ExportResult",
    "TonePreset",
    "export_narration",
    "format_srt_timestamp",
    "generate_srt",
]

_MILLIS_PER_SECOND = 1000
_MILLIS_PER_MINUTE = 60 * _MILLIS_PER_SECOND
_MILLIS_PER_HOUR = 60 * _MILLIS_PER_MINUTE

# Faixa de velocidade aceita (ffmpeg atempo encadeia p/ cobrir, mas limitamos
# a um intervalo razoável de narração e rejeitamos extremos).
_MIN_SPEED = 0.25
_MAX_SPEED = 4.0

# Faixa de pitch (rubberband). Ratio 1.0 = tom original. ~+/-4 semitons ~= x0.8/1.25.
_MIN_PITCH, _MAX_PITCH = 0.6, 1.6


@dataclass(frozen=True)
class TonePreset:
    """Preset de tom/estilo aplicado na exportação.

    XTTS-v2 não aceita "emoções" como parâmetro, então aproximamos cada estilo
    por (pitch via rubberband) + (multiplicador de velocidade). `label` é o nome
    mostrado na interface; `key` é o valor enviado pela API.
    """

    key: str
    label: str
    pitch: float  # ratio do rubberband (1.0 = original)
    speed: float  # multiplicador combinado com a velocidade do usuário
    description: str


# Presets medidos para soarem naturais em pt-BR. Dramático = mais grave e lento;
# brincadeira = mais agudo e rápido; profissional = neutro e estável.
TONE_PRESETS: dict[str, TonePreset] = {
    p.key: p
    for p in (
        TonePreset("neutro", "Neutro", 1.0, 1.0, "Tom original da voz, sem ajuste"),
        TonePreset("dramatico", "Dramático", 0.87, 0.9, "Mais grave e pausado"),
        TonePreset("profissional", "Profissional", 1.0, 1.05, "Neutro, estável e direto"),
        TonePreset("brincadeira", "Brincadeira", 1.18, 1.12, "Mais agudo e animado"),
        TonePreset("calmo", "Calmo", 0.93, 0.85, "Suave e lento"),
        TonePreset("misterioso", "Misterioso", 0.8, 0.88, "Bem grave e contido"),
    )
}


@dataclass(frozen=True)
class ExportResult:
    """Caminhos dos artefatos exportados para um roteiro."""

    wav_path: Path
    mp3_path: Path
    srt_path: Path
    provenance_path: Path


def format_srt_timestamp(millis: int) -> str:
    """Converte milissegundos para o timestamp SRT `HH:MM:SS,mmm`. Valores negativos viram 0."""
    ms = max(0, millis)
    hours, rem = divmod(ms, _MILLIS_PER_HOUR)
    minutes, rem = divmod(rem, _MILLIS_PER_MINUTE)
    seconds, millis_part = divmod(rem, _MILLIS_PER_SECOND)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis_part:03d}"


def _render_srt(cues: Sequence[tuple[int, int, str]]) -> str:
    """Monta o SRT a partir de cues (start_ms, end_ms, texto)."""
    lines: list[str] = []
    for number, (start, end, text) in enumerate(cues, start=1):
        lines.append(str(number))
        lines.append(f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}")
        lines.append(text)
        lines.append("")  # separador de cue
    return "\n".join(lines)


def generate_srt(blocks: Sequence[BlockResult]) -> str:
    """Gera o SRT com timings cumulativos a partir das durações dos blocos.

    Mantida como API pública e testada. A prosódia usa `_render_srt` diretamente
    com o timeline real do áudio final.
    """
    cues: list[tuple[int, int, str]] = []
    cursor_ms = 0
    for block in blocks:
        cues.append((cursor_ms, cursor_ms + block.duration_ms, block.text))
        cursor_ms += block.duration_ms
    return _render_srt(cues)


def _apply_prosody(
    audio: AudioSegment, speed: float, pitch: float = 1.0
) -> AudioSegment:
    """Aplica velocidade (ffmpeg `atempo`) e tom (ffmpeg `rubberband`) numa passada.

    `atempo` cobre 0.5..2.0 por instância; encadeamos para intervalos maiores.
    `rubberband` muda o tom sem alterar a duração (ratio 1.0 = original).
    Retorna o áudio processado (duração ≈ original / speed).
    """
    if speed == 1.0 and pitch == 1.0:
        return audio

    filters: list[str] = []
    # Tom primeiro (rubberband preserva duração), depois a velocidade.
    if pitch != 1.0:
        filters.append(f"rubberband=pitch={pitch:.6f}")

    # Encadeia filtros atempo (cada um 0.5..2.0) para cobrir a faixa pedida.
    remaining = speed
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    if speed != 1.0:
        filters.append(f"atempo={remaining:.6f}")
    filter_str = ",".join(filters)

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.wav"
        dst = Path(td) / "out.wav"
        audio.export(src, format="wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-filter:a", filter_str, str(dst)],
            check=True,
            capture_output=True,
        )
        return AudioSegment.from_wav(dst)


def _validate_prosody(
    speed: float, paragraph_pause_ms: int, pitch: float = 1.0
) -> None:
    """Valida os parâmetros de prosódia na fronteira (falha fechada)."""
    if not (_MIN_SPEED <= speed <= _MAX_SPEED):
        raise ValidationError(
            f"velocidade fora do intervalo [{_MIN_SPEED}, {_MAX_SPEED}]: {speed}"
        )
    if paragraph_pause_ms < 0:
        raise ValidationError(
            f"pausa entre parágrafos não pode ser negativa: {paragraph_pause_ms}"
        )
    if not (_MIN_PITCH <= pitch <= _MAX_PITCH):
        raise ValidationError(
            f"tom (pitch) fora do intervalo [{_MIN_PITCH}, {_MAX_PITCH}]: {pitch}"
        )


def export_narration(
    blocks: Sequence[BlockResult],
    out_base: Path,
    *,
    voice_name: str,
    speed: float = 1.0,
    paragraph_pause_ms: int = 0,
    tone: str = "neutro",
) -> ExportResult:
    """Concatena blocos, aplica prosódia e emite wav + mp3 + srt + proveniência.

    `speed` muda a fala (ffmpeg atempo, timbre preservado); `paragraph_pause_ms`
    insere silêncio absoluto entre parágrafos, sem após o último. `tone` seleciona
    um preset de tom/estilo (pitch + multiplicador de velocidade) de `TONE_PRESETS`.
    O SRT usa o timeline real do áudio final. Falha fechada se `voice_name` ausente
    ou `tone` desconhecido.
    """
    preset = TONE_PRESETS.get(tone)
    if preset is None:
        raise ValidationError(
            f"tom desconhecido: {tone!r}, use um de {sorted(TONE_PRESETS)}"
        )
    # Velocidade efetiva = velocidade do usuario x multiplicador do preset.
    effective_speed = speed * preset.speed
    _validate_prosody(effective_speed, paragraph_pause_ms, pitch=preset.pitch)
    if not voice_name or not voice_name.strip():
        raise ValidationError(
            "voice_name obrigatório: a proveniência deve registrar de quem é a voz"
        )

    wav_path = out_base.with_suffix(".wav")
    mp3_path = out_base.with_suffix(".mp3")
    srt_path = out_base.with_suffix(".srt")
    prov_path = out_base.with_suffix(".provenance.json")
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    # Processa cada bloco (tom + velocidade) e monta timeline + áudio.
    combined = AudioSegment.empty()
    cues: list[tuple[int, int, str]] = []
    cursor_ms = 0
    for index, block in enumerate(blocks):
        audio = AudioSegment.from_wav(block.audio_path)
        audio = _apply_prosody(audio, effective_speed, pitch=preset.pitch)

        # Pausa absoluta entre parágrafos (não após o último bloco).
        if index > 0 and paragraph_pause_ms > 0:
            silence = AudioSegment.silent(
                duration=paragraph_pause_ms, frame_rate=audio.frame_rate
            )
            combined += silence
            cursor_ms += paragraph_pause_ms

        start = cursor_ms
        end = cursor_ms + len(audio)
        cues.append((start, end, block.text))
        combined += audio
        cursor_ms = end

    timestamp = datetime.now(UTC).isoformat()
    label = "Áudio sintetizado por clonagem de voz, não é gravação de voz real"

    # Proveniência embutida no mp3 via tags ID3 (ffmpeg); wav mantém o sidecar.
    tags = {
        "title": label,
        "comment": (
            f"synthetic=true; voice={voice_name}; tone={preset.key}; "
            f"generated={timestamp}"
        ),
    }
    combined.export(mp3_path, format="mp3", tags=tags)
    combined.export(wav_path, format="wav")

    srt_path.write_text(_render_srt(cues), encoding="utf-8")

    provenance = {
        "voice_name": voice_name,
        "synthetic": True,
        "label": label,
        "timestamp": timestamp,
        "duration_ms": len(combined),
        "block_count": len(blocks),
        "speed": speed,
        "tone": preset.key,
        "tone_pitch": preset.pitch,
        "effective_speed": round(effective_speed, 4),
        "paragraph_pause_ms": paragraph_pause_ms,
        "srt": srt_path.name,
    }
    prov_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return ExportResult(
        wav_path=wav_path,
        mp3_path=mp3_path,
        srt_path=srt_path,
        provenance_path=prov_path,
    )
