"""Módulo security, validação de fronteira, erros tipados, rate limit.

Princípio (AGENTS.md / spec): todo input de arquivo/caminho do usuário passa
por aqui antes de tocar o domínio. Detecta formato por conteúdo (magic-bytes),
nunca por extensão. Falha fechada: valor não reconhecido vira ValidationError,
e nada é assumido como seguro por omissão.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

__all__ = [
    "AudioFormat",
    "RateLimitExceededError",
    "ReferenceAudio",
    "ValidationError",
    "VoiceRateLimiter",
    "validate_path_out",
    "validate_reference_audio",
    "validate_script",
]


class ValidationError(Exception):
    """Erro de domínio para input inválido na fronteira.

    Quem valida sempre sinaliza com esta exceção, sem retornar None nem
    silenciar o caso.
    """


class RateLimitExceededError(ValidationError):
    """Rate limit por voz excedido (subclasse para catching específico)."""


# ------------------------------------------------------------------ Áudio
class AudioFormat(StrEnum):
    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    OGG = "ogg"
    M4A = "m4a"


# Bytes lidos do início do arquivo para detectar formato.
_HEADER_LEN = 16


def _detect_format(header: bytes) -> AudioFormat | None:
    """Detecta formato de áudio pelos magic-bytes. None se não reconhecido."""
    if len(header) < 12:
        return None
    # WAV: "RIFF" .... "WAVE"
    if header[0:4] == b"RIFF" and header[8:12] == b"WAVE":
        return AudioFormat.WAV
    if header[0:4] == b"fLaC":
        return AudioFormat.FLAC
    if header[0:4] == b"OggS":
        return AudioFormat.OGG
    # M4A/MP4: ...."ftyp"
    if header[4:8] == b"ftyp":
        return AudioFormat.M4A
    # MP3: "ID3" ou frame sync 0xFFEx
    if header[0:3] == b"ID3":
        return AudioFormat.MP3
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return AudioFormat.MP3
    return None


@dataclass(frozen=True)
class ReferenceAudio:
    """Áudio de referência já validado (caminho resolvido + formato real)."""

    path: Path
    format: AudioFormat
    size_bytes: int


_MAX_REFERENCE_BYTES = 50 * 1024 * 1024  # 50MB


def validate_reference_audio(
    path: Path, *, max_bytes: int = _MAX_REFERENCE_BYTES
) -> ReferenceAudio:
    """Valida áudio de referência na fronteira por conteúdo, não por extensão.

    Levanta ValidationError para: inexistente, vazio, diretório, acima do
    limite, ou conteúdo que não é áudio reconhecido.
    """
    resolved = path.expanduser().resolve()

    if not resolved.exists():
        raise ValidationError(f"arquivo de referência não encontrado: {path}")
    if resolved.is_dir():
        raise ValidationError(f"caminho é um diretório, não um arquivo de áudio: {path.name}")

    try:
        size = resolved.stat().st_size
    except OSError as exc:  # permissão etc.
        raise ValidationError(f"não foi possível ler o arquivo: {path.name}") from exc

    if size == 0:
        raise ValidationError(f"arquivo de áudio vazio: {resolved.name}")
    if size > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise ValidationError(
            f"áudio excede o limite de {limit_mb}MB: {resolved.name} ({size} bytes)"
        )

    try:
        with resolved.open("rb") as fh:
            header = fh.read(_HEADER_LEN)
    except OSError as exc:
        raise ValidationError(f"não foi possível ler o arquivo: {resolved.name}") from exc

    fmt = _detect_format(header)
    if fmt is None:
        raise ValidationError(
            f"conteúdo não é um áudio reconhecido: {resolved.name} "
            "(a extensão não é confiável; envie WAV/MP3/FLAC/OGG/M4A válidos)"
        )

    return ReferenceAudio(path=resolved, format=fmt, size_bytes=size)


# ------------------------------------------------------------------ Caminho de saída
def validate_path_out(path: Path | str, *, base: Path) -> Path:
    """Resolve um caminho de saída e garante que permanece dentro de `base`.

    Bloqueia traversal (`..`) e absolutos fora da base. Retorna o Path
    resolvido. Falha fechada com ValidationError.
    """
    base_resolved = base.expanduser().resolve()
    raw = Path(path)

    if not str(path).strip():
        raise ValidationError("caminho de saída vazio")

    candidate = raw.resolve() if raw.is_absolute() else (base_resolved / raw).resolve()

    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValidationError(
            f"caminho de saída fora do diretório permitido: {path}"
        ) from exc

    if candidate == base_resolved:
        raise ValidationError("caminho de saída não pode ser o próprio diretório base")

    return candidate


# ------------------------------------------------------------------ Roteiro
_MAX_SCRIPT_CHARS = 2_000_000  # 2M caracteres, limite contra input gigante


def validate_script(text: str, *, max_chars: int = _MAX_SCRIPT_CHARS) -> str:
    """Valida roteiro de texto. Trata como dado, nunca como template/eval.

    Aceita apenas str e limita tamanho. Roteiros gigantes são rejeitados cedo,
    antes de consumir memória de síntese.
    """
    if not isinstance(text, str):
        raise ValidationError("roteiro deve ser texto (str)")
    if not text.strip():
        raise ValidationError("roteiro vazio")
    if len(text) > max_chars:
        raise ValidationError(
            f"roteiro excede o limite de {max_chars} caracteres ({len(text)})"
        )
    return text


# ------------------------------------------------------------------ Rate limit
class VoiceRateLimiter:
    """Rate limit em janela deslizante por voz. Falha fechada.

    Persistência opcional em disco (`state_path`): num CLI one-shot que reinicia
    a cada execução, um limitador só-em-memória nunca acumularia, virando um
    no-op disfarçado de controle. Com `state_path`, os timestamps sobrevivem
    entre invocações.

    Relógio: por padrão usa `time.monotonic()` (ordenação estável dentro de um
    processo). Ao persistir, os timestamps são gravados como relógio de parede
    (`time.time()`) porque o monotonic não é comparável entre processos.

    Estado corrompido em disco reseta a janela em vez de travar o usuário, mas
    novos eventos ainda são contados.
    """

    def __init__(
        self,
        *,
        max_events: int = 30,
        window_seconds: float = 60.0,
        state_path: Path | None = None,
    ) -> None:
        if max_events < 1:
            raise ValueError("max_events deve ser >= 1")
        self._max_events = max_events
        self._window = window_seconds
        self._state_path = state_path
        self._events: dict[str, list[float]] = self._load()

    def _load(self) -> dict[str, list[float]]:
        if self._state_path is None or not self._state_path.is_file():
            return {}
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}  # corrompido/truncado → reseta a janela, não trava
        if not isinstance(data, dict):
            return {}
        return {
            str(k): [float(t) for t in v if isinstance(t, (int, float))]
            for k, v in data.items()
            if isinstance(v, list)
        }

    def _save(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(
            json.dumps(self._events, ensure_ascii=False), encoding="utf-8"
        )

    def check_and_record(self, voice: str, *, now: float | None = None) -> None:
        """Registra um evento para `voice`. Levanta RateLimitExceeded se estourar."""
        # Relógio de parede quando persistimos (comparável entre processos);
        # monotonic só seria seguro sem state_path, mas unificamos p/ coerência.
        current = time.time() if now is None else now
        cutoff = current - self._window

        stamps = [t for t in self._events.get(voice, []) if t > cutoff]
        if len(stamps) >= self._max_events:
            self._events[voice] = stamps
            self._save()
            raise RateLimitExceededError(
                f"limite de sínteses atingido para a voz '{voice}' "
                f"({self._max_events} em {int(self._window)}s). Tente mais tarde."
            )
        stamps.append(current)
        self._events[voice] = stamps
        self._save()
