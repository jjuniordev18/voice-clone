"""Fixtures compartilhadas dos testes.

Fornece um factory de WAVs minúsculos reais (via `wave` stdlib) para testar
validação de magic-bytes sem depender do ffmpeg nem do modelo de síntese.
"""

from __future__ import annotations

import io
import wave
from collections.abc import Callable
from pathlib import Path

import pytest


def _build_wav_bytes(*, seconds: float = 0.05, rate: int = 8000) -> bytes:
    """Gera um WAV PCM de duração curta em memória."""
    n_frames = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        # Amplitude baixa (quase silêncio); o conteúdo é irrelevante para o
        # teste de magic-bytes.
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


@pytest.fixture
def make_wav(tmp_path: Path) -> Callable[..., Path]:
    """Factory que grava um WAV real em tmp_path e retorna o Path."""

    def _make(name: str = "ref.wav") -> Path:
        p = tmp_path / name
        p.write_bytes(_build_wav_bytes())
        return p

    return _make
