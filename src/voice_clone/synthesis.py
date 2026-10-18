"""Módulo synthesis, protocolo Synthesizer + adaptadores (Task 5/6).

O motor fica atrás do Protocol `Synthesizer`. Isso permite:
- mockar nos testes (FakeSynthesizer, sem ML) → TDD rápido em CPU/CI
- trocar o motor (XTTS-v2) sem reescrever narration/export

`FakeSynthesizer` é determinístico: duração proporcional ao texto, para que
timestamps de SRT sejam previsíveis nos testes.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydub import AudioSegment

from voice_clone.security import ValidationError

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = ["FakeSynthesizer", "Synthesizer", "XTTSSynthesizer"]


@runtime_checkable
class Synthesizer(Protocol):
    """Contrato que todo motor de síntese implementa.

    Recebe texto + identidade da voz + caminhos dos áudios de referência já
    validados; retorna um AudioSegment pronto (em memória, não gravado).
    """

    def synthesize(
        self,
        text: str,
        *,
        voice_name: str,
        reference_audios: Sequence[Path],
    ) -> AudioSegment: ...


class FakeSynthesizer:
    """Motor determinístico sem ML: gera silêncio proporcional ao texto.

    Desbloqueia TDD de narration/export sem carregar modelo nem CPU. A duração
    é função determinística do comprimento do texto (ms_per_char), para que o
    SRT gerado seja verificável nos testes.
    """

    def __init__(self, *, ms_per_char: int = 50, frame_rate: int = 22050) -> None:
        self.ms_per_char = ms_per_char
        self.frame_rate = frame_rate

    def synthesize(
        self,
        text: str,
        *,
        voice_name: str,
        reference_audios: Sequence[Path],
    ) -> AudioSegment:
        # Não valida texto: validação é papel da camada de domínio (narration).
        # Este é um double de teste e só precisa ser determinístico e rápido.
        duration_ms = len(text) * self.ms_per_char
        return AudioSegment.silent(duration=duration_ms, frame_rate=self.frame_rate)


def _ensure_vendored_ffmpeg_on_path() -> None:
    """Antecipa o build de FFmpeg compartilhado vendored ao PATH do processo.

    O `torchcodec` carrega as DLLs compartilhadas do FFmpeg (`avcodec`,
    `avformat`, ...) via ctypes. No Windows, quando um DLL é carregado pelo
    caminho completo, suas dependências não são procuradas na pasta do próprio
    DLL por padrão: só em System32, diretório do app e PATH. Um build estático
    (ex.: `ffmpeg.exe` isolado) não expõe essas bibliotecas, então o torchcodec
    falha com "Could not find module ... (or one of its dependencies)".

    Este projeto vendor um build compartilhado em `vendor/ffmpeg-shared/bin`
    (relativo à raiz do pacote). Se existir, ela é antecipada ao PATH antes de
    o torchcodec carregar o FFmpeg, de forma idempotente e sem sobrescrever
    o resto do PATH. Se não existir, não faz nada: deixa o torchcodec usar
    qualquer FFmpeg compartilhado já no PATH do usuário (comportamento upstream).

    Chamada sob demanda por `XTTSSynthesizer._ensure_loaded`, sem efeito em
    import, então `FakeSynthesizer` e os testes não são afetados.
    """
    # synthesis.py vive em <raiz>/src/voice_clone/; a raiz é dois níveis acima.
    bin_dir = Path(__file__).resolve().parents[2] / "vendor" / "ffmpeg-shared" / "bin"
    if not bin_dir.is_dir():
        return
    needle = str(bin_dir)
    if needle in os.environ.get("PATH", "").split(os.pathsep):
        return  # já presente (idempotente)
    os.environ["PATH"] = needle + os.pathsep + os.environ.get("PATH", "")


class XTTSSynthesizer:
    """Adaptador XTTS-v2 via fork mantido `coqui-tts` (Task 6).

    Import lazy do pacote `TTS`: instanciar não puxa torch nem o modelo; só
    `.synthesize()` carrega (ou falha com instrução de instalação clara). Isso
    mantém o módulo importável e os testes rápidos mesmo sem a extra `[tts]`.

    É fiel à spec: XTTS-v2, pt-BR, clonagem zero-shot. Fica atrás do Protocol
    `Synthesizer`, então trocar o motor não afeta narration/export.
    """

    def __init__(self, *, model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"):
        self._model_name = model_name
        self._tts: object | None = None  # cache do modelo carregado (lazy)
        # A carga do modelo (~2-4GB) não é barata nem idempotente: duas threads
        # (ex.: warmup do lifespan + primeiro narrate) poderiam carregar em
        # duplicidade. O lock protege o check-then-load; o dobro do check
        # evita contention.
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> object:
        """Carrega o modelo XTTS-v2 sob demanda. Falha fechada com instrução."""
        if self._tts is not None:
            return self._tts
        with self._load_lock:
            # Re-checa dentro do lock: outra thread pode ter terminado a carga.
            if self._tts is not None:
                return self._tts
            # Antecipa o FFmpeg vendored ao PATH (Windows) antes de importar TTS,
            # que puxa o torchcodec.
            _ensure_vendored_ffmpeg_on_path()
            try:
                from TTS.api import TTS  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "Motor de síntese não instalado. Instale a extra pesada com: "
                    'pip install -e ".[tts]"  (baixa torch + coqui-tts, ~2GB). '
                    "Enquanto isso, use FakeSynthesizer para testes."
                ) from exc
            try:
                self._tts = TTS(self._model_name)
            except Exception as exc:  # motor pode falhar ao baixar/carregar
                raise RuntimeError(
                    f"Falha ao carregar o modelo XTTS-v2 ({self._model_name}): {exc}. "
                    "Verifique conexão (download ~2GB na 1ª execução) e espaço em disco."
                ) from exc
            return self._tts

    @property
    def loaded(self) -> bool:
        """True se o modelo já está carregado (para a UI mostrar status)."""
        return self._tts is not None

    def warmup(self) -> None:
        """Pré-carrega o modelo sob demanda (ex.: UI pode chamar ao iniciar)."""
        self._ensure_loaded()

    def synthesize(
        self,
        text: str,
        *,
        voice_name: str,
        reference_audios: Sequence[Path],
    ) -> AudioSegment:
        if not reference_audios:
            raise ValidationError(
                "XTTS-v2 precisa de pelo menos um áudio de referência para clonar a voz"
            )
        tts = self._ensure_loaded()
        # Gera em um WAV temporário e carrega via pydub (mantém o retorno do
        # protocolo como AudioSegment, pronto para export em `export.py`).
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tts.tts_to_file(  # type: ignore[attr-defined]
                text=text,
                speaker_wav=[str(p) for p in reference_audios],
                language="pt",
                file_path=str(tmp_path),
            )
            return AudioSegment.from_wav(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
