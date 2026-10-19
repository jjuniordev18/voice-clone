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
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydub import AudioSegment

from voice_clone.security import ValidationError

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "FakeSynthesizer",
    "SynthesisTimeoutError",
    "Synthesizer",
    "XTTSSynthesizer",
    "format_failure",
    "synth_timeout_seconds",
]

# Piso do timeout de UMA chamada de síntese. O default é generoso de propósito:
# no XTTS-v2 real uma frase longa em CPU pode levar minutos, e um limite apertado
# mataria narrações legítimas. O que queremos evitar é o job pendurado pra sempre.
_SYNTH_TIMEOUT_DEFAULT_S = 1800.0


class SynthesisTimeoutError(RuntimeError):
    """A síntese excedeu o tempo limite e foi abandonada."""


def synth_timeout_seconds() -> float:
    """Timeout de uma chamada de síntese, em segundos (env sobreponível).

    `VOICE_CLONE_SYNTH_TIMEOUT_S` permite apertar/afrouxar sem reinstall. Valor
    não numérico ou <= 0 cai no default, então um typo não derruba o app.
    """
    raw = os.environ.get("VOICE_CLONE_SYNTH_TIMEOUT_S", "")
    try:
        value = float(raw) if raw.strip() else _SYNTH_TIMEOUT_DEFAULT_S
    except ValueError:
        return _SYNTH_TIMEOUT_DEFAULT_S
    return value if value > 0 else _SYNTH_TIMEOUT_DEFAULT_S


def format_failure(exc: BaseException, *, limit: int = 6) -> str:
    """Monta a mensagem de erro com o tail do traceback do que falhou.

    Sem isso uma falha de síntese vira só "falha inesperada: <Tipo>", e o
    usuário não tem como diagnosticar. Devolvemos tipo + mensagem + as últimas
    `limit` linhas do traceback, que é onde costuma estar a causa real.
    """
    header = f"{type(exc).__name__}: {exc}"
    frames = traceback.format_exception(type(exc), exc, exc.__traceback__)
    # A primeira linha é o header do traceback; pegamos o miolo e cortamos o rabi-
    # cho: em erro de TTS o que interessa é o fundo da pilha, não as chamadas de
    # infraestrutura do FastAPI.
    body = [ln for ln in "".join(frames).splitlines() if ln.strip()]
    tail = body[-limit:] if len(body) > limit else body
    if not tail:
        return header
    return header + "\n" + "\n".join(tail)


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
        # Motivo do envenenamento (timeout). Detalhe em `_synthesize_timed`.
        self._poisoned: str | None = None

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

    @property
    def poisoned(self) -> str | None:
        """Motivo do envenenamento, se uma síntese estourou o timeout.

        `None` = motor saudável. Uma síntese abandonada continua ocupando a CPU
        (Python não mata thread), então recusamos trabalho novo em vez de
        acumular threads zumbis numa máquina de 32 GB.
        """
        return self._poisoned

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
        if self._poisoned is not None:
            # Recusa em vez de empilhar: a thread anterior ainda está na CPU.
            raise SynthesisTimeoutError(
                "O motor ficou ocupado demais e foi suspenso por segurança "
                f"(última causa: {self._poisoned}). Reinicie o servidor para "
                "liberar a CPU e voltar a narrar."
            )
        tts = self._ensure_loaded()
        # Gera em um WAV temporário e carrega via pydub (mantém o retorno do
        # protocolo como AudioSegment, pronto para export em `export.py`).
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        # Timeout por thread: `tts_to_file` é uma chamada bloqueante em C que não
        # expõe cancelamento, então a única forma de não deixar um job pendurado
        # pra sempre é esperar com limite e reportar. A thread abandonada NÃO
        # morre (limitação do CPython), por isso o envenenamento acima.
        box: dict[str, AudioSegment] = {}
        err: list[BaseException] = []

        def _work() -> None:
            try:
                tts.tts_to_file(  # type: ignore[attr-defined]
                    text=text,
                    speaker_wav=[str(p) for p in reference_audios],
                    language="pt",
                    file_path=str(tmp_path),
                )
                box["audio"] = AudioSegment.from_wav(tmp_path)
            except BaseException as exc:  # repassado à thread pai via `err`
                err.append(exc)

        timeout = synth_timeout_seconds()
        worker = threading.Thread(target=_work, name="xtts-synth", daemon=True)
        worker.start()
        worker.join(timeout)

        try:
            if worker.is_alive():
                self._poisoned = f"síntese de {len(text)} chars sem terminar em {timeout:.0f}s"
                raise SynthesisTimeoutError(
                    f"A síntese de {len(text)} caracteres não terminou em "
                    f"{timeout:.0f}s e foi abandonada. O motor foi suspenso para "
                    "não acumular trabalho; reinicie o servidor para liberar a CPU. "
                    f"Aumente VOICE_CLONE_SYNTH_TIMEOUT_S se o texto for legítimo "
                    f"e lento (atual: {timeout:.0f}s)."
                )
            if err:
                raise err[0]
            return box["audio"]
        finally:
            # No timeout a thread ainda pode estar escrevendo o WAV; no Windows
            # unlink de arquivo em uso falha, então toleramos e deixamos o SO
            # limpar no reboot (o arquivo é temporário e pequeno).
            tmp_path.unlink(missing_ok=True)
