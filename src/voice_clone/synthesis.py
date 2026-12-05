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
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydub import AudioSegment

from voice_clone.security import ValidationError

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "CHARS_PER_SECOND",
    "AudioValidationError",
    "FakeSynthesizer",
    "SynthesisTimeoutError",
    "Synthesizer",
    "XTTSSynthesizer",
    "check_tts_environment",
    "format_failure",
    "synth_timeout_seconds",
    "validate_block_audio",
]

# Piso do timeout de UMA chamada de síntese. O default é generoso de propósito:
# no XTTS-v2 real uma frase longa em CPU pode levar minutos, e um limite apertado
# mataria narrações legítimas. O que queremos evitar é o job pendurado pra sempre.
_SYNTH_TIMEOUT_DEFAULT_S = 1800.0

# Taxa de fala medida no motor real (XTTS-v2, voz "minha-voz", pt-BR): 186
# caracteres produziram 23,99 s de áudio ≈ 7,75 chars/s. É a estimativa usada
# para o corte por tempo em narration.py (que reexporta) e para validar se o
# áudio gerado é plausível para o texto pedido (`validate_block_audio`).
CHARS_PER_SECOND = 7.75

# Faixa de `transformers` compatível com o XTTS-v2 do coqui-tts.
#
# O coqui-tts 0.28 foi escrito contra a API de cache da série 4.x. Na série 5.x
# o `generate()` entrega `past_key_values=None` no passo de decode, e o
# `gpt_inference.py` do XTTS estoura com
# "AttributeError: 'NoneType' object has no attribute 'get_seq_length'".
# Como o coqui-tts declara apenas `transformers>=4.57` (sem teto), o pip happily
# instala a 5.x — daí o pin explícito em pyproject.toml E a checagem abaixo.
_TRANSFORMERS_MIN = (4, 57)
_TRANSFORMERS_MAX_EXCLUSIVE = (5, 0)

# `torchcodec` virou obrigatório a partir do torch 2.9 (audio IO do TTS), e o
# `six` é importado pelo `TTS/tts/utils/text/punctuation.py` sem declarar
# dependência. Ambos quebram o import do TTS com um erro que não diz nada
# sobre a causa real.
_TTS_REQUIRED_PACKAGES = ("torchcodec", "six")


class SynthesisTimeoutError(RuntimeError):
    """A síntese excedeu o tempo limite e foi abandonada."""


class AudioValidationError(RuntimeError):
    """O áudio gerado pelo motor não passa na checagem de plausibilidade."""


# Escada anti-alucinação do XTTS-v2 (GPT decoder). O default do XTTS é
# temperature=0.65 / repetition_penalty=1.5: em frases longas e sem fronteira
# de frase (o saneamento converte todo ponto em vírgula), o decoder entra em
# alucinação e o bloco sai como ruído. A 1ª tentativa já usa parâmetros
# conservadores (comunidade XTTS: temperatura 0.2-0.35, penalidade 1.8-2.5);
# se o áudio não passar na validação, a 2ª aperta mais. Terminadas as
# tentativas, falha COM erro explícito (a UI exibe) em vez de misturar o
# áudio ruim no mp3 final em silêncio.
_XTTS_ATTEMPTS: tuple[dict[str, float], ...] = (
    {"temperature": 0.3, "repetition_penalty": 2.0},
    {"temperature": 0.15, "repetition_penalty": 2.5},
)


def validate_block_audio(text: str, audio: AudioSegment) -> None:
    """Levanta `AudioValidationError` se o áudio gerado é implausível para o texto.

    A alucinação do GPT decoder do XTTS tem três formas baratas de detectar:
    texto engolido (áudio muito mais curto do que a taxa medida de fala
    indica), laço de repetição (áudio muito mais longo) e silêncio digital
    (decoder não gerou nada audível). Nenhum limiar pega TODA alucinação -
    ruído na duração exata esperada passa - mas os três pegam as formas mais
    comuns e, combinados com os parâmetros conservadores e o saneamento de
    texto, transformam a falha silenciosa (ruído misturado no mp3, sem erro
    na UI) em erro explícito que a narração reporta.
    """
    expected_s = max(len(text), 1) / CHARS_PER_SECOND
    duration = audio.duration_seconds
    if duration < 0.4 * expected_s:
        raise AudioValidationError(
            f"bloco de {len(text)} caracteres gerou {duration:.1f}s de áudio "
            f"(esperado ~{expected_s:.1f}s): texto provavelmente engolido "
            "pelo decoder do XTTS"
        )
    # Piso absoluto de 3s no teto: texto curto tem áudio curto, mas o XTTS
    # nunca fala "Ok." em menos de ~0,5s e o floor evita falso positivo em
    # blocos de poucos caracteres.
    if duration > max(2.5 * expected_s, 3.0):
        raise AudioValidationError(
            f"bloco de {len(text)} caracteres gerou {duration:.1f}s de áudio "
            f"(esperado ~{expected_s:.1f}s): possível laço de repetição "
            "do decoder do XTTS"
        )
    if audio.rms < audio.max_possible_amplitude * 0.003:  # ~ -50 dBFS
        raise AudioValidationError(
            f"bloco de {len(text)} caracteres gerou áudio praticamente em "
            "silêncio: o decoder do XTTS não produziu fala audível"
        )


def _parse_version(raw: str) -> tuple[int, ...] | None:
    """Extrai a parte numérica de uma versão ('4.57.6' -> (4, 57, 6))."""
    parts: list[int] = []
    for chunk in raw.split("."):
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def check_tts_environment() -> list[str]:
    """Diagnostica a stack do XTTS-v2 e devolve os problemas encontrados.

    Roda ANTES de carregar o modelo, para falhar com uma instrução clara em vez
    de um `AttributeError` no meio do traceback do `transformers`. Cada item da
    lista é uma mensagem pronta para o usuário, com o comando de correção.

    Lista vazia = ambiente pronto. Não importa nada pesado: só lê os metadados
    das distributions instaladas, então é barato o bastante para rodar no
    startup do servidor e em toda narração.
    """
    problems: list[str] = []

    # 1) `transformers` na faixa compatível (4.57 <= v < 5).
    try:
        version = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        problems.append(
            "O pacote 'transformers' não está instalado. "
            'Instale com: pip install "transformers>=4.57,<5"'
        )
    else:
        parsed = _parse_version(version)
        if parsed is None:
            problems.append(
                f"Não consegui ler a versão do 'transformers' (obtida: {version!r}). "
                'Reinstale com: pip install "transformers>=4.57,<5"'
            )
        elif parsed < _TRANSFORMERS_MIN:
            problems.append(
                f"'transformers' {version} é antigo demais (mínimo {_TRANSFORMERS_MIN[0]}."
                f"{_TRANSFORMERS_MIN[1]}). Atualize com: "
                'pip install --upgrade "transformers>=4.57,<5"'
            )
        elif parsed >= _TRANSFORMERS_MAX_EXCLUSIVE:
            problems.append(
                f"'transformers' {version} (série 5.x) é INCOMPATÍVEL com o XTTS-v2 do "
                "coqui-tts: o passo de decode recebe `past_key_values=None` e a "
                "síntese quebra com \"AttributeError: 'NoneType' object has no "
                "attribute 'get_seq_length'\". Corrija com: "
                'pip install "transformers>=4.57,<5"'
            )

    # 2) Pacotes que o TTS importa sem declarar (quebram o import do TTS).
    for package in _TTS_REQUIRED_PACKAGES:
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            problems.append(
                f"O pacote '{package}' não está instalado, mas o XTTS-v2 precisa dele. "
                f"Instale com: pip install {package}"
            )

    return problems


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
        # Motivo do envenenamento (timeout). Detalhe em `_synthesize_attempt`.
        self._poisoned: str | None = None

    def _ensure_loaded(self) -> object:
        """Carrega o modelo XTTS-v2 sob demanda. Falha fechada com instrução."""
        if self._tts is not None:
            return self._tts
        with self._load_lock:
            # Re-checa dentro do lock: outra thread pode ter terminado a carga.
            if self._tts is not None:
                return self._tts
            # Diagnostica a stack ANTES de importar o TTS: um `transformers` 5.x
            # só explode lá no meio do `generate()`, com um traceback que não
            # aponta a causa. Aqui a falha vem com o comando de correção.
            problems = check_tts_environment()
            if problems:
                raise RuntimeError("Ambiente do XTTS-v2 incompatível:\n- " + "\n- ".join(problems))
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
        failures: list[str] = []
        # Uma tentativa por passo da escada: áudio implausível (bloco ruim
        # detectado na validação) desce a temperatura e tenta de novo; erro do
        # motor (exceção do TTS) e timeout passam direto - retry não conserta
        # engine quebrado nem thread abandonada na CPU.
        for attempt in _XTTS_ATTEMPTS:
            try:
                return self._synthesize_attempt(
                    tts,
                    text,
                    reference_audios,
                    temperature=attempt["temperature"],
                    repetition_penalty=attempt["repetition_penalty"],
                )
            except SynthesisTimeoutError:
                raise
            except AudioValidationError as exc:
                failures.append(
                    f"[temperature={attempt['temperature']}, "
                    f"repetition_penalty={attempt['repetition_penalty']}] {exc}"
                )
        raise AudioValidationError(
            f"O XTTS gerou áudio inválido para o bloco de {len(text)} caracteres "
            f"após {len(_XTTS_ATTEMPTS)} tentativas (temperatura decrescente). "
            "Tente re-narrar; se persistir, revise o texto do bloco "
            "(símbolos estranhos e frases muito longas favorecem alucinação). "
            "Detalhes:\n- " + "\n- ".join(failures)
        )

    def _synthesize_attempt(
        self,
        tts: object,
        text: str,
        reference_audios: Sequence[Path],
        *,
        temperature: float,
        repetition_penalty: float,
    ) -> AudioSegment:
        """Uma chamada ao motor, com timeout e validação do áudio resultante."""
        # Gera em um WAV temporário e carrega via pydub (mantém o retorno do
        # protocolo como AudioSegment, pronto para export em `export.py`).
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        # Timeout por thread: `tts_to_file` é uma chamada bloqueante em C que não
        # expõe cancelamento, então a única forma de não deixar um job pendurado
        # pra sempre é esperar com limite e reportar. A thread abandonada NÃO
        # morre (limitação do CPython), por isso o envenenamento abaixo.
        box: dict[str, AudioSegment] = {}
        err: list[BaseException] = []

        def _work() -> None:
            try:
                tts.tts_to_file(  # type: ignore[attr-defined]
                    text=text,
                    speaker_wav=[str(p) for p in reference_audios],
                    language="pt",
                    file_path=str(tmp_path),
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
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
            audio = box["audio"]
            validate_block_audio(text, audio)
            return audio
        finally:
            # No timeout a thread ainda pode estar escrevendo o WAV; no Windows
            # unlink de arquivo em uso falha, então toleramos e deixamos o SO
            # limpar no reboot (o arquivo é temporário e pequeno).
            tmp_path.unlink(missing_ok=True)
