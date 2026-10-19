"""Testes do módulo synthesis, protocolo Synthesizer + FakeSynthesizer (Task 5).

O FakeSynthesizer é determinístico e sem ML: duração proporcional ao texto.
É ele que permite testar narration/export em milissegundos, sem CPU de modelo.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from pydub import AudioSegment

from voice_clone.security import ValidationError
from voice_clone.synthesis import (
    FakeSynthesizer,
    SynthesisTimeoutError,
    Synthesizer,
    XTTSSynthesizer,
    format_failure,
    synth_timeout_seconds,
)


def _synth(synth: FakeSynthesizer, text: str) -> AudioSegment:
    return synth.synthesize(text, voice_name="eu", reference_audios=[])


class TestFakeSynthesizer:
    def test_retorna_audiosegment(self) -> None:
        seg = _synth(FakeSynthesizer(), "Olá, narre isto.")
        assert isinstance(seg, AudioSegment)
        assert seg.duration_seconds > 0

    def test_eh_contrato_protocolo(self) -> None:
        # runtime_checkable: FakeSynthesizer satisfaz o Protocol Synthesizer.
        assert isinstance(FakeSynthesizer(), Synthesizer)

    def test_deterministico(self) -> None:
        synth = FakeSynthesizer()
        a = _synth(synth, "mesmo texto de entrada")
        b = _synth(synth, "mesmo texto de entrada")
        assert len(a) == len(b)  # duração em ms idêntica

    def test_duracao_proporcional_e_exata(self) -> None:
        synth = FakeSynthesizer(ms_per_char=50)
        longo = _synth(synth, "abcdef")  # 6 chars
        assert len(longo) == 6 * 50  # 300ms, determinístico p/ testar SRT

    def test_texto_maior_daudio_maior(self) -> None:
        synth = FakeSynthesizer()
        assert len(_synth(synth, "abcdef")) > len(_synth(synth, "abc"))

    def test_concatenacao_soma_duracao(self) -> None:
        # narration vai concatenar blocos, então a soma deve ser exata.
        synth = FakeSynthesizer()
        a = _synth(synth, "ab")
        b = _synth(synth, "cd")
        assert len(a + b) == len(a) + len(b)

    def test_texto_vazio_gera_audio_zero(self) -> None:
        # O fake é um double: validação é papel da camada de domínio (narration).
        seg = _synth(FakeSynthesizer(), "")
        assert len(seg) == 0


class TestValidacaoNoDominio:
    def test_narration_deve_validar_texto_antes(self) -> None:
        # Garante que o gate de validação de roteiro existe e rejeita vazio.
        with pytest.raises(ValidationError):
            from voice_clone.security import validate_script

            validate_script("   ")


# ---------------------------------------------------------------- XTTSSynthesizer
class TestXTTSSynthesizer:
    def test_importacao_e_instanciacao_nao_carregam_modelo(self) -> None:
        # O adaptador usa import LAZY: instanciar não deve puxar torch nem o
        # modelo. Só o .synthesize() que carrega (ou falha).
        synth = XTTSSynthesizer()
        assert isinstance(synth, Synthesizer)

    def test_sem_audio_referencia_erro_claro(self) -> None:
        # Antes de tocar no motor, exige referência: falha barata e clara.
        synth = XTTSSynthesizer()
        with pytest.raises(ValidationError, match="refer"):
            synth.synthesize("olá", voice_name="eu", reference_audios=[])

    def test_motor_ausente_erro_com_instrucao(
        self, make_wav: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Força o ramo "TTS não instalado": marca `TTS` (e `TTS.api`) como
        # ausente no sys.modules, de modo que o import lazy de `_ensure_loaded`
        # levante ImportError, que o adaptador converte num RuntimeError com
        # mensagem de instalação clara, NUNCA um ImportError cru. Assim o teste
        # não depende de o motor estar (ou não) instalado no ambiente.
        import sys

        monkeypatch.setitem(sys.modules, "TTS", None)
        monkeypatch.setitem(sys.modules, "TTS.api", None)

        synth = XTTSSynthesizer()
        ref = make_wav("ref.wav")
        with pytest.raises(RuntimeError) as exc_info:
            synth.synthesize("olá", voice_name="eu", reference_audios=[ref])
        msg = str(exc_info.value).lower()
        # A mensagem deve apontar a causa e o remédio.
        assert "instal" in msg or "torch" in msg


# ------------------------------------------------------------ timeout
class _Travado:
    """Dup que simula um TTS que nunca termina (o pesadelo do job pendurado)."""

    def __init__(self) -> None:
        self.chamou = threading.Event()

    def tts_to_file(self, **_: object) -> None:
        self.chamou.set()
        threading.Event().wait(30)  # bloqueia bem mais que o timeout do teste


def _synth_travado(synth: XTTSSynthesizer) -> _Travado:
    """Instala o dup como se fosse o modelo já carregado (sem tocar no torch)."""
    travado = _Travado()
    synth._tts = travado
    return travado


class TestTimeoutDeSintese:
    def _synth_com_timeout(
        self, monkeypatch: pytest.MonkeyPatch, timeout: float
    ) -> XTTSSynthesizer:
        monkeypatch.setenv("VOICE_CLONE_SYNTH_TIMEOUT_S", str(timeout))
        return XTTSSynthesizer()

    def test_timeout_default_e_generoso(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Uma frase em CPU pode levar minutos: um limite apertado mataria
        # narrações legítimas. O default é 30 min.
        monkeypatch.delenv("VOICE_CLONE_SYNTH_TIMEOUT_S", raising=False)
        assert synth_timeout_seconds() == 1800.0

    def test_env_sobrepoe_o_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VOICE_CLONE_SYNTH_TIMEOUT_S", "42")
        assert synth_timeout_seconds() == 42.0

    def test_valor_invalido_cai_no_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Um typo no env não pode derrubar o app.
        monkeypatch.setenv("VOICE_CLONE_SYNTH_TIMEOUT_S", "abc")
        assert synth_timeout_seconds() == 1800.0

    def test_valor_negativo_cai_no_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VOICE_CLONE_SYNTH_TIMEOUT_S", "-5")
        assert synth_timeout_seconds() == 1800.0

    def test_sintese_travada_levanta_timeout(
        self,
        make_wav: Callable[..., Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # O caso real: o TTS trava e, sem timeout, o job ficaria pendurado pra
        # sempre com a barra girando. Com timeout, falha rápido e explicativo.
        synth = self._synth_com_timeout(monkeypatch, 0.3)
        _synth_travado(synth)
        ref = make_wav("ref.wav")

        with pytest.raises(SynthesisTimeoutError) as exc_info:
            synth.synthesize("olá" * 50, voice_name="eu", reference_audios=[ref])

        msg = str(exc_info.value)
        assert "VOICE_CLONE_SYNTH_TIMEOUT_S" in msg  # aponta o remédio
        assert "reinicie" in msg.lower()

    def test_timeout_envenena_o_motor(
        self,
        make_wav: Callable[..., Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Python não mata thread: a síntese abandonada continua na CPU. Sem
        # envenenar, cada nova chamada vazaria mais uma thread e a máquina de
        # 32GB acumularia trabalho zumbi. Recusar é o único remédio honesto.
        synth = self._synth_com_timeout(monkeypatch, 0.3)
        _synth_travado(synth)
        ref = make_wav("ref.wav")

        with pytest.raises(SynthesisTimeoutError):
            synth.synthesize("olá", voice_name="eu", reference_audios=[ref])

        assert synth.poisoned is not None

    def test_motor_envenenado_recusa_novo_trabalho(
        self,
        make_wav: Callable[..., Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        synth = self._synth_com_timeout(monkeypatch, 0.3)
        _synth_travado(synth)
        ref = make_wav("ref.wav")

        with pytest.raises(SynthesisTimeoutError):
            synth.synthesize("olá", voice_name="eu", reference_audios=[ref])

        # 2ª chamada falha ANTES de tocar no modelo (não empilha thread nova).
        with pytest.raises(SynthesisTimeoutError, match="suspenso"):
            synth.synthesize("olá de novo", voice_name="eu", reference_audios=[ref])

    def test_motor_saudavel_nao_esta_envenenado(self) -> None:
        assert XTTSSynthesizer().poisoned is None

    def test_sintese_ok_nao_envenena(
        self,
        make_wav: Callable[..., Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Um motor que responde dentro do prazo segue saudável.
        from pydub.generators import Sine

        class _Rapido:
            def tts_to_file(self, *, file_path: str, **_: object) -> None:
                Sine(440).to_audio_segment(duration=100).export(file_path, format="wav")

        synth = self._synth_com_timeout(monkeypatch, 10.0)
        synth._tts = _Rapido()
        ref = make_wav("ref.wav")

        seg = synth.synthesize("olá", voice_name="eu", reference_audios=[ref])
        assert isinstance(seg, AudioSegment)
        assert synth.poisoned is None


# ------------------------------------------------------------ format_failure
class TestFormatFailure:
    def test_inclui_tipo_e_mensagem(self) -> None:
        try:
            raise ValueError("deu ruim no modelo")
        except ValueError as exc:
            msg = format_failure(exc)
        assert "ValueError" in msg
        assert "deu ruim no modelo" in msg

    def test_inclui_tail_do_traceback(self) -> None:
        # Sem o traceback o usuário só vê "falha inesperada" e não tem como
        # diagnosticar uma queda de torch/FFmpeg.
        def fundo() -> None:
            raise RuntimeError("c10.dll ACCESS_VIOLATION")

        try:
            fundo()
        except RuntimeError as exc:
            msg = format_failure(exc)
        assert "fundo" in msg  # a frame onde quebrou aparece
        assert "Traceback" in msg or "File" in msg

    def test_limita_o_rabo_do_traceback(self) -> None:
        # Pilha funda não deve virar muralha no toast de erro.
        def nivel(n: int) -> None:
            if n <= 0:
                raise ValueError("fim da pilha")
            nivel(n - 1)

        try:
            nivel(40)
        except ValueError as exc:
            msg = format_failure(exc, limit=3)
        assert len(msg.splitlines()) <= 5

    def test_excecao_sem_traceback_nao_quebra(self) -> None:
        exc = ValueError("criada sem traceback")
        msg = format_failure(exc)
        assert "ValueError" in msg

    def test_excecao_vazia_devolve_só_o_header(self) -> None:
        exc = ValueError("")
        assert format_failure(exc).startswith("ValueError")
