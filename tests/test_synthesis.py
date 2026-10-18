"""Testes do módulo synthesis, protocolo Synthesizer + FakeSynthesizer (Task 5).

O FakeSynthesizer é determinístico e sem ML: duração proporcional ao texto.
É ele que permite testar narration/export em milissegundos, sem CPU de modelo.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from pydub import AudioSegment

from voice_clone.security import ValidationError
from voice_clone.synthesis import FakeSynthesizer, Synthesizer, XTTSSynthesizer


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
