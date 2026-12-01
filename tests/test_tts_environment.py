"""Testes do diagnóstico de ambiente do XTTS-v2 (`check_tts_environment`).

Contexto: o `coqui-tts` declara `transformers>=4.57` SEM teto superior. O pip
então instala a série 5.x, cuja API de cache entrega `past_key_values=None` no
passo de decode — e a síntese morre com

    AttributeError: 'NoneType' object has no attribute 'get_seq_length'

Esses testes travam o comportamento: o ambiente incompatível tem que ser
DETECTADO (com instrução de correção), não desmontado no meio do `generate()`.

O diagnóstico lê só os metadados das distributions, então os testes rodam sem
torch e sem baixar o modelo.
"""

from __future__ import annotations

import pytest

from voice_clone import synthesis
from voice_clone.synthesis import check_tts_environment


@pytest.fixture
def fake_versions(monkeypatch: pytest.MonkeyPatch) -> object:
    """Finge as versões instaladas dos pacotes relevantes do motor."""

    def _set(versions: dict[str, str | None]) -> None:
        def fake_version(name: str) -> str:
            value = versions.get(name)
            if value is None:
                raise synthesis.metadata.PackageNotFoundError(name)
            return value

        monkeypatch.setattr(synthesis.metadata, "version", fake_version)

    return _set


class TestFaixaDeTransformers:
    def test_ambiente_saudavel_nao_reporta_problema(self, fake_versions: object) -> None:
        fake_versions(  # type: ignore[operator]
            {"transformers": "4.57.6", "torchcodec": "0.17.0", "six": "1.17.0"}
        )
        assert check_tts_environment() == []

    def test_transformers_5x_e_detectado(self, fake_versions: object) -> None:
        # Este é o bug real: 5.24.1 instalado pelo pip.
        fake_versions(  # type: ignore[operator]
            {"transformers": "5.24.1", "torchcodec": "0.17.0", "six": "1.17.0"}
        )
        problemas = check_tts_environment()
        assert len(problemas) == 1
        msg = problemas[0]
        # Aponta a causa E o remédio (comando copiável).
        assert "transformers" in msg
        assert "5.24.1" in msg
        assert "get_seq_length" in msg
        assert "pip install" in msg
        assert "4.57" in msg

    def test_transformers_5x_qualquer_patch_e_detectado(self, fake_versions: object) -> None:
        for version in ("5.0.0", "5.18.0", "5.24.1", "5.99.0"):
            fake_versions(  # type: ignore[operator]
                {"transformers": version, "torchcodec": "0.17.0", "six": "1.17.0"}
            )
            assert check_tts_environment(), f"transformers {version} deveria ser rejeitado"

    def test_transformers_antigo_e_detectado(self, fake_versions: object) -> None:
        fake_versions(  # type: ignore[operator]
            {"transformers": "4.56.2", "torchcodec": "0.17.0", "six": "1.17.0"}
        )
        problemas = check_tts_environment()
        assert len(problemas) == 1
        assert "antigo" in problemas[0]

    def test_transformers_ausente_e_detectado(self, fake_versions: object) -> None:
        fake_versions(  # type: ignore[operator]
            {"transformers": None, "torchcodec": "0.17.0", "six": "1.17.0"}
        )
        problemas = check_tts_environment()
        assert len(problemas) == 1
        assert "não está instalado" in problemas[0]
        assert "pip install" in problemas[0]

    def test_versao_ilegivel_e_detectada(self, fake_versions: object) -> None:
        fake_versions(  # type: ignore[operator]
            {"transformers": "banana", "torchcodec": "0.17.0", "six": "1.17.0"}
        )
        assert check_tts_environment()


class TestPacotesOcultosDoTTS:
    @pytest.mark.parametrize("pacote", ["torchcodec", "six"])
    def test_pacote_ausente_e_reportado(self, fake_versions: object, pacote: str) -> None:
        # O TTS importa torchcodec e six sem declarar a dependência: sem eles,
        # o import do TTS morre com um erro que não diz nada sobre a causa.
        base: dict[str, str | None] = {
            "transformers": "4.57.6",
            "torchcodec": "0.17.0",
            "six": "1.17.0",
        }
        base[pacote] = None
        fake_versions(base)  # type: ignore[operator]
        problemas = check_tts_environment()
        assert len(problemas) == 1
        assert pacote in problemas[0]
        assert "pip install" in problemas[0]

    def test_varios_problemas_sao_acumulados(self, fake_versions: object) -> None:
        fake_versions(  # type: ignore[operator]
            {"transformers": "5.24.1", "torchcodec": None, "six": None}
        )
        problemas = check_tts_environment()
        assert len(problemas) == 3
        # Todos listados de uma vez: o usuário corrige tudo num comando só.
        assert any("transformers" in p for p in problemas)
        assert any("torchcodec" in p for p in problemas)
        assert any("six" in p for p in problemas)


class TestParseDeVersao:
    @pytest.mark.parametrize(
        ("raw", "esperado"),
        [
            ("4.57.6", (4, 57, 6)),
            ("5.24.1", (5, 24, 1)),
            ("4.57", (4, 57)),
            ("5.0.0rc1", (5, 0, 0)),
            ("4.57.6+cpu", (4, 57, 6)),
            ("1.0", (1, 0)),
        ],
    )
    def test_parse(self, raw: str, esperado: tuple[int, ...]) -> None:
        assert synthesis._parse_version(raw) == esperado

    @pytest.mark.parametrize("raw", ["", "abc", "v1.2"])
    def test_parse_invalido(self, raw: str) -> None:
        assert synthesis._parse_version(raw) is None


class TestFailsFastNaSintese:
    def test_ambiente_incompativel_falha_antes_de_importar_tts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # O ponto central: com `transformers` 5.x, a falha tem que vir ANTES do
        # `generate()`, com instrução — e não como AttributeError lá no fundo.
        def fake_version(name: str) -> str:
            if name == "transformers":
                return "5.24.1"
            return "0.0.1"

        monkeypatch.setattr(synthesis.metadata, "version", fake_version)

        # Garante que o import do TTS não acontece: se happennesse, o teste
        # passaria por acidente e não estaria testando o que diz.
        import sys

        monkeypatch.setitem(sys.modules, "TTS", None)
        monkeypatch.setitem(sys.modules, "TTS.api", None)

        synth = synthesis.XTTSSynthesizer()
        with pytest.raises(RuntimeError) as exc_info:
            synth._ensure_loaded()

        msg = str(exc_info.value)
        assert "transformers" in msg
        assert "5.24.1" in msg
        assert "pip install" in msg
        # A mensagem CITA o get_seq_length (para explicar a causa), mas o erro
        # levantado não pode SER o AttributeError do bug. O que prova que o
        # diagnóstico disparou é o TIPO da exceção (RuntimeError, não
        # AttributeError) e o prefixo da mensagem.
        assert type(exc_info.value) is RuntimeError
        assert msg.startswith("Ambiente do XTTS-v2 incompatível")
