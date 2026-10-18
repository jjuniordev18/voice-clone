"""Testes do módulo security, validação de fronteira (Task 2).

Foco: anti-traversal de caminho e validação de áudio por conteúdo
(magic-bytes), não por extensão. Inclui abuse cases conforme a spec.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from voice_clone.security import (
    AudioFormat,
    RateLimitExceededError,
    ValidationError,
    VoiceRateLimiter,
    validate_path_out,
    validate_reference_audio,
    validate_script,
)


# ---------------------------------------------------------------- validate_path_out
class TestValidatePathOut:
    def test_caminho_relativo_normal_e_retorna_resolvido(self, tmp_path: Path) -> None:
        out = validate_path_out("saida/narracao.wav", base=tmp_path)
        assert out == (tmp_path / "saida" / "narracao.wav").resolve()
        assert out.is_absolute()

    def test_traversal_de_pai_e_bloqueado(self, tmp_path: Path) -> None:
        # Abusa: tentar sair do base com ../
        with pytest.raises(ValidationError):
            validate_path_out("../../etc/passwd", base=tmp_path)

    def test_absoluto_fora_do_base_e_bloqueado(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            validate_path_out("C:/windows/system32/evil.dll", base=tmp_path)

    def test_traversal_intermediario_normalizado_permitido(self, tmp_path: Path) -> None:
        # "a/../b" resolve para "b", ainda dentro da base, e deve ser aceito.
        out = validate_path_out("a/../b.wav", base=tmp_path)
        assert out == (tmp_path / "b.wav").resolve()

    def test_nome_vazio_e_bloqueado(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            validate_path_out("", base=tmp_path)


# ---------------------------------------------------------------- validate_reference_audio
class TestValidateReferenceAudio:
    def test_wav_real_e_aceito(self, make_wav: Callable[..., Path]) -> None:
        ref = validate_reference_audio(make_wav("voz.wav"))
        assert ref.format is AudioFormat.WAV
        assert ref.size_bytes > 0
        assert ref.path.name == "voz.wav"

    def test_extensao_falsa_nao_engana(self, tmp_path: Path) -> None:
        # Abuse: arquivo de TEXTO renomeado para .wav. Conteúdo manda, extensão não.
        fake = tmp_path / "malicioso.wav"
        fake.write_bytes(b"isto nao e audio, e texto pleno\n" * 4)
        with pytest.raises(ValidationError):
            validate_reference_audio(fake)

    def test_tamanho_excedente_e_rejeitado(self, make_wav: Callable[..., Path]) -> None:
        # Limite baixo simulado (não gravar 50MB em teste).
        with pytest.raises(ValidationError):
            validate_reference_audio(make_wav("grande.wav"), max_bytes=10)

    def test_arquivo_inexistente_e_rejeitado(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            validate_reference_audio(tmp_path / "nao_existe.wav")

    def test_arquivo_vazio_e_rejeitado(self, tmp_path: Path) -> None:
        vazio = tmp_path / "vazio.wav"
        vazio.write_bytes(b"")
        with pytest.raises(ValidationError):
            validate_reference_audio(vazio)

    def test_diretorio_e_rejeitado(self, tmp_path: Path) -> None:
        sub = tmp_path / "pasta"
        sub.mkdir()
        with pytest.raises(ValidationError):
            validate_reference_audio(sub)

    def test_flac_detectado_por_conteudo(self, tmp_path: Path) -> None:
        flac = tmp_path / "voz.bin"  # extensão errada de propósito
        flac.write_bytes(b"fLaC" + b"\x00" * 32)
        ref = validate_reference_audio(flac)
        assert ref.format is AudioFormat.FLAC


# ---------------------------------------------------------------- validate_script
class TestValidateScript:
    def test_texto_normal_passa(self) -> None:
        assert validate_script("Olá mundo, narre isto.") == "Olá mundo, narre isto."

    def test_texto_vazio_rejeitado(self) -> None:
        with pytest.raises(ValidationError):
            validate_script("   \n\t  ")

    def test_texto_gigante_rejeitado(self) -> None:
        with pytest.raises(ValidationError):
            validate_script("x" * 100, max_chars=10)

    def test_nao_str_rejeitado(self) -> None:
        with pytest.raises(ValidationError):
            validate_script(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------- VoiceRateLimiter
class TestVoiceRateLimiter:
    def test_dentro_do_limite_passa(self) -> None:
        rl = VoiceRateLimiter(max_events=3, window_seconds=60.0)
        for i in range(3):
            rl.check_and_record("eu", now=100.0 + i)

    def test_estourar_limite_levanta(self) -> None:
        rl = VoiceRateLimiter(max_events=2, window_seconds=60.0)
        rl.check_and_record("eu", now=100.0)
        rl.check_and_record("eu", now=101.0)
        with pytest.raises(RateLimitExceededError):
            rl.check_and_record("eu", now=102.0)

    def test_janela_expira_permite_de_novo(self) -> None:
        rl = VoiceRateLimiter(max_events=1, window_seconds=10.0)
        rl.check_and_record("eu", now=100.0)
        # Fora da janela (>10s depois) → permitido de novo.
        rl.check_and_record("eu", now=111.0)

    def test_vozes_sao_independentes(self) -> None:
        rl = VoiceRateLimiter(max_events=1, window_seconds=60.0)
        rl.check_and_record("voz_a", now=100.0)
        # Outra voz não é afetada pelo limite da primeira.
        rl.check_and_record("voz_b", now=100.0)
        with pytest.raises(RateLimitExceededError):
            rl.check_and_record("voz_a", now=100.0)


# ---------------------------------------------------------------- persistência
class TestVoiceRateLimiterPersistence:
    """Rate limit precisa persistir entre invocações do CLI one-shot.

    Sem isso, um CLI que reinicia a cada execução teria um limitador em memória
    que nunca acumula, virando um no-op disfarçado de controle de segurança.
    """

    def test_persiste_entre_instancias(self, tmp_path: Path) -> None:
        state = tmp_path / "rl.json"
        rl1 = VoiceRateLimiter(max_events=2, window_seconds=60.0, state_path=state)
        rl1.check_and_record("eu", now=100.0)
        rl1.check_and_record("eu", now=101.0)
        # Nova instância com o MESMO state_path deve "lembrar" os 2 eventos.
        rl2 = VoiceRateLimiter(max_events=2, window_seconds=60.0, state_path=state)
        with pytest.raises(RateLimitExceededError):
            rl2.check_and_record("eu", now=102.0)

    def test_sem_state_nao_cria_arquivo(self, tmp_path: Path) -> None:
        rl = VoiceRateLimiter(max_events=1, window_seconds=60.0)
        rl.check_and_record("eu", now=100.0)
        assert list(tmp_path.glob("*.json")) == []

    def test_estado_corrompido_reseta_sem_travar(self, tmp_path: Path) -> None:
        # Arquivo corrompido → reseta a janela (não trava o usuário), mas o
        # CHECK continua falha-fechada para eventos novos.
        state = tmp_path / "rl.json"
        state.write_text("{isso nao e json", encoding="utf-8")
        rl = VoiceRateLimiter(max_events=1, window_seconds=60.0, state_path=state)
        rl.check_and_record("eu", now=100.0)  # não deve levantar

    def test_usa_relogio_de_parede_nao_monotonico(self, tmp_path: Path) -> None:
        # time.monotonic() não é comparável entre processos; ao persistir, o
        # default deve ser time.time() (relógio de parede).
        state = tmp_path / "rl.json"
        rl = VoiceRateLimiter(max_events=5, window_seconds=60.0, state_path=state)
        rl.check_and_record("eu")  # sem now= → usa o default de parede
        data = state.read_text(encoding="utf-8")
        # Epoch atual (2020-2100) e >> qualquer valor de monotonic curto.
        import json as _json

        stamps = _json.loads(data)["eu"]
        assert stamps[0] > 1_500_000_000  # sanity: relógio de parede, não monotonic
