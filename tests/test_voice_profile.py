"""Testes do módulo voice_profile, registro de vozes com consentimento (Task 4).

Regra de domínio central: não existe caminho para sintetizar com uma voz sem
consentimento registrado. O gate fica no domínio, não na CLI: abusar da
interface não burla a regra.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from voice_clone.security import ValidationError
from voice_clone.voice_profile import (
    ConsentRequiredError,
    VoiceProfile,
    VoiceStore,
    validate_voice_name,
)


@pytest.fixture
def store(tmp_path: Path) -> VoiceStore:
    """Store isolado por teste, apontando para tmp_path/data/vozes."""
    return VoiceStore(root=tmp_path / "vozes")


@pytest.fixture
def valid_wav(make_wav: Callable[..., Path]) -> Path:
    return make_wav("ref.wav")


# ---------------------------------------------------------------- validate_voice_name
class TestValidateVoiceName:
    def test_nome_simples_valido(self) -> None:
        assert validate_voice_name("minha-voz") == "minha-voz"

    def test_nome_com_espaco_e_normalizado(self) -> None:
        # Espaços são aceitos mas normalizados para hífen (seguro p/ filesystem).
        assert validate_voice_name("voz da maria") == "voz-da-maria"

    def test_traversal_no_nome_rejeitado(self) -> None:
        with pytest.raises(ValidationError):
            validate_voice_name("../../etc")

    def test_nome_vazio_rejeitado(self) -> None:
        with pytest.raises(ValidationError):
            validate_voice_name("   ")

    def test_nome_com_caracteres_perigosos_rejeitado(self) -> None:
        for bad in ("a\x00b", "voz;rm", "con", "aux", "<script>"):
            with pytest.raises(ValidationError):
                validate_voice_name(bad)


# ---------------------------------------------------------------- add_voice
class TestAddVoice:
    def test_registra_voz_com_consentimento(self, store: VoiceStore, valid_wav: Path) -> None:
        profile = store.add_voice(
            name="eu",
            audios=[valid_wav],
            consent=True,
            consent_scope="narrar meus próprios roteiros",
        )
        assert isinstance(profile, VoiceProfile)
        assert profile.name == "eu"
        assert profile.consent is True
        assert profile.consent_scope == "narrar meus próprios roteiros"
        assert profile.consent_timestamp is not None

    def test_sem_consentimento_recusa(self, store: VoiceStore, valid_wav: Path) -> None:
        with pytest.raises(ValidationError, match="consentimento"):
            store.add_voice(name="eu", audios=[valid_wav], consent=False)

    def test_audio_invalido_recusa(self, store: VoiceStore, tmp_path: Path) -> None:
        fake = tmp_path / "fake.wav"
        fake.write_bytes(b"nao e audio")
        with pytest.raises(ValidationError):
            store.add_voice(name="eu", audios=[fake], consent=True)

    def test_sem_audio_recusa(self, store: VoiceStore) -> None:
        with pytest.raises(ValidationError):
            store.add_voice(name="eu", audios=[], consent=True)


class TestRemoveVoice:
    def test_apaga_perfil_e_amostras(self, store: VoiceStore, valid_wav: Path) -> None:
        store.add_voice(name="eu", audios=[valid_wav], consent=True)

        perfil = store.remove_voice("eu")

        assert perfil.name == "eu"
        assert not (store.root / "eu.json").exists()
        assert not (store.root / "eu").exists()
        assert store.list_voices() == []
        # segunda exclusão falha fechada, não apaga nada de novo
        with pytest.raises(ValidationError, match="não registrada"):
            store.remove_voice("eu")

    def test_traversal_nao_escapa_da_store(self, store: VoiceStore, valid_wav: Path) -> None:
        store.add_voice(name="eu", audios=[valid_wav], consent=True)

        with pytest.raises(ValidationError):
            store.remove_voice("../../etc")

        assert (store.root / "eu.json").is_file()  # a voz de verdade ficou

    def test_estado_interno_sobrevive(self, store: VoiceStore, valid_wav: Path) -> None:
        # `.ratelimit.json` é estado da store, não perfil: apagar a voz não pode
        # zerar o limite, senão apagar/recriar viraria atalho do rate limit.
        store.add_voice(name="eu", audios=[valid_wav], consent=True)
        estado = store.root / ".ratelimit.json"
        estado.write_text("{}", encoding="utf-8")

        store.remove_voice("eu")

        assert estado.is_file()


# ---------------------------------------------------------------- get_voice / consent gate
class TestConsentGate:
    def test_voz_registrada_retorna_perfil(self, store: VoiceStore, valid_wav: Path) -> None:
        store.add_voice(name="eu", audios=[valid_wav], consent=True, consent_scope="uso próprio")
        profile = store.get_voice("eu")
        assert profile.name == "eu"
        assert profile.consent is True

    def test_voz_inexistente_levanta_erro(self, store: VoiceStore) -> None:
        with pytest.raises((KeyError, ValidationError)):
            store.get_voice("nao-existe")

    def test_consentimento_ausente_bloqueia_sintese(
        self, store: VoiceStore, valid_wav: Path
    ) -> None:
        # Simula um perfil corrompido/antigo no DISCO sem consentimento
        # (ex.: editado manualmente). O gate deve bloquear mesmo assim.
        import json

        store.add_voice(name="eu", audios=[valid_wav], consent=True)
        # Reescreve o JSON no disco forçando consent=False.
        p = store.get_voice("eu")
        payload = {
            "name": p.name,
            "consent": False,  # <- estado abusivo no disco
            "consent_scope": p.consent_scope,
            "consent_timestamp": p.consent_timestamp,
            "reference_audios": list(p.reference_audios),
        }
        store._profile_path("eu").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        with pytest.raises(ConsentRequiredError):
            store.require_consent("eu")

    def test_require_consent_voz_inexistente(self, store: VoiceStore) -> None:
        with pytest.raises((ConsentRequiredError, ValidationError)):
            store.require_consent("fantasma")


# ---------------------------------------------------------------- persistência
class TestPersistencia:
    def test_perfil_sobrevive_reload(self, store: VoiceStore, valid_wav: Path) -> None:
        store.add_voice(name="eu", audios=[valid_wav], consent=True, consent_scope="x")
        # Novo store apontando para o mesmo root → deve reler do disco.
        store2 = VoiceStore(root=store.root)
        p = store2.get_voice("eu")
        assert p.name == "eu"
        assert p.consent is True

    def test_list_voices(self, store: VoiceStore, valid_wav: Path) -> None:
        store.add_voice(name="a", audios=[valid_wav], consent=True)
        store.add_voice(name="b", audios=[valid_wav], consent=True)
        names = {v.name for v in store.list_voices()}
        assert names == {"a", "b"}

    def test_list_voices_ignora_json_oculto(self, store: VoiceStore, valid_wav: Path) -> None:
        # Regressão: o store guarda estado interno (ex.: `.ratelimit.json`) no mesmo
        # diretório. O glob("*.json") do pathlib pega ocultos; sem o filtro, o
        # list_voices tentava interpretar esse estado como perfil e quebrava.
        store.add_voice(name="eu", audios=[valid_wav], consent=True)
        (store.root / ".ratelimit.json").write_text('{"eu": [1792254921.55083]}', encoding="utf-8")
        names = {v.name for v in store.list_voices()}
        assert names == {"eu"}
