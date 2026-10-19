"""Módulo voice_profile, registro de vozes com consentimento (Task 4).

Regra de domínio central: não existe caminho para sintetizar com uma voz sem
consentimento registrado. O gate `require_consent` fica no domínio, não na CLI.
Abrir a interface não burla a regra.

Consentimento é persistido com timestamp (ISO 8601 UTC) e escopo do uso
autorizado, alinhado à skill security-and-hardening (dados mínimos, explícitos).
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from voice_clone.security import ValidationError, validate_reference_audio

__all__ = [
    "ConsentRequiredError",
    "VoiceProfile",
    "VoiceStore",
    "validate_voice_name",
]


class ConsentRequiredError(ValidationError):
    """A voz existe, mas não tem consentimento registrado; a síntese fica bloqueada."""


# Nomes reservados pelo Windows (não podem ser nomes de arquivo).
_WINDOWS_RESERVED = (
    frozenset({"con", "aux", "nul", "prn"})
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

# Forma final permitida: começa com dígito/letra, segue letras/números/hífen.
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def validate_voice_name(name: str) -> str:
    """Normaliza e valida o nome de uma voz. Falha fechada com ValidationError.

    Normalização: minúsculas, espaços/underscores → hífen, hífens repetidos
    colapsados. Rejeita traversal, separadores de caminho, bytes nulos,
    caracteres fora de [a-z0-9_-] e nomes reservados do Windows.
    """
    if not isinstance(name, str):
        raise ValidationError("nome de voz deve ser texto")

    normalized = name.strip().lower()
    normalized = re.sub(r"[\s_]+", "-", normalized)
    normalized = re.sub(r"-{2,}", "-", normalized)
    normalized = normalized.strip("-")

    if not normalized:
        raise ValidationError("nome de voz vazio após normalização")
    if normalized in _WINDOWS_RESERVED:
        raise ValidationError(f"nome de voz reservado pelo sistema: {name!r}")
    if not _NAME_RE.match(normalized):
        raise ValidationError(
            f"nome de voz inválido: {name!r} "
            "(use apenas letras, números, hífen ou underscore; sem traversal)"
        )
    return normalized


@dataclass(frozen=True)
class VoiceProfile:
    """Perfil de voz persistido: identidade + consentimento + áudios."""

    name: str
    consent: bool
    consent_scope: str
    consent_timestamp: str  # ISO 8601 UTC
    reference_audios: tuple[str, ...]  # nomes de arquivo dentro do store


class VoiceStore:
    """Armazena perfis de voz em disco com consentimento explícito.

    Layout:
        <root>/<name>.json       -> metadados + consentimento
        <root>/<name>/<arquivos> -> cópias dos áudios de referência
    """

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    # ------------------------------------------------------------ internos
    def _profile_path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def _audio_dir(self, name: str) -> Path:
        return self.root / name

    # ------------------------------------------------------------ API
    def add_voice(
        self,
        *,
        name: str,
        audios: list[Path],
        consent: bool,
        consent_scope: str = "narrar roteiros do próprio dono da voz",
    ) -> VoiceProfile:
        """Registrar uma voz exige consentimento explícito.

        Levanta ValidationError se: consentimento ausente, sem áudios, áudio
        inválido (validado por magic-bytes), ou nome inválido.
        """
        if not consent:
            raise ValidationError(
                "consentimento obrigatório: informe consent=True para registrar a voz. "
                "O app não opera sobre vozes sem consentimento explícito."
            )
        if not audios:
            raise ValidationError("informe pelo menos um áudio de referência")

        norm_name = validate_voice_name(name)

        # Valida todos os áudios por conteúdo antes de copiar qualquer coisa.
        validated = [validate_reference_audio(a) for a in audios]

        # Cópia idempotente dos áudios de referência para dentro do store.
        audio_dir = self._audio_dir(norm_name)
        audio_dir.mkdir(parents=True, exist_ok=True)
        stored_names: list[str] = []
        for ref in validated:
            dest = audio_dir / ref.path.name
            shutil.copy2(ref.path, dest)
            stored_names.append(ref.path.name)

        profile = VoiceProfile(
            name=norm_name,
            consent=True,
            consent_scope=consent_scope,
            consent_timestamp=datetime.now(UTC).isoformat(),
            reference_audios=tuple(stored_names),
        )
        self._write(profile)
        return profile

    def get_voice(self, name: str) -> VoiceProfile:
        """Lê um perfil do disco. Levanta ValidationError se não existir."""
        norm_name = validate_voice_name(name)
        path = self._profile_path(norm_name)
        if not path.is_file():
            raise ValidationError(f"voz não registrada: {name!r}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return VoiceProfile(**data)

    def require_consent(self, name: str) -> VoiceProfile:
        """Gate de consentimento no domínio. Bloqueia síntese sem consentimento.

        É a única porta para o motor de síntese: quem não passa por aqui não
        sintetiza. Falha fechada.
        """
        profile = self.get_voice(name)
        if not profile.consent:
            raise ConsentRequiredError(
                f"voz '{name}' não tem consentimento registrado, síntese bloqueada"
            )
        return profile

    def list_voices(self) -> list[VoiceProfile]:
        """Lista todos os perfis registrados.

        Ignora arquivos ocultos (prefixo `.`): o store também guarda estado
        interno (ex.: `.ratelimit.json`) que não é perfil. Como `validate_voice_name`
        exige que nomes comecem com `[a-z0-9]`, nenhum perfil legítimo é oculto.
        """
        if not self.root.is_dir():
            return []
        profiles: list[VoiceProfile] = []
        for json_path in sorted(self.root.glob("*.json")):
            if json_path.name.startswith("."):
                continue  # estado interno, não perfil
            data = json.loads(json_path.read_text(encoding="utf-8"))
            profiles.append(VoiceProfile(**data))
        return profiles

    def remove_voice(self, name: str) -> VoiceProfile:
        """Apaga a voz (perfil + amostras) e devolve o que era.

        Falha fechada: o nome passa pela mesma validação das outras portas e os
        dois alvos são conferidos contra `root` antes de apagar, porque `rmtree`
        em caminho errado não tem volta. O `.ratelimit.json` fica intacto de
        propósito: apagar e recriar a voz não pode zerar o limite dela.
        """
        profile = self.get_voice(name)  # valida o nome e levanta se não existe
        audio_dir = self._audio_dir(profile.name)
        profile_path = self._profile_path(profile.name)

        root = self.root.resolve()
        for alvo in (audio_dir, profile_path):
            resolvido = alvo.resolve()
            if root != resolvido and root not in resolvido.parents:
                raise ValidationError(f"recusa: {alvo.name} está fora da área de vozes")

        if audio_dir.is_dir():
            shutil.rmtree(audio_dir, ignore_errors=True)
        profile_path.unlink(missing_ok=True)
        return profile

    def _write(self, profile: VoiceProfile) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = asdict(profile)
        payload["reference_audios"] = list(profile.reference_audios)
        self._profile_path(profile.name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
