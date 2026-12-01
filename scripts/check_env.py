"""Diagnostica a stack do XTTS-v2 e diz o que fazer se algo estiver errado.

Uso:
    python scripts/check_env.py

Sai com código 0 se o ambiente estiver pronto para narrar, 1 se houver
problema. Não baixa modelo nem carrega torch: só lê os metadados das
packages instaladas (e a presença do ffmpeg).
"""

from __future__ import annotations

import shutil
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_clone.synthesis import check_tts_environment

# Pacotes que o XTTS-v2 usa e que o coqui-tts não declara direito.
_INTERESTING = ("coqui-tts", "transformers", "torch", "torchaudio", "torchcodec", "six")


def _versao(pacote: str) -> str:
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return "(não instalado)"


def main() -> int:
    print("=== Diagnóstico do ambiente Voice Clone ===\n")

    print("Versões instaladas:")
    for pacote in _INTERESTING:
        print(f"  {pacote:<14} {_versao(pacote)}")

    ffmpeg = shutil.which("ffmpeg")
    print(f"  {'ffmpeg':<14} {ffmpeg or '(NÃO ENCONTRADO no PATH)'}")

    print("\nVerificando compatibilidade do XTTS-v2...")
    problemas = check_tts_environment()

    if not problemas:
        print("\n[OK] Ambiente pronto para narrar com o XTTS-v2 real.")
        if ffmpeg is None:
            print(
                "[AVISO] ffmpeg não está no PATH: a exportação para MP3 vai falhar.\n"
                "        O build compartilhado em vendor/ffmpeg-shared/bin é adicionado\n"
                "        automaticamente pelo app, mas confirme que existe."
            )
        return 0

    print("\n[FALHA] O ambiente não suporta o XTTS-v2:\n")
    for problema in problemas:
        print(f"  - {problema}")
    print("\nRode os comandos acima para corrigir e tente de novo.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
