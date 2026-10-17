"""Voice Clone — narração de roteiros com clonagem de voz local.

Módulos (ordem de dependência, ver tasks/plan.md):
    security      -> validação de fronteira, rate limit, erros tipados
    voice_profile -> registro de vozes com consentimento
    synthesis     -> protocolo Synthesizer + adaptadores (XTTS-v2, fake)
    narration     -> fila de narração com retomada
    export        -> wav/mp3 + SRT + marca de proveniência
    cli           -> interface de terminal
"""

from __future__ import annotations

__version__ = "0.1.0"
