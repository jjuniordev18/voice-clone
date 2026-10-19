"""Diagnóstico do limiar do bench_silence: mede a distribuição real de nível.

O bench inicial reportou 0,00s de silêncio em 15,87s — suspeito. Este script
imprime percentis de RMS em dBFS por janela de 30 ms, pra calibrar o limiar com
o piso de ruído REAL do arquivo em vez de chutar -45 dBFS.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

DEFAULT_REF = Path("data/vozes/minha-voz/WhatsApp Audio 2026-10-17 at 12.40.10.mp4")


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REF
    if not path.is_file():
        print(f"arquivo não encontrado: {path}")
        return 1

    from pydub import AudioSegment

    from voice_clone.synthesis import _ensure_vendored_ffmpeg_on_path

    _ensure_vendored_ffmpeg_on_path()
    seg = AudioSegment.from_file(path).set_channels(1)
    rate = seg.frame_rate
    samples = seg.get_array_of_samples()
    passo = max(1, int(rate * 0.030))
    # Normalização obrigatória: sem dividir pela amplitude máxima, o dBFS sai
    # POSITIVO (~32768x) e a leitura do limiar vira lixo.
    amplitude_max = float(seg.max_possible_amplitude) or 1.0

    níveis: list[float] = []
    for i in range(0, len(samples), passo):
        janela = samples[i : i + passo]
        if not janela:
            break
        rms = (sum(float(s) ** 2 for s in janela) / len(janela)) ** 0.5
        db = 20 * math.log10(rms / amplitude_max) if rms > 0 else -120.0
        níveis.append(db)

    níveis.sort()
    n = len(níveis)

    def pct(p: float) -> float:
        return níveis[min(n - 1, int(p / 100 * n))]

    print(f"arquivo: {path.name}")
    print(f"  janelas de 30 ms   : {n}")
    print(f"  duração            : {len(seg) / 1000:.2f}s")
    print("  distribuição de nível (dBFS):")
    for p in (0, 1, 5, 10, 25, 50, 75, 90, 99, 100):
        print(f"    p{p:<3} : {pct(p):7.2f} dBFS")

    piso = pct(5)
    print()
    print(f"  piso de ruído (p5) : {piso:.2f} dBFS")
    print(f"  pico (p100)        : {níveis[-1]:.2f} dBFS")
    print(f"  faixa dinâmica     : {níveis[-1] - piso:.2f} dB")

    # Se até o p5 estiver alto, o arquivo não tem silêncio detectável por RMS:
    # é fala contínua ou AGC (controle automático de ganho) do celular, que
    # bomba o ganho justamente nas pausas.
    print()
    if piso > -40:
        print("  >> piso ACIMA de -40 dBFS: provável AGC/ruído de fundo alto.")
        print("  >> NÃO há silêncio 'silencioso' por RMS; cortar por limiar")
        print("  >> estaria cortando fala. Não adotar corte automático.")
    else:
        print("  >> piso baixo: há silêncio detectável; calibrar o limiar")
        print(f"  >> ~{piso + 6:.0f} dBFS (6 dB acima do pico do ruído).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
