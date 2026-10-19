"""Mede quanto silêncio sobra na amostra de referência e se cortar adianta.

Hipótese (a validar, não a assumir): XTTS-v2 calcula os conditioning latents a
partir de ~6 s de áudio útil, então silêncio nas pontas é trabalho morto. Se a
amostra tiver siléncio de sobra, cortar deixa o carregamento mais barato.

Este script NÃO muda nada no projeto: só mede e imprime. A decisão de adotar o
corte depende do número que ele imprimir, não da hipótese.

Uso:
    python scripts/bench_silence.py [caminho_do_audio]
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT_REF = Path("data/vozes/minha-voz/WhatsApp Audio 2026-10-17 at 12.40.10.mp4")


def _dbfs(rms: float, amplitude_max: float) -> float:
    """Converte RMS linear em dBFS.

    `amplitude_max` é obrigatório: o pydub devolve inteiros (16-bit vai até
    32767), então SEM normalizar o RMS sai ~32768x grande e o dBFS fica POSITIVO
    — o que é impossível em escala digital. Já causou um falso "0% de silêncio".
    """
    if rms <= 0.0 or amplitude_max <= 0.0:
        return -120.0
    return 20.0 * __import__("math").log10(rms / amplitude_max)


def analisar(
    path: Path,
    *,
    janela_ms: int = 30,
    limiar_db: float = -45.0,
) -> dict[str, float]:
    """Divide o áudio em janelas e separa fala de silêncio pelo RMS.

    Limiar de -45 dBFS é o usual pra separar fala de ruído de fundo em gravação
    caseira. Janela de 30 ms resolve sílabas sem fragmentar a fala.
    """
    from pydub import AudioSegment

    from voice_clone.synthesis import _ensure_vendored_ffmpeg_on_path

    _ensure_vendored_ffmpeg_on_path()
    seg = AudioSegment.from_file(path).set_channels(1)
    total_ms = len(seg)
    samples = seg.get_array_of_samples()
    rate = seg.frame_rate
    # Normalização: sem ela o dBFS sai positivo e o limiar classifica tudo como
    # fala. Já aconteceu, e o resultado ficou um falso "0% de silêncio".
    amplitude_max = float(seg.max_possible_amplitude) or 1.0

    passo = max(1, int(rate * janela_ms / 1000))
    falantes: list[tuple[int, int]] = []  # (inicio_ms, fim_ms)
    silencioso: list[tuple[int, int]] = []
    atual: list[int] | None = None
    eh_fala = False

    for i in range(0, len(samples), passo):
        janela = samples[i : i + passo]
        if not janela:
            break
        rms = (sum(float(s) ** 2 for s in janela) / len(janela)) ** 0.5
        inicio_ms = int(i / rate * 1000)
        fala = _dbfs(rms, amplitude_max) > limiar_db
        if atual is None or fala != eh_fala:
            if atual is not None:
                destino = falantes if eh_fala else silencioso
                destino.append((atual[0], inicio_ms))
            atual = [inicio_ms, inicio_ms]
            eh_fala = fala
        else:
            atual[1] = inicio_ms

    if atual is not None:
        (falantes if eh_fala else silencioso).append((atual[0], total_ms))

    fala_ms = sum(f - i for i, f in falantes)
    sil_ms = sum(f - i for i, f in silencioso)
    # Corte: remove só siléncio das PONTAS, preservando pausas internas (que são
    # prosódia, não sobra). Cortar pausa interna embaralharia a fala.
    primeiro_fala = falantes[0][0] if falantes else 0
    ultimo_fala = falantes[-1][1] if falantes else total_ms

    return {
        "duracao_s": total_ms / 1000,
        "fala_s": fala_ms / 1000,
        "silencio_s": sil_ms / 1000,
        "pct_silencio": 100 * sil_ms / total_ms if total_ms else 0,
        "cabeca_sil_s": primeiro_fala / 1000,
        "cauda_sil_s": (total_ms - ultimo_fala) / 1000,
        "apos_corte_s": (ultimo_fala - primeiro_fala) / 1000,
        "segmentos_fala": len(falantes),
    }


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REF
    if not path.is_file():
        print(f"arquivo não encontrado: {path}")
        print("passe o caminho como 1º argumento")
        return 1

    r = analisar(path)
    print(f"arquivo: {path.name}")
    print(f"  duração total      : {r['duracao_s']:6.2f}s")
    print(f"  fala útil          : {r['fala_s']:6.2f}s")
    print(f"  silêncio (total)   : {r['silencio_s']:6.2f}s  ({r['pct_silencio']:.1f}%)")
    print(f"  silêncio na cabeça : {r['cabeca_sil_s']:6.2f}s")
    print(f"  silêncio na cauda  : {r['cauda_sil_s']:6.2f}s")
    print(f"  após cortar pontas : {r['apos_corte_s']:6.2f}s")
    print(f"  segmentos de fala  : {r['segmentos_fala']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
