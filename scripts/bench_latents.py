"""Mede quanto tempo se gasta recalculando os latents da voz por frase.

Roda contra o XTTS-v2 real (CPU). Compara:
  A) synthesize() com speaker_wav  -> recalcula clone_voice a cada frase (hoje)
  B) inference() com latents prontos -> calcula 1x, reusa
"""

from __future__ import annotations

import time
from pathlib import Path

MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
REF = Path(r"C:\Users\Meu Computador\AppData\Local\Temp\opencode\ref_bench.wav")
TEXT = "Esta é uma frase de teste para medir a velocidade da síntese de voz."
LANG = "pt"


def main() -> None:
    # Espelha o adaptation do projeto real: antecipa o FFmpeg compartilhado
    # vendored ao PATH antes de importar TTS (torchcodec precisa das DLLs).
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from voice_clone.synthesis import _ensure_vendored_ffmpeg_on_path

    _ensure_vendored_ffmpeg_on_path()

    from TTS.api import TTS

    print("carregando modelo...", flush=True)
    t0 = time.perf_counter()
    tts = TTS(MODEL)
    model = tts.synthesizer.tts_model
    print(f"  load {time.perf_counter() - t0:.1f}s", flush=True)

    # ── A) caminho atual: clone_voice recalculado a cada chamada ──────────
    n_a = 3
    print(f"\nA) synthesize(speaker_wav=...) x{n_a} (recalcula latents cada vez)", flush=True)
    a_times: list[float] = []
    for i in range(n_a):
        t = time.perf_counter()
        model.synthesize(text=TEXT, speaker_wav=str(REF), language=LANG)
        dt = time.perf_counter() - t
        a_times.append(dt)
        print(f"   #{i + 1}: {dt:.2f}s", flush=True)

    # ── B) latents calculados 1x, reusados ────────────────────────────────
    t = time.perf_counter()
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(str(REF))
    lat_dt = time.perf_counter() - t
    print(f"\nconditioning latents (1x): {lat_dt:.2f}s", flush=True)

    n_b = 3
    print(f"B) inference(latents prontos) x{n_b}", flush=True)
    b_times: list[float] = []
    for i in range(n_b):
        t = time.perf_counter()
        model.inference(TEXT, LANG, gpt_cond_latent, speaker_embedding)
        dt = time.perf_counter() - t
        b_times.append(dt)
        print(f"   #{i + 1}: {dt:.2f}s", flush=True)

    # ── relatório ─────────────────────────────────────────────────────────
    a_first, a_rest = a_times[0], sum(a_times[1:]) / max(len(a_times) - 1, 1)
    b_mean = sum(b_times) / len(b_times)
    per_call_saving = a_rest - b_mean

    print("\n" + "=" * 62)
    print(f"A) com speaker_wav, média (exc. 1ª) : {a_rest:.2f}s")
    print(f"B) com latents prontos, média        : {b_mean:.2f}s")
    print(f"   conditioning latents (custo 1x)   : {lat_dt:.2f}s")
    print(f"   economia POR FRASE                : {per_call_saving:+.2f}s")
    if a_rest > 0:
        print(f"   ganho relativo                     : {per_call_saving / a_rest * 100:+.1f}%")
    print("=" * 62)
    print(
        f"primeira síntese (A) {a_first:.2f}s vs latents 1x {lat_dt:.2f}s "
        f"-> break-even em {lat_dt / per_call_saving:.1f} frases"
        if per_call_saving > 0
        else "sem ganho mensurável"
    )


if __name__ == "__main__":
    main()
