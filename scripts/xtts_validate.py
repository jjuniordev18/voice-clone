"""Validação do motor XTTS-v2: carrega o modelo e gera fala real (pt-BR).

Etapa 1 (deste script): só CARREGAR o modelo, provando que ele roda nesta
stack (torch CPU + torchaudio + transformers 4.57 + torchcodec). O download
~1.8GB acontece na 1ª execução e fica em cache.

Se você passar --speak <referencia.wav> --out <saida.wav>, também sintetiza.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speak", type=Path, help=" WAV/MP3 de referencia p/ clonar")
    ap.add_argument("--out", type=Path, default=Path("out/xtts_teste.wav"))
    ap.add_argument(
        "--text",
        default=(
            "Olá! Esta é uma narração sintetizada na minha própria voz, "
            "em português do Brasil."
        ),
    )
    args = ap.parse_args()

    print(f"[1] Importando TTS.api e carregando o modelo {MODEL} ...", flush=True)
    t0 = time.time()
    from TTS.api import TTS  # import depois do print (warnings do torch vao p/ stderr)

    tts = TTS(MODEL)
    load_s = time.time() - t0
    print(f"[1] Modelo carregado em {load_s:.1f}s", flush=True)

    if args.speak is None:
        print("[2] Sem --speak: só validei o carregamento do modelo.", flush=True)
        print("ENGINE LOAD OK", flush=True)
        return 0

    if not args.speak.is_file():
        print(f"[ERRO] referencia nao encontrada: {args.speak}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[2] Sintetizando com referencia {args.speak} ...", flush=True)
    t1 = time.time()
    tts.tts_to_file(
        text=args.text,
        speaker_wav=[str(args.speak)],
        language="pt",
        file_path=str(args.out),
    )
    synth_s = time.time() - t1
    size = args.out.stat().st_size
    words = len(args.text.split())
    print(f"[2] Sintese em {synth_s:.1f}s | {words} palavras | saida {size} bytes", flush=True)
    print(f"[2] Audio real: {args.out}", flush=True)
    print("ENGINE SPEAK OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
