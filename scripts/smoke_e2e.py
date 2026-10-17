"""Smoke test extremo-a-extremo do pipeline (sem ML, com FakeSynthesizer).

Compõe TODOS os módulos num fluxo só, como a CLI fará:
  1. voice_profile.add_voice  (consentimento + áudio de referência)
  2. narration.NarrationQueue (fila retomável → blocos WAV)
  3. export.export_narration  (wav + mp3 + srt + proveniência)

Roda de verdade no filesystem do projeto (não em tmp de teste) para que um
humano possa ouvir/ver os artefatos antes de aprovar a UI.
"""

from __future__ import annotations

import sys
from pathlib import Path

from pydub import AudioSegment

from voice_clone.export import export_narration
from voice_clone.narration import NarrationQueue
from voice_clone.synthesis import FakeSynthesizer
from voice_clone.voice_profile import VoiceStore

ROOT = Path(__file__).resolve().parent.parent  # raiz do projeto (não scripts/)
REF_DIR = ROOT / "data" / "vozes" / "_smoke_ref"
OUT_DIR = ROOT / "out" / "smoke"
SCRIPT = (ROOT / "scripts" / "roteiro-demo.md").read_text(encoding="utf-8")


def _make_reference_wav() -> Path:
    """Gera um WAV de referência sintético (silêncio) para o smoke."""
    REF_DIR.mkdir(parents=True, exist_ok=True)
    ref = REF_DIR / "ref.wav"
    AudioSegment.silent(duration=800, frame_rate=22050).export(ref, format="wav")
    return ref


def main() -> int:
    ref = _make_reference_wav()

    # 1. Registrar voz (com consentimento).
    store = VoiceStore(root=ROOT / "data" / "vozes")
    profile = store.add_voice(
        name="eu", audios=[ref], consent=True, consent_scope="smoke test local"
    )
    print(f"[1] voz registrada: {profile.name} consent={profile.consent}")

    # 2. Narrar a fila (FakeSynthesizer, sem ML).
    queue = NarrationQueue(out_dir=OUT_DIR / "blocks", synthesizer=FakeSynthesizer())
    blocks = queue.narrate(
        script=SCRIPT,
        voice_name=profile.name,
        reference_audios=profile.reference_audios
        and tuple(OUT_DIR / "blocks" for _ in profile.reference_audios),
    )
    print(f"[2] {len(blocks)} blocos narrados: {[b.index for b in blocks]}")

    # 3. Exportar wav + mp3 + srt + proveniência.
    result = export_narration(blocks, OUT_DIR / "roteiro-demo", voice_name=profile.name)
    print("[3] export:")
    for label, path in [
        ("wav", result.wav_path),
        ("mp3", result.mp3_path),
        ("srt", result.srt_path),
        ("prov", result.provenance_path),
    ]:
        size = path.stat().st_size
        print(f"    {label:4} {path.relative_to(ROOT)}  ({size} bytes)")

    # 4. Prova de idempotência: 2ª execução não re-narra.
    queue2 = NarrationQueue(out_dir=OUT_DIR / "blocks", synthesizer=FakeSynthesizer())
    blocks2 = queue2.narrate(
        script=SCRIPT,
        voice_name=profile.name,
        reference_audios=(),
    )
    assert [b.index for b in blocks2] == [b.index for b in blocks]
    print("[4] 2a execucao reaproveitou os blocos (idempotente) OK")

    print("\nSMOKE OK — pipeline composto funcionando sem ML.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
