"""Testes do módulo export — wav/mp3 + SRT + proveniência (Task 8).

Propriedades testáveis:
- timestamps SRT corretos (função pura, sem áudio)
- SRT gerado é parseável e com timings cumulativos coerentes
- proveniência obrigatória (sidecar) marcando voz + "sintético" + timestamp
- duração final = soma das durações dos blocos
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydub import AudioSegment

from voice_clone.export import (
    export_narration,
    format_srt_timestamp,
    generate_srt,
)
from voice_clone.narration import BlockResult
from voice_clone.security import ValidationError


def _make_block(tmp_path: Path, index: int, text: str, duration_ms: int) -> BlockResult:
    """Cria um BlockResult real com WAV de silêncio de duração conhecida."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    wav = tmp_path / f"block_{index:04d}.wav"
    AudioSegment.silent(duration=duration_ms, frame_rate=22050).export(wav, format="wav")
    return BlockResult(index=index, text=text, duration_ms=duration_ms, audio_path=wav)


# ---------------------------------------------------------------- format_srt_timestamp
class TestFormatSrtTimestamp:
    def test_zero(self) -> None:
        assert format_srt_timestamp(0) == "00:00:00,000"

    def test_milissegundos(self) -> None:
        assert format_srt_timestamp(1500) == "00:00:01,500"

    def test_horas_minutos_segundos(self) -> None:
        # 1h 1m 1s 1ms = 3661001ms
        assert format_srt_timestamp(3_661_001) == "01:01:01,001"

    def test_arredondamento_nao_negativo(self) -> None:
        assert format_srt_timestamp(999) == "00:00:00,999"


# ---------------------------------------------------------------- generate_srt
class TestGenerateSrt:
    def _blocks(self, tmp_path: Path) -> list[BlockResult]:
        return [
            _make_block(tmp_path, 0, "Primeiro.", 1000),
            _make_block(tmp_path, 1, "Segundo.", 2000),
        ]

    def test_srt_parseavel_dois_blocos(self, tmp_path: Path) -> None:
        srt = generate_srt(self._blocks(tmp_path))
        # Dois blocos → dois cues, numerados 1 e 2.
        assert "1\n" in srt
        assert "2\n" in srt
        assert "Primeiro." in srt
        assert "Segundo." in srt

    def test_timings_cumulativos(self, tmp_path: Path) -> None:
        blocks = self._blocks(tmp_path)
        srt = generate_srt(blocks)
        # Bloco 0: 0ms → 1000ms. Bloco 1: 1000ms → 3000ms (acumulado).
        assert "00:00:00,000 --> 00:00:01,000" in srt
        assert "00:00:01,000 --> 00:00:03,000" in srt

    def test_blocos_vazios_srt_vazio(self) -> None:
        assert generate_srt([]).strip() == ""


# ---------------------------------------------------------------- export_narration
class TestExportNarration:
    def test_emite_wav_mp3_srt(self, tmp_path: Path) -> None:
        blocks = [
            _make_block(tmp_path / "in", 0, "Um.", 500),
            _make_block(tmp_path / "in", 1, "Dois.", 500),
        ]
        out_base = tmp_path / "out" / "narracao"
        result = export_narration(blocks, out_base, voice_name="eu")

        assert result.wav_path.is_file()
        assert result.mp3_path.is_file()
        assert result.srt_path.is_file()

    def test_duracao_final_soma_blocos(self, tmp_path: Path) -> None:
        blocks = [
            _make_block(tmp_path / "in", 0, "Um.", 500),
            _make_block(tmp_path / "in", 1, "Dois.", 700),
        ]
        result = export_narration(blocks, tmp_path / "out", voice_name="eu")
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) == 500 + 700

    def test_proveniencia_sidecar_marcada(self, tmp_path: Path) -> None:
        blocks = [_make_block(tmp_path / "in", 0, "Um.", 300)]
        result = export_narration(blocks, tmp_path / "out", voice_name="minha-voz")
        prov = json.loads(result.provenance_path.read_text(encoding="utf-8"))
        assert prov["voice_name"] == "minha-voz"
        assert prov["synthetic"] is True
        assert prov["timestamp"]  # presente e não vazio
        assert "sint" in prov["label"].lower()

    def test_proveniencia_exige_voice_name(self, tmp_path: Path) -> None:
        # Sem voz de origem, a marca de proveniência não tem sentido — recusa.
        blocks = [_make_block(tmp_path / "in", 0, "Um.", 300)]
        with pytest.raises(Exception):  # noqa: B017
            export_narration(blocks, tmp_path / "out", voice_name="")

    def test_srt_gerado_coerente_com_audio(self, tmp_path: Path) -> None:
        blocks = [
            _make_block(tmp_path / "in", 0, "Um.", 1000),
            _make_block(tmp_path / "in", 1, "Dois.", 1000),
        ]
        result = export_narration(blocks, tmp_path / "out", voice_name="eu")
        final = AudioSegment.from_wav(result.wav_path)
        srt = result.srt_path.read_text(encoding="utf-8")
        # O último fim no SRT deve casar com a duração total (2000ms).
        assert "00:00:02,000" in srt
        assert len(final) == 2000


# ---------------------------------------------------------------- prosódia
class TestProsody:
    def _blocks3(self, tmp_path: Path, dur: int = 500) -> list[BlockResult]:
        return [
            _make_block(tmp_path / "in", 0, "Um.", dur),
            _make_block(tmp_path / "in", 1, "Dois.", dur),
            _make_block(tmp_path / "in", 2, "Três.", dur),
        ]

    def test_pausa_entre_paragrafos_soma_duracao(self, tmp_path: Path) -> None:
        # 3 blocos de 500ms + pausa de 1000ms ENTRE eles (=2 pausas) = 3500ms.
        result = export_narration(
            self._blocks3(tmp_path),
            tmp_path / "out",
            voice_name="eu",
            paragraph_pause_ms=1000,
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) == 500 * 3 + 1000 * 2

    def test_pausa_refletida_no_srt(self, tmp_path: Path) -> None:
        result = export_narration(
            self._blocks3(tmp_path),
            tmp_path / "out",
            voice_name="eu",
            paragraph_pause_ms=1000,
        )
        srt = result.srt_path.read_text(encoding="utf-8")
        # Bloco 1 começa em 00:00:01,500 (500 + 1000 de pausa).
        assert "00:00:01,500 --> 00:00:02,000" in srt
        # Bloco 2 começa em 00:00:03,000 (500+1000+500+1000).
        assert "00:00:03,000 --> 00:00:03,500" in srt

    def test_speed_um_nao_altera(self, tmp_path: Path) -> None:
        result = export_narration(
            self._blocks3(tmp_path, 1000),
            tmp_path / "out",
            voice_name="eu",
            speed=1.0,
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) == 3000

    def test_speed_dois_corta_pela_metade(self, tmp_path: Path) -> None:
        # speed=2.0 → duração ~metade (ffmpeg atempo; tolerância p/ arredondamento).
        result = export_narration(
            self._blocks3(tmp_path, 1000),
            tmp_path / "out",
            voice_name="eu",
            speed=2.0,
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert abs(len(final) - 1500) <= 60  # ~3000/2

    def test_speed_invalido_rejeitado(self, tmp_path: Path) -> None:
        for bad in (0.0, -1.0, 100.0):
            with pytest.raises(ValidationError):
                export_narration(
                    self._blocks3(tmp_path),
                    tmp_path / "out",
                    voice_name="eu",
                    speed=bad,
                )

    def test_pausa_negativa_rejeitada(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            export_narration(
                self._blocks3(tmp_path),
                tmp_path / "out",
                voice_name="eu",
                paragraph_pause_ms=-100,
            )


# ---------------------------------------------------------------- tom/estilo
class TestTone:
    def _blocks(self, tmp_path: Path, dur: int = 1000) -> list[BlockResult]:
        return [
            _make_block(tmp_path / "in", 0, "Um.", dur),
            _make_block(tmp_path / "in", 1, "Dois.", dur),
        ]

    def test_tone_neutro_nao_altera_duracao(self, tmp_path: Path) -> None:
        result = export_narration(
            self._blocks(tmp_path), tmp_path / "out", voice_name="eu", tone="neutro"
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) == 2000

    def test_tone_dramatico_mais_lento(self, tmp_path: Path) -> None:
        # dramatico tem speed=0.9 → duração ~maior (2000/0.9 ≈ 2222ms).
        result = export_narration(
            self._blocks(tmp_path), tmp_path / "out", voice_name="eu", tone="dramatico"
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) > 2000  # mais lento → mais longo

    def test_tone_brincadeira_mais_rapido(self, tmp_path: Path) -> None:
        # brincadeira tem speed=1.12 → duração ~menor.
        result = export_narration(
            self._blocks(tmp_path),
            tmp_path / "out",
            voice_name="eu",
            tone="brincadeira",
        )
        final = AudioSegment.from_wav(result.wav_path)
        assert len(final) < 2000  # mais rápido → mais curto

    def test_tone_desconhecido_rejeitado(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="tom desconhecido"):
            export_narration(
                self._blocks(tmp_path), tmp_path / "out", voice_name="eu", tone="invalido"
            )

    def test_tone_registrado_na_proveniencia(self, tmp_path: Path) -> None:
        result = export_narration(
            self._blocks(tmp_path), tmp_path / "out", voice_name="eu", tone="dramatico"
        )
        prov = json.loads(result.provenance_path.read_text(encoding="utf-8"))
        assert prov["tone"] == "dramatico"
        assert prov["tone_pitch"] == 0.87  # pitch do preset dramatico
        assert prov["effective_speed"] == pytest.approx(0.9)

    def test_velocidade_usuario_combina_com_tone(self, tmp_path: Path) -> None:
        # speed=2.0 x tone brincadeira(1.12) = 2.24 -> ~ metade/1.12.
        result = export_narration(
            self._blocks(tmp_path),
            tmp_path / "out",
            voice_name="eu",
            speed=2.0,
            tone="brincadeira",
        )
        prov = json.loads(result.provenance_path.read_text(encoding="utf-8"))
        assert prov["effective_speed"] == pytest.approx(2.24)

    def test_todos_presets_exportam(self, tmp_path: Path) -> None:
        from voice_clone.export import TONE_PRESETS

        for key in TONE_PRESETS:
            result = export_narration(
                self._blocks(tmp_path, 500),
                tmp_path / "out" / key,
                voice_name="eu",
                tone=key,
            )
            assert result.wav_path.is_file(), key
