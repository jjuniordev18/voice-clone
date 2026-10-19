"""Testes da CLI (Task 9), comandos `voice add` e `narrate`.

Usa CliRunner do typer. `--engine fake` permite testar o fluxo completo sem ML.
Foco: consentimento obrigatório, validação na fronteira, exit code != 0 em erro.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from typer.testing import CliRunner, Result

from voice_clone.cli import app

runner = CliRunner()


def _add_voice(tmp_path: Path, make_wav: Callable[..., Path], *, consent: bool = True) -> Result:
    ref = make_wav("ref.wav")
    args = [
        "voice",
        "add",
        "--name",
        "eu",
        "--audio",
        str(ref),
        "--data-dir",
        str(tmp_path / "vozes"),
    ]
    if consent:
        args.append("--consent")
    return runner.invoke(app, args)


class TestVoiceAdd:
    def test_sem_consentimento_falha(self, tmp_path: Path, make_wav: Callable[..., Path]) -> None:
        result = _add_voice(tmp_path, make_wav, consent=False)
        assert result.exit_code != 0

    def test_com_consentimento_ok(self, tmp_path: Path, make_wav: Callable[..., Path]) -> None:
        result = _add_voice(tmp_path, make_wav, consent=True)
        assert result.exit_code == 0

    def test_audio_invalido_falha(self, tmp_path: Path) -> None:
        fake = tmp_path / "fake.wav"
        fake.write_bytes(b"nao e audio")
        result = runner.invoke(
            app,
            [
                "voice",
                "add",
                "--name",
                "eu",
                "--audio",
                str(fake),
                "--consent",
                "--data-dir",
                str(tmp_path / "vozes"),
            ],
        )
        assert result.exit_code != 0


class TestNarrate:
    def _seed_voice(self, tmp_path: Path, make_wav: Callable[..., Path]) -> Path:
        _add_voice(tmp_path, make_wav, consent=True)
        return tmp_path / "vozes"

    def test_voz_nao_registrada_falha(self, tmp_path: Path, make_wav: Callable[..., Path]) -> None:
        data_dir = tmp_path / "vozes"
        script = tmp_path / "roteiro.md"
        script.write_text("Texto.", encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "narrate",
                "--voice",
                "fantasma",
                "--script",
                str(script),
                "--out",
                str(tmp_path / "out"),
                "--data-dir",
                str(data_dir),
                "--engine",
                "fake",
            ],
        )
        assert result.exit_code != 0

    def test_fluxo_completo_fake_ok(self, tmp_path: Path, make_wav: Callable[..., Path]) -> None:
        data_dir = self._seed_voice(tmp_path, make_wav)
        script = tmp_path / "roteiro.md"
        script.write_text("Um parágrafo.\n\nDois parágrafo.", encoding="utf-8")
        out = tmp_path / "out"
        result = runner.invoke(
            app,
            [
                "narrate",
                "--voice",
                "eu",
                "--script",
                str(script),
                "--out",
                str(out),
                "--data-dir",
                str(data_dir),
                "--engine",
                "fake",
            ],
        )
        assert result.exit_code == 0
        # Deve produzir wav + srt.
        assert list(out.glob("*.wav"))
        assert list(out.glob("*.srt"))

    def test_script_inexistente_falha(self, tmp_path: Path, make_wav: Callable[..., Path]) -> None:
        data_dir = self._seed_voice(tmp_path, make_wav)
        result = runner.invoke(
            app,
            [
                "narrate",
                "--voice",
                "eu",
                "--script",
                str(tmp_path / "nao-existe.md"),
                "--out",
                str(tmp_path / "out"),
                "--data-dir",
                str(data_dir),
                "--engine",
                "fake",
            ],
        )
        assert result.exit_code != 0

    def test_voz_sem_consentimento_bloqueada(
        self, tmp_path: Path, make_wav: Callable[..., Path]
    ) -> None:
        # Registra a voz, depois reescreve o JSON no disco sem consentimento.
        import json

        data_dir = self._seed_voice(tmp_path, make_wav)
        profile_path = data_dir / "eu.json"
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        data["consent"] = False
        profile_path.write_text(json.dumps(data), encoding="utf-8")

        script = tmp_path / "roteiro.md"
        script.write_text("Texto.", encoding="utf-8")
        result = runner.invoke(
            app,
            [
                "narrate",
                "--voice",
                "eu",
                "--script",
                str(script),
                "--out",
                str(tmp_path / "out"),
                "--data-dir",
                str(data_dir),
                "--engine",
                "fake",
            ],
        )
        assert result.exit_code != 0

    def test_rate_limit_ativo_bloqueia_excesso(
        self, tmp_path: Path, make_wav: Callable[..., Path]
    ) -> None:
        """Critério #6: rate limit ATIVO no narrate, não só testado no módulo.

        Com --rate-limit 1, a 2ª narração na mesma janela deve falhar com
        RateLimitExceeded (estado persistido em disco entre invocações).
        """
        data_dir = self._seed_voice(tmp_path, make_wav)
        script = tmp_path / "roteiro.md"
        script.write_text("Texto.", encoding="utf-8")
        base = [
            "narrate",
            "--voice",
            "eu",
            "--script",
            str(script),
            "--out",
            str(tmp_path / "out"),
            "--data-dir",
            str(data_dir),
            "--engine",
            "fake",
            "--rate-limit",
            "1",
        ]
        # 1ª execução: dentro do limite → ok.
        first = runner.invoke(app, base)
        assert first.exit_code == 0
        # 2ª execução imediata: estoura o limite → exit != 0.
        second = runner.invoke(app, base)
        assert second.exit_code != 0
        # O estado deve persistir em disco (não é no-op em memória).
        assert (data_dir / ".ratelimit.json").is_file()
