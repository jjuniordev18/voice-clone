"""Testes da camada web, FastAPI sobre o domínio já testado.

Usa `TestClient` com o motor `fake` (sem ML) para exercitar a fronteira HTTP:

- upload validado por magic-bytes na fronteira;
- consentimento re-aplicado no domínio, sem confiar no form;
- rate limit por voz;
- narração em background + polling de progresso;
- proveniência marcando áudio como sintético.

O singleton `_state` do módulo é reconstruído apontando para a tmp_path, para
nunca tocar em `data/vozes` real.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydub import AudioSegment

from voice_clone import web
from voice_clone.synthesis import FakeSynthesizer, Synthesizer
from voice_clone.voice_profile import VoiceStore


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Cliente de teste com motor fake e store/limitador/saída na tmp_path."""
    monkeypatch.setenv("VOICE_CLONE_ENGINE", "fake")
    monkeypatch.setattr(web, "_DEFAULT_DATA_DIR", tmp_path / "vozes")
    monkeypatch.setattr(web, "_OUT_ROOT", tmp_path / "out" / "web")
    monkeypatch.setattr(web, "_state", web._AppState())
    with TestClient(web.app) as test_client:
        yield test_client


def _seed_voice(client: TestClient, make_wav: Callable[..., Path], name: str = "eu") -> None:
    ref = make_wav("ref.wav")
    resp = client.post(
        "/api/voices",
        data={"name": name, "consent": "true"},
        files=[("files", (ref.name, ref.read_bytes(), "audio/wav"))],
    )
    assert resp.status_code == 200, resp.text


def _seed_no_consent_voice(tmp_path: Path, name: str = "semconsent") -> None:
    """Grava um perfil SEM consentimento direto no disco (add_voice exige True)."""
    store = VoiceStore(root=tmp_path / "vozes")
    audio_dir = store.root / name
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "ref.wav").write_bytes(b"RIFF....WAVE")  # conteúdo irrelevante aqui
    profile = {
        "name": name,
        "consent": False,
        "consent_scope": "",
        "consent_timestamp": "2026-01-01T00:00:00+00:00",
        "reference_audios": ["ref.wav"],
    }
    (store.root / f"{name}.json").write_text(
        json.dumps(profile, ensure_ascii=False), encoding="utf-8"
    )


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 30.0) -> dict:
    """Poll `/api/jobs/{id}` até done/error (a síntese roda em thread de fundo)."""
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        if payload["status"] in {"done", "error"}:
            return payload
        time.sleep(0.05)
    pytest.fail(f"job {job_id} não terminou em {timeout_s}s")


class TestStatusEIndex:
    def test_index_retorna_html(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "Voice Clone" in resp.text

    def test_status_reflete_motor_fake(self, client: TestClient) -> None:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["engine"] == "fake"
        assert payload["model_loaded"] is True
        assert payload["voice_count"] == 0


class TestVoiceAddWeb:
    def test_registra_voz_com_consentimento(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.get("/api/voices")
        voices = resp.json()["voices"]
        assert len(voices) == 1
        assert voices[0]["name"] == "eu"
        assert voices[0]["consent_scope"]  # escopo preenchido pelo domínio

    def test_sem_consentimento_400(self, client: TestClient, make_wav: Callable[..., Path]) -> None:
        ref = make_wav("ref.wav")
        resp = client.post(
            "/api/voices",
            data={"name": "eu", "consent": "false"},
            files=[("files", (ref.name, ref.read_bytes(), "audio/wav"))],
        )
        assert resp.status_code == 400

    def test_audio_invalido_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/voices",
            data={"name": "eu", "consent": "true"},
            files=[("files", ("fake.wav", b"nao e audio", "audio/wav"))],
        )
        assert resp.status_code == 400

    def test_sem_arquivo_422(self, client: TestClient) -> None:
        resp = client.post("/api/voices", data={"name": "eu", "consent": "true"})
        assert resp.status_code == 422  # FastAPI exige o campo files


class TestNarrateWeb:
    def test_voz_inexistente_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/narrate", json={"voice": "fantasma", "text": "Olá.", "speed": 1.0}
        )
        assert resp.status_code == 400

    def test_voz_sem_consentimento_403(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Reaponta o store para a tmp_path do fixture e grava perfil sem consentimento.
        monkeypatch.setattr(web._state, "store", VoiceStore(root=tmp_path / "vozes"))
        _seed_no_consent_voice(tmp_path)
        resp = client.post(
            "/api/narrate", json={"voice": "semconsent", "text": "Olá.", "speed": 1.0}
        )
        assert resp.status_code == 403

    def test_texto_vazio_400(self, client: TestClient) -> None:
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "   ", "speed": 1.0}
        )
        assert resp.status_code == 400

    def test_velocidade_fora_do_range_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Olá.", "speed": 99.0}
        )
        assert resp.status_code == 400

    def test_narracao_happy_path_gera_arquivos(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate",
            json={"voice": "eu", "text": "Olá mundo.\n\nSegundo parágrafo.", "speed": 1.0},
        )
        assert resp.status_code == 200, resp.text
        job_id = resp.json()["job_id"]

        payload = _wait_for_job(client, job_id)
        assert payload["status"] == "done", payload.get("error")
        assert payload["total_blocks"] == 2
        assert payload["completed_blocks"] == 2
        assert payload["result"]["duration_ms"] > 0

        # Os quatro artefatos são servidos e a proveniência marca sintético.
        for kind in ("wav", "mp3", "srt", "provenance"):
            r = client.get(f"/api/files/{job_id}/{kind}")
            assert r.status_code == 200, kind
        prov = json.loads(client.get(f"/api/files/{job_id}/provenance").text)
        assert prov["synthetic"] is True
        assert prov["voice_name"] == "eu"

    def test_progresso_reporta_blocos(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois.\n\nTrês.", "speed": 1.0}
        )
        job_id = resp.json()["job_id"]
        payload = _wait_for_job(client, job_id)
        assert payload["total_blocks"] == 3


class TestFilesSeguranca:
    def test_kind_desconhecido_404(self, client: TestClient) -> None:
        resp = client.get("/api/files/qualquer/executavel")
        assert resp.status_code == 404

    def test_job_inexistente_404(self, client: TestClient) -> None:
        resp = client.get("/api/files/inexistente/wav")
        assert resp.status_code == 404

    def test_block_index_fora_do_range_404(self, client: TestClient) -> None:
        resp = client.get("/api/files/qualquer/block?index=99")
        assert resp.status_code == 404


class _GateSynth:
    """FakeSynthesizer que bloqueia numa `Event`, o que permite controlar o timing.

    Satisfaz o Protocol `Synthesizer`. `entered` sinaliza que a síntese começou;
    `gate.set()` libera. Usado para testar cancelar/pausar de forma determinística.
    """

    loaded = True

    def __init__(self, real: FakeSynthesizer) -> None:
        import threading

        self._real = real
        self.gate = threading.Event()
        self.entered = threading.Event()

    def synthesize(
        self,
        text: str,
        *,
        voice_name: str,
        reference_audios: Sequence[Path],
    ) -> AudioSegment:
        self.entered.set()
        # Timeout generoso: libera sozinho se um teste falhar antes de setar o
        # gate, para não deixar um worker travado contaminando o próximo teste.
        self.gate.wait(timeout=10.0)
        return self._real.synthesize(
            text, voice_name=voice_name, reference_audios=reference_audios
        )


def _poll_until(client: TestClient, job_id: str, want: set[str], timeout_s: float = 15.0) -> dict:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        payload = client.get(f"/api/jobs/{job_id}").json()
        if payload["status"] in want:
            return payload
        time.sleep(0.03)
    pytest.fail(f"job {job_id} não atingiu {want} em {timeout_s}s (último: {payload['status']})")


class TestTomEControleWeb:
    def test_tones_listados(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        resp = client.get("/api/tones")
        assert resp.status_code == 200
        keys = {t["key"] for t in resp.json()["tones"]}
        assert {"neutro", "dramatico", "brincadeira"} <= keys

    def test_tone_invalido_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Olá.", "tone": "invalido"}
        )
        assert resp.status_code == 400

    def test_block_seconds_invalido_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Olá.", "block_seconds": 5}
        )
        assert resp.status_code == 400

    def test_tone_registrado_na_proveniencia_web(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate",
            json={"voice": "eu", "text": "Olá.\n\nOi.", "tone": "dramatico"},
        )
        job_id = resp.json()["job_id"]
        _wait_for_job(client, job_id)
        prov = json.loads(client.get(f"/api/files/{job_id}/provenance").text)
        assert prov["tone"] == "dramatico"

    def test_job_expor_tone_e_corte(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate",
            json={"voice": "eu", "text": "Olá.", "tone": "calmo", "block_seconds": 60},
        )
        payload = client.get(f"/api/jobs/{resp.json()['job_id']}").json()
        assert payload["tone"] == "calmo"
        assert payload["block_seconds"] == 60


class TestCancelamentoPausaWeb:
    """Testes determinísticos de cancelar/pausar usando um sintetizador gated.

    O `_GateSynth` bloqueia a síntese do bloco numa `Event`, então o teste
    controla exatamente quando o worker avança, sem depender de corrida.
    """

    def _gated(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> _GateSynth:
        from voice_clone.synthesis import FakeSynthesizer

        gate = _GateSynth(FakeSynthesizer())
        monkeypatch.setattr(web._state, "synthesizer", gate)
        return gate

    def test_cancelar_entre_blocos(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        make_wav: Callable[..., Path],
    ) -> None:
        gate = self._gated(client, monkeypatch)
        _seed_voice(client, make_wav)
        # Roteiro de 3 blocos; o gate trava o bloco 0.
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois.\n\nTrês."}
        )
        job_id = resp.json()["job_id"]
        # Espera o worker entrar na síntese do bloco 0.
        assert gate.entered.wait(timeout=5.0)
        # Pede cancelamento e deixa o gate liberar (bloco 0 completa, depois cancela).
        r = client.post(f"/api/jobs/{job_id}/cancel")
        assert r.status_code == 200
        gate.gate.set()
        payload = _poll_until(client, job_id, {"cancelled"})
        assert payload["status"] == "cancelled"
        # Só o bloco 0 foi narrado antes do cancelamento.
        assert payload["completed_blocks"] == 1

    def test_cancelar_job_concluido_409(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post("/api/narrate", json={"voice": "eu", "text": "Olá."})
        job_id = resp.json()["job_id"]
        _wait_for_job(client, job_id)
        r = client.post(f"/api/jobs/{job_id}/cancel")
        assert r.status_code == 409

    def test_pausar_e_retomar(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        make_wav: Callable[..., Path],
    ) -> None:
        gate = self._gated(client, monkeypatch)
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois.\n\nTrês."}
        )
        job_id = resp.json()["job_id"]
        assert gate.entered.wait(timeout=5.0)

        # Pausa antes de liberar o bloco 0.
        assert client.post(f"/api/jobs/{job_id}/pause").status_code == 200
        gate.gate.set()
        # O worker completa bloco 0 e para no bloco 1 (pausado).
        payload = _poll_until(client, job_id, {"paused"})
        assert payload["status"] == "paused"

        # Retoma e espera concluir.
        assert client.post(f"/api/jobs/{job_id}/resume").status_code == 200
        payload = _poll_until(client, job_id, {"done"})
        assert payload["status"] == "done"
        assert payload["completed_blocks"] == 3

    def test_pausar_job_concluido_409(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post("/api/narrate", json={"voice": "eu", "text": "Olá."})
        job_id = resp.json()["job_id"]
        _wait_for_job(client, job_id)
        assert client.post(f"/api/jobs/{job_id}/pause").status_code == 409


class TestRefazerBlocoWeb:
    def test_regenerate_renarra_apenas_um(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois.\n\nTrês."}
        )
        job_id = resp.json()["job_id"]
        _wait_for_job(client, job_id)

        # Lista os blocos prontos.
        blocks = client.get(f"/api/jobs/{job_id}/blocks").json()["blocks"]
        assert [b["index"] for b in blocks] == [0, 1, 2]
        assert blocks[1]["text"] == "Dois."

        # Áudio do bloco é servido.
        audio = client.get(f"/api/files/{job_id}/block?index=1")
        assert audio.status_code == 200

        # Refaz só o bloco 1.
        r = client.post(f"/api/jobs/{job_id}/blocks/1/regenerate")
        assert r.status_code == 200
        payload = _wait_for_job(client, job_id)
        assert payload["status"] == "done", payload.get("error")
        assert "bloco 2" in payload["message"]  # mensagem cita o bloco (1-based)

    def test_regenerate_indice_invalido_404(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post("/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois."})
        job_id = resp.json()["job_id"]
        _wait_for_job(client, job_id)
        assert client.post(f"/api/jobs/{job_id}/blocks/99/regenerate").status_code == 404

    def test_regenerate_job_em_execucao_409(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post("/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois."})
        job_id = resp.json()["job_id"]
        # Não espera concluir: deve recusar enquanto roda.
        r = client.post(f"/api/jobs/{job_id}/blocks/0/regenerate")
        assert r.status_code == 409
        _wait_for_job(client, job_id)


class TestRateLimitWeb:
    def test_estoura_limite_429(self, client: TestClient, make_wav: Callable[..., Path]) -> None:
        # Rebaixa o limite para 1 evento/s para não precisar de 30 chamadas.
        from voice_clone.security import VoiceRateLimiter

        limiter = VoiceRateLimiter(
            max_events=1,
            window_seconds=60.0,
            state_path=web._state.store.root / ".ratelimit.json",
        )
        web._state.limiter = limiter

        _seed_voice(client, make_wav)
        first = client.post("/api/narrate", json={"voice": "eu", "text": "Olá.", "speed": 1.0})
        assert first.status_code == 200
        _wait_for_job(client, first.json()["job_id"])

        second = client.post("/api/narrate", json={"voice": "eu", "text": "Oi.", "speed": 1.0})
        assert second.status_code == 429


class TestPoolLimitado:
    """O pool deve impedir que narrações simultâneas disputem a CPU."""

    @pytest.mark.parametrize(
        ("raw", "esperado"),
        [("1", 1), ("3", 3), ("8", 4), ("0", 1), ("abc", 1), ("", 1)],
    )
    def test_workers_restrito_a_faixa(
        self, raw: str, esperado: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Fora de [1, 4] ou inválido cai num valor seguro (CPU local satura cedo).
        monkeypatch.setenv("VOICE_CLONE_MAX_WORKERS", raw)
        assert web._max_workers_from_env() == esperado

    def test_primeiro_job_sem_fila(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post("/api/narrate", json={"voice": "eu", "text": "Olá."})
        assert resp.json()["queue_ahead"] == 0
        _wait_for_job(client, resp.json()["job_id"])

    def test_narracoes_nao_rodam_em_paralelo(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        make_wav: Callable[..., Path],
    ) -> None:
        """Com 1 worker, o 2º job fica `queued` até o 1º liberar o gate."""
        gate = _GateSynth(FakeSynthesizer())
        assert isinstance(gate, Synthesizer)  # satisfaz o protocolo do motor
        monkeypatch.setattr(web._state, "synthesizer", gate)
        _seed_voice(client, make_wav)

        first = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois."}
        ).json()
        # Espera o worker realmente pegar o job1 (senão a asserção é frouxa).
        assert gate.entered.wait(timeout=5.0)

        second = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Três.\n\nQuatro."}
        ).json()
        # Único worker está preso no gate -> há exatamente 1 job na frente.
        assert second["queue_ahead"] == 1
        status_2 = client.get(f"/api/jobs/{second['job_id']}").json()["status"]
        assert status_2 == "queued"

        gate.gate.set()
        assert _wait_for_job(client, first["job_id"])["status"] == "done"
        assert _wait_for_job(client, second["job_id"])["status"] == "done"


class TestHistorico:
    """Narrações concluídas devem sobreviver a reiniciar o servidor."""

    def test_narrativa_concluida_entra_no_historico(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        job_id = client.post(
            "/api/narrate",
            json={"voice": "eu", "text": "Um.\n\nDois.", "tone": "calmo"},
        ).json()["job_id"]
        _wait_for_job(client, job_id)

        entry = next(
            (h for h in client.get("/api/history").json()["jobs"] if h["id"] == job_id),
            None,
        )
        assert entry is not None, "job concluído deve aparecer no histórico"
        assert entry["voice"] == "eu"
        assert entry["tone"] == "calmo"
        assert entry["block_count"] == 2
        # Os artefatos continuam acessíveis a partir do histórico.
        assert client.get(entry["mp3"]).status_code == 200

    def test_historico_sobrevive_ao_restart(
        self,
        client: TestClient,
        make_wav: Callable[..., Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _seed_voice(client, make_wav)
        job_id = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Olá mundo."}
        ).json()["job_id"]
        _wait_for_job(client, job_id)

        # Simula o startup: state novo + restore (mesmo caminho do lifespan).
        monkeypatch.setattr(web, "_state", web._AppState())
        assert web._restore_history(web._state) >= 1

        job = web._state.get_job(job_id)
        assert job is not None
        assert job.status == "done"
        assert job.voice == "eu"
        assert job.script == "Olá mundo."
        assert job.result is not None
        assert job.result["mp3"] == f"/api/files/{job_id}/mp3"

    def test_meta_corrompido_ignorado(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Metade da persistência é best-effort: arquivo quebrado não pode
        # derrubar o startup nem fabricar um job fantasma.
        out_root = tmp_path / "out" / "web"
        (out_root / "quebrado").mkdir(parents=True)
        (out_root / "quebrado" / "job.meta.json").write_text("{nao é json", encoding="utf-8")

        monkeypatch.setattr(web, "_OUT_ROOT", out_root)
        monkeypatch.setattr(web, "_DEFAULT_DATA_DIR", tmp_path / "vozes")

        fresh = web._AppState()
        assert web._restore_history(fresh) == 0
        assert fresh.get_job("quebrado") is None


class TestHistoricoRecuperado:
    """Jobs anteriores à persistência: recuperados do sidecar de proveniência.

    O sidecar registra fatos reais da síntese (voz, tom, velocidade, data,
    blocos e duração), então relê-los recupera dado em vez de inventar. O que
    ele não registra (roteiro e corte por duração) segue desconhecido.
    """

    def test_recupera_job_antigo_do_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out_root = tmp_path / "out" / "web"
        job_dir = out_root / "antigo"
        job_dir.mkdir(parents=True)
        (job_dir / "narracao.wav").write_bytes(b"RIFF")
        (job_dir / "narracao.provenance.json").write_text(
            json.dumps(
                {
                    "voice_name": "eu",
                    "synthetic": True,
                    "timestamp": "2026-10-17T21:37:43+00:00",
                    "duration_ms": 37125,
                    "block_count": 2,
                    "speed": 1.25,
                    "tone": "calmo",
                    "paragraph_pause_ms": 300,
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(web, "_OUT_ROOT", out_root)
        monkeypatch.setattr(web, "_DEFAULT_DATA_DIR", tmp_path / "vozes")

        fresh = web._AppState()
        assert web._restore_history_from_provenance(fresh) == 1

        job = fresh.get_job("antigo")
        assert job is not None
        assert job.status == "done"
        assert job.voice == "eu"
        assert job.tone == "calmo"
        assert job.speed == 1.25
        assert job.paragraph_pause == 300
        assert job.total_blocks == 2
        assert job.completed_blocks == 2
        assert job.result is not None
        assert job.result["mp3"] == "/api/files/antigo/mp3"
        assert job.result["duration_ms"] == 37125
        assert job.started_at == pytest.approx(
            datetime.fromisoformat("2026-10-17T21:37:43+00:00").timestamp()
        )
        # Roteiro e corte por duração não estão no sidecar: ficam desconhecidos
        # e a flag marca o registro como parcial, sem virar "vazio" fingido.
        assert job.script == ""
        assert job.block_seconds == 0
        assert job.recovered is True

    def test_nao_duplica_job_que_ja_tem_meta(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # O histórico normal tem precedência: o mesmo job não pode aparecer
        # duas vezes nem perder o script que o meta registra de verdade.
        out_root = tmp_path / "out" / "web"
        job_dir = out_root / "com-meta"
        job_dir.mkdir(parents=True)
        (job_dir / "narracao.wav").write_bytes(b"RIFF")
        (job_dir / "narracao.provenance.json").write_text(
            json.dumps({"voice_name": "eu", "tone": "calmo"}), encoding="utf-8"
        )
        (job_dir / "job.meta.json").write_text(
            json.dumps(
                {
                    "id": "com-meta",
                    "kind": "narrate",
                    "voice": "eu",
                    "script": "Texto real.",
                    "result": {"mp3": "/api/files/com-meta/mp3"},
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(web, "_OUT_ROOT", out_root)
        monkeypatch.setattr(web, "_DEFAULT_DATA_DIR", tmp_path / "vozes")

        fresh = web._AppState()
        assert web._restore_history(fresh) == 1
        assert web._restore_history_from_provenance(fresh) == 0

        job = fresh.get_job("com-meta")
        assert job is not None
        assert job.script == "Texto real."
        assert job.recovered is False

    def test_sidecar_incompleto_ou_corrompido_ignorado(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Fail closed: sem áudio não há o que tocar; sem JSON válido ou sem voz
        # identificada não há como reconstruir. Nada disso quebra o startup.
        out_root = tmp_path / "out" / "web"

        sem_wav = out_root / "sem-wav"
        sem_wav.mkdir(parents=True)
        (sem_wav / "narracao.provenance.json").write_text(
            json.dumps({"voice_name": "eu"}), encoding="utf-8"
        )

        corrompido = out_root / "corrompido"
        corrompido.mkdir(parents=True)
        (corrompido / "narracao.wav").write_bytes(b"RIFF")
        (corrompido / "narracao.provenance.json").write_text(
            "{nao é json", encoding="utf-8"
        )

        sem_voz = out_root / "sem-voz"
        sem_voz.mkdir(parents=True)
        (sem_voz / "narracao.wav").write_bytes(b"RIFF")
        (sem_voz / "narracao.provenance.json").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(web, "_OUT_ROOT", out_root)
        monkeypatch.setattr(web, "_DEFAULT_DATA_DIR", tmp_path / "vozes")

        fresh = web._AppState()
        assert web._restore_history_from_provenance(fresh) == 0
        for job_id in ("sem-wav", "corrompido", "sem-voz"):
            assert fresh.get_job(job_id) is None

    def test_api_history_expoe_a_flag_recovered(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        # A interface distingue "roteiro vazio" de "roteiro não registrado":
        # para isso o endpoint precisa expor a flag de registro parcial.
        _seed_voice(client, make_wav)
        job_id = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Olá mundo."}
        ).json()["job_id"]
        _wait_for_job(client, job_id)

        jobs = {j["id"]: j for j in client.get("/api/history").json()["jobs"]}
        assert jobs[job_id]["recovered"] is False


class TestPreview:
    """Pré-escuta: mesmo pipeline real, só que com o trecho curto."""

    def test_preview_narra_so_a_primeira_frase(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        resp = client.post(
            "/api/preview",
            json={
                "voice": "eu",
                "text": "Primeira frase da pré-escuta. Segunda frase não deve aparecer.",
                "tone": "dramatico",
                "speed": 1.2,
            },
        )
        assert resp.status_code == 200
        d = resp.json()
        # É a economia que torna a pré-escuta viável: só o começo é sintetizado.
        assert d["text"] == "Primeira frase da pré-escuta."
        assert "Segunda frase" not in d["text"]

        job = _wait_for_job(client, d["job_id"])
        assert job["status"] == "done"
        assert job["kind"] == "preview"
        assert job["tone"] == "dramatico"
        assert client.get(f"/api/files/{d['job_id']}/mp3").status_code == 200

    def test_preview_nao_entra_no_historico(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        # Pré-escuta é efêmera: poluiria o histórico a cada tom testado.
        _seed_voice(client, make_wav)
        d = client.post(
            "/api/preview", json={"voice": "eu", "text": "Frase única de teste."}
        ).json()
        _wait_for_job(client, d["job_id"])

        hist = client.get("/api/history").json()["jobs"]
        assert all(h["id"] != d["job_id"] for h in hist)

    def test_preview_nao_pula_a_fila(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        make_wav: Callable[..., Path],
    ) -> None:
        """Pré-escuta não é atalho do pool: espera a narração em execução."""
        gate = _GateSynth(FakeSynthesizer())
        monkeypatch.setattr(web._state, "synthesizer", gate)
        _seed_voice(client, make_wav)

        narrate = client.post(
            "/api/narrate", json={"voice": "eu", "text": "Um.\n\nDois."}
        ).json()
        assert gate.entered.wait(timeout=5.0)  # narração ocupou o único worker

        preview = client.post(
            "/api/preview", json={"voice": "eu", "text": "Frase curta."}
        ).json()
        assert preview["queue_ahead"] == 1
        assert client.get(f"/api/jobs/{preview['job_id']}").json()["status"] == "queued"

        gate.gate.set()
        assert _wait_for_job(client, narrate["job_id"])["status"] == "done"
        assert _wait_for_job(client, preview["job_id"])["status"] == "done"

    def test_preview_voz_desconhecida_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        # O gate de consentimento do DOMÍNIO decide, não o select do browser.
        _seed_voice(client, make_wav)
        r = client.post("/api/preview", json={"voice": "nao-existe", "text": "Frase."})
        assert r.status_code == 400

    def test_preview_tom_invalido_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        r = client.post(
            "/api/preview", json={"voice": "eu", "text": "Frase.", "tone": "rage"}
        )
        assert r.status_code == 400

    def test_preview_velocidade_invalida_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        r = client.post(
            "/api/preview", json={"voice": "eu", "text": "Frase.", "speed": 99.0}
        )
        assert r.status_code == 400

    def test_preview_branco_400(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        _seed_voice(client, make_wav)
        r = client.post("/api/preview", json={"voice": "eu", "text": "   "})
        assert r.status_code == 400

    def test_preview_consumo_rate_limit(
        self, client: TestClient, make_wav: Callable[..., Path]
    ) -> None:
        # Pré-escuta é uma síntese real sobre a voz do usuário, então paga o
        # mesmo rate limit: não é um buraco no limite.
        from voice_clone.security import VoiceRateLimiter

        _seed_voice(client, make_wav)
        web._state.limiter = VoiceRateLimiter(
            max_events=1,
            window_seconds=60.0,
            state_path=web._state.store.root / ".ratelimit.json",
        )

        first = client.post("/api/preview", json={"voice": "eu", "text": "Oi."})
        assert first.status_code == 200
        _wait_for_job(client, first.json()["job_id"])

        second = client.post("/api/preview", json={"voice": "eu", "text": "Oi."})
        assert second.status_code == 429
