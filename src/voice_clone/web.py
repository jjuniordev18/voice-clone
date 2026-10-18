"""Módulo web, interface local estilo SaaS sobre o domínio já testado.

FastAPI + uma página HTML polida (servida de `static/index.html`). Reaproveita
o domínio validado inteiro em vez de reimplementá-lo:

- gate de consentimento no domínio (`VoiceStore.require_consent`), re-aplicado
  aqui e não só escondido no form;
- validação por magic-bytes (`validate_reference_audio`) no upload;
- rate limit persistente (`VoiceRateLimiter`);
- fila retomável (`NarrationQueue`) + exportação wav/mp3/SRT/proveniência;
- motor real `XTTSSynthesizer` (ou `FakeSynthesizer` via `VOICE_CLONE_ENGINE=fake`
  para testar a interface sem carregar o modelo).

A síntese em CPU demora minutos, então roda numa thread de fundo. O browser
consulta periodicamente `/api/jobs/{id}` para acompanhar o progresso, em vez de
travar uma requisição HTTP por minutos.

Segurança da fronteira: consentimento, rate limit e validação são re-executados
no servidor. O que vem do browser é só intenção; o domínio decide.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from pydub import AudioSegment

from voice_clone.export import TONE_PRESETS, export_narration
from voice_clone.narration import (
    NarrationCancelledError,
    NarrationQueue,
    preview_script,
    split_blocks,
)
from voice_clone.security import (
    RateLimitExceededError,
    ValidationError,
    VoiceRateLimiter,
    validate_reference_audio,
    validate_script,
)
from voice_clone.synthesis import (
    FakeSynthesizer,
    Synthesizer,
    XTTSSynthesizer,
    _ensure_vendored_ffmpeg_on_path,
)
from voice_clone.voice_profile import ConsentRequiredError, VoiceStore

__all__ = ["app", "main"]

_DEFAULT_DATA_DIR = Path("data") / "vozes"
_OUT_ROOT = Path("out") / "web"
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # casa com o limite de validate_reference_audio
_MIN_SPEED, _MAX_SPEED = 0.25, 4.0

# Tamanho da pré-escuta. ~160 caracteres ≈ 20 s de fala (7,75 chars/s medidos no
# motor real), o suficiente para julgar tom e velocidade e curto o bastante para
# não custar minutos de CPU a cada experimento.
_PREVIEW_MAX_CHARS = 160


def _make_synthesizer() -> Synthesizer:
    """Motor selecionável por env: `fake` permite testar a UI sem ML."""
    engine = os.environ.get("VOICE_CLONE_ENGINE", "xtts").strip().lower()
    return FakeSynthesizer() if engine == "fake" else XTTSSynthesizer()


# --------------------------------------------------------------------- Jobs
@dataclass
class _Job:
    """Estado de uma narração em background (polling pelo browser)."""

    id: str
    dir: Path
    # `preview` é pré-escuta curta: não entra no histórico nem nos downloads.
    kind: Literal["narrate", "preview"] = "narrate"
    status: Literal["queued", "running", "paused", "done", "cancelled", "error"] = (
        "queued"
    )
    total_blocks: int = 0
    completed_blocks: int = 0
    started_at: float = field(default_factory=time.time)
    message: str = "na fila"
    result: dict[str, Any] | None = None
    error: str | None = None
    # Parâmetros originais (guardados para permitir "refazer só um bloco").
    voice: str = ""
    script: str = ""
    speed: float = 1.0
    paragraph_pause: int = 0
    tone: str = "neutro"
    block_seconds: int = 0
    # Jobs recuperados do sidecar de proveniência têm metadado parcial: o texto
    # do roteiro e o corte por duração não estão gravados lá.
    recovered: bool = False
    # Controle cooperativo: cancelamento/pausa entre blocos.
    cancel_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    # Evita duas operações (narração + refazer-bloco) simultâneas no mesmo job.
    busy_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def elapsed_seconds(self) -> float:
        return round(time.time() - self.started_at, 1)


class _ProgressSynth:
    """Proxy que incrementa o progresso do job a cada bloco narrado.

    Satisfaz o Protocol `Synthesizer`, então a `NarrationQueue` não percebe a
    contagem; ela acontece por efeito colateral controlado.
    """

    def __init__(self, inner: Synthesizer, job: _Job) -> None:
        self._inner = inner
        self._job = job

    def synthesize(
        self,
        text: str,
        *,
        voice_name: str,
        reference_audios: Sequence[Path],
    ) -> AudioSegment:
        seg = self._inner.synthesize(
            text, voice_name=voice_name, reference_audios=reference_audios
        )
        self._job.completed_blocks += 1
        self._job.message = (
            f"narrando bloco {self._job.completed_blocks}/{self._job.total_blocks}"
        )
        return seg


class _JobControl:
    """Implementa o Protocol `NarrationControl` para um job.

    Chamado pelo domínio antes de narrar cada bloco: pausa (aguarda) ou cancela
    (levanta `NarrationCancelledError`). A granularidade é entre blocos: não é
    possível interromper uma chamada de síntese no meio.
    """

    def __init__(self, job: _Job) -> None:
        self._job = job

    def before_block(self, index: int) -> None:
        job = self._job
        if job.cancel_event.is_set():
            raise NarrationCancelledError(f"cancelado antes do bloco {index}")
        # Pausa cooperativa: aguarda até retomar ou cancelar.
        while job.pause_event.is_set():
            if job.cancel_event.is_set():
                raise NarrationCancelledError(f"cancelado durante a pausa no bloco {index}")
            job.status = "paused"
            job.message = f"pausado antes do bloco {index + 1}/{job.total_blocks}"
            time.sleep(0.2)
        if job.status == "paused":
            job.status = "running"


# ------------------------------------------------------------------- Pool
# Uma tarefa = job + trabalho a executar; `None` é o sentinela de parada.
#
# A síntese em CPU satura com poucas narrações simultâneas (cada XTTS usa todos
# os núcleos), então as tarefas ficam numa fila consumida por um pool limitado.
_Task = tuple[_Job, Callable[[], None]]

_MAX_WORKERS_CAP = 4


def _max_workers_from_env() -> int:
    """Tamanho do pool, restrito a [1, 4]: a CPU local não aguenta mais."""
    try:
        requested = int(os.environ.get("VOICE_CLONE_MAX_WORKERS", "1"))
    except ValueError:
        return 1
    return max(1, min(requested, _MAX_WORKERS_CAP))


def _worker_loop(task_queue: Queue[_Task | None]) -> None:
    """Executa tarefas até receber o sentinela `None` (parada limpa)."""
    while True:
        task = task_queue.get()
        try:
            if task is None:
                return
            job, run = task
            try:
                run()
            except Exception:  # pragma: no cover (o _run_* já captura o erro)
                job.status = "error"
                job.error = "falha inesperada no executor"
        finally:
            task_queue.task_done()


class _AppState:
    """Compartilhado entre threads: store, motor, limitador, jobs e o pool."""

    def __init__(self) -> None:
        self.store = VoiceStore(root=_DEFAULT_DATA_DIR)
        self.synthesizer = _make_synthesizer()
        self.limiter = VoiceRateLimiter(
            max_events=30, window_seconds=60.0, state_path=self.store.root / ".ratelimit.json"
        )
        self.jobs: dict[str, _Job] = {}
        self.jobs_lock = threading.Lock()
        self.max_workers = _max_workers_from_env()
        self.task_queue: Queue[_Task | None] = Queue()

    def new_job(self, kind: Literal["narrate", "preview"] = "narrate") -> _Job:
        job_id = uuid.uuid4().hex[:12]
        job = _Job(id=job_id, dir=_OUT_ROOT / job_id, kind=kind)
        with self.jobs_lock:
            self.jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> _Job | None:
        with self.jobs_lock:
            return self.jobs.get(job_id)

    def enqueue(self, job: _Job, run: Callable[[], None]) -> int:
        """Enfileira trabalho no pool. Devolve quantos jobs estão na frente."""
        self.task_queue.put((job, run))
        with self.jobs_lock:
            # Quem ocupa o pool (rodando/pausado) também está "na frente".
            busy = sum(
                1
                for j in self.jobs.values()
                if j.status in {"queued", "running", "paused"}
            )
        # `busy` inclui o próprio job (ainda com status "queued").
        ahead = max(0, busy - 1)
        job.message = "na fila" if ahead == 0 else f"na fila ({ahead} na frente)"
        return ahead

    def restore_job(self, job: _Job) -> None:
        """Reinsere um job vindo do histórico em disco (sem sobrescrever)."""
        with self.jobs_lock:
            self.jobs.setdefault(job.id, job)


_state = _AppState()


# ---------------------------------------------------------------- Histórico
# Cada narração concluída grava um resumo em disco, e o lifespan o recarrega no
# startup, então o histórico sobrevive a reiniciar o servidor.
_JOB_META_NAME = "job.meta.json"
_PROV_NAME = "narracao.provenance.json"
_HISTORY_LIMIT = 50


def _write_job_meta(job: _Job) -> None:
    """Persiste o resumo do job. Best-effort: nunca derruba narração concluída."""
    if job.kind != "narrate":
        return  # pré-escuta é efêmera: poluiria o histórico a cada teste de tom
    meta = {
        "id": job.id,
        "kind": job.kind,
        "voice": job.voice,
        "script": job.script,
        "speed": job.speed,
        "paragraph_pause": job.paragraph_pause,
        "tone": job.tone,
        "block_seconds": job.block_seconds,
        "total_blocks": job.total_blocks,
        "completed_blocks": job.completed_blocks,
        "started_at": job.started_at,
        "finished_at": time.time(),
        "duration_ms": (job.result or {}).get("duration_ms"),
        "result": job.result,
    }
    try:
        job.dir.mkdir(parents=True, exist_ok=True)
        (job.dir / _JOB_META_NAME).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass  # histórico é conveniência, não requisito de correção


def _restore_history(state: _AppState) -> int:
    """Recarrega do disco os jobs concluídos de execuções anteriores."""
    if not _OUT_ROOT.is_dir():
        return 0
    restored = 0
    for meta_path in _OUT_ROOT.glob(f"*/{_JOB_META_NAME}"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue
        job_id = str(meta.get("id") or meta_path.parent.name)
        if state.get_job(job_id) is not None:
            continue
        if meta.get("kind", "narrate") != "narrate":
            continue  # pré-escutas são efêmeras: não viram histórico
        if not meta.get("result"):
            continue  # só interessa o que terminou de verdade
        try:
            job = _Job(
                id=job_id,
                dir=meta_path.parent,
                kind="narrate",
                status="done",
                total_blocks=int(meta.get("total_blocks", 0)),
                completed_blocks=int(meta.get("completed_blocks", 0)),
                started_at=float(meta.get("started_at", time.time())),
                message="concluído (histórico)",
                result=meta["result"],
                voice=str(meta.get("voice", "")),
                script=str(meta.get("script", "")),
                speed=float(meta.get("speed", 1.0)),
                paragraph_pause=int(meta.get("paragraph_pause", 0)),
                tone=str(meta.get("tone", "neutro")),
                block_seconds=int(meta.get("block_seconds", 0)),
            )
        except (TypeError, ValueError):
            continue  # meta corrompido: ignora em vez de quebrar o startup
        state.restore_job(job)
        restored += 1
    return restored


def _restore_history_from_provenance(state: _AppState) -> int:
    """Recupera jobs antigos que só têm o sidecar de proveniência.

    Jobs criados antes de o histórico existir gravam os fatos da síntese no
    `narracao.provenance.json` (voz, tom, velocidade, data, blocos e duração),
    então reler esse sidecar recupera dado real, não inventado. O que o sidecar
    não registra (o texto do roteiro e o corte por duração) segue desconhecido:
    o job sai marcado como `recovered` e a interface diz isso na tela.
    """
    if not _OUT_ROOT.is_dir():
        return 0
    restored = 0
    for prov_path in _OUT_ROOT.glob(f"*/{_PROV_NAME}"):
        job_dir = prov_path.parent
        if (job_dir / _JOB_META_NAME).is_file():
            continue  # já coberto pelo histórico normal acima
        job_id = job_dir.name
        if state.get_job(job_id) is not None:
            continue
        if not (job_dir / "narracao.wav").is_file():
            continue  # sem áudio não há o que tocar nem baixar
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            if not isinstance(prov, dict) or not prov.get("voice_name"):
                continue  # sidecar incompleto: não identifica a voz
            blocks = int(prov.get("block_count") or 0)
            tone = str(prov.get("tone") or "neutro")
            job = _Job(
                id=job_id,
                dir=job_dir,
                kind="narrate",
                status="done",
                total_blocks=blocks,
                completed_blocks=blocks,
                started_at=_parse_iso_timestamp(str(prov.get("timestamp", ""))),
                message="concluído (histórico)",
                voice=str(prov["voice_name"]),
                script="",
                speed=float(prov.get("speed", 1.0)),
                paragraph_pause=int(prov.get("paragraph_pause_ms") or 0),
                tone=tone,
                # O sidecar não grava o corte por duração; é a flag `recovered`
                # que sinaliza que o resto do registro também é parcial.
                block_seconds=0,
                recovered=True,
                result={
                    "wav": f"/api/files/{job_id}/wav",
                    "mp3": f"/api/files/{job_id}/mp3",
                    "srt": f"/api/files/{job_id}/srt",
                    "provenance": f"/api/files/{job_id}/provenance",
                    "duration_ms": prov.get("duration_ms"),
                    "block_count": blocks,
                    "tone": tone,
                },
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue  # sidecar corrompido: ignora em vez de quebrar o startup
        state.restore_job(job)
        restored += 1
    return restored


def _parse_iso_timestamp(value: str) -> float:
    """Converte o timestamp ISO do sidecar em epoch; sem data válida, agora."""
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return time.time()


# ----------------------------------------------------------------- Startup
@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Bootstrap, histórico e pool no startup; parada limpa no shutdown."""
    # Bootstrap: licença CPML (já aceita) + FFmpeg compartilhado no PATH, para o
    # torchcodec (carga do modelo) e o pydub (mp3/atempo da exportação).
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    _ensure_vendored_ffmpeg_on_path()
    _OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _restore_history(_state)
    # Jobs anteriores à persistência: recuperados do sidecar de proveniência.
    _restore_history_from_provenance(_state)

    # Pool limitado: 1 worker por padrão (CPU local satura com uma síntese).
    workers = [
        threading.Thread(
            target=_worker_loop,
            args=(_state.task_queue,),
            daemon=True,
            name=f"voice-clone-worker-{i}",
        )
        for i in range(_state.max_workers)
    ]
    for worker in workers:
        worker.start()

    # Pré-carrega o modelo em thread de fundo: quando o usuário terminar de
    # digitar o roteiro, o motor já está pronto (evita ~40-75s na 1ª narração).
    if isinstance(_state.synthesizer, XTTSSynthesizer) and not _state.synthesizer.loaded:
        threading.Thread(target=_state.synthesizer.warmup, daemon=True).start()
    yield
    # Shutdown: sinaliza cada worker e espera saírem (não vaza thread).
    for _ in workers:
        _state.task_queue.put(None)
    for worker in workers:
        worker.join(timeout=5.0)


app = FastAPI(title="Voice Clone", version="0.1.0", lifespan=_lifespan)


# ------------------------------------------------------------- Schemas API
class NarrateIn(BaseModel):
    voice: str = Field(min_length=1)
    text: str = Field(min_length=1)
    speed: float = 1.0
    paragraph_pause: int = 0
    tone: str = "neutro"
    block_seconds: int = 0  # 0 = por parágrafo; 60/120 = ~1/2 minuto por bloco


class PreviewIn(BaseModel):
    voice: str = Field(min_length=1)
    text: str = Field(min_length=1)
    speed: float = 1.0
    tone: str = "neutro"


# ------------------------------------------------------------------ Rotas
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = _STATIC_DIR / "index.html"
    if not html.is_file():
        raise HTTPException(500, "index.html ausente")
    return HTMLResponse(html.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    engine = "fake" if isinstance(_state.synthesizer, FakeSynthesizer) else "xtts"
    return {
        "engine": engine,
        "model_loaded": bool(getattr(_state.synthesizer, "loaded", True)),
        "ffmpeg_ok": shutil.which("ffmpeg") is not None,
        "voice_count": len(_state.store.list_voices()),
    }


@app.get("/api/voices")
def api_list_voices() -> dict[str, Any]:
    out = []
    for p in _state.store.list_voices():
        out.append(
            {
                "name": p.name,
                "consent_scope": p.consent_scope,
                "consent_timestamp": p.consent_timestamp,
                "reference_count": len(p.reference_audios),
            }
        )
    return {"voices": out}


@app.post("/api/voices")
async def api_add_voice(
    name: str = Form(...),
    consent: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    # Consentimento precisa vir explícito ("true"/"on"/"1"), nunca implícito.
    if consent.strip().lower() not in {"true", "on", "1", "yes"}:
        raise HTTPException(400, "consentimento obrigatório: marque a caixa para registrar a voz")
    if not files:
        raise HTTPException(400, "envie pelo menos um áudio de referência")

    tmpdir = Path(tempfile.mkdtemp(prefix="vc_upload_"))
    saved: list[Path] = []
    try:
        for upload in files:
            # Nome de arquivo saneado (só o basename); a validação é por magic-bytes.
            raw_name = Path(upload.filename or "ref.wav").name
            dest = tmpdir / raw_name
            size = 0
            with dest.open("wb") as fh:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > _MAX_UPLOAD_BYTES:
                        raise HTTPException(400, f"{raw_name} excede o limite de 50MB")
                    fh.write(chunk)
            # Valida por conteúdo (magic-bytes) na fronteira, antes do domínio.
            validate_reference_audio(dest)
            saved.append(dest)

        profile = _state.store.add_voice(name=name, audios=saved, consent=True)
    except ValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    return {
        "voice": {
            "name": profile.name,
            "consent_scope": profile.consent_scope,
            "consent_timestamp": profile.consent_timestamp,
            "reference_count": len(profile.reference_audios),
        }
    }


def _run_narrate(
    job: _Job,
    *,
    voice: str,
    text: str,
    speed: float,
    paragraph_pause: int,
    tone: str,
    block_seconds: int,
) -> None:
    """Worker de fundo: narrar e exportar. Nunca deixa erro vazar pra thread."""
    try:
        job.status = "running"
        loaded = bool(getattr(_state.synthesizer, "loaded", True))
        job.message = "iniciando" if loaded else "carregando o motor"
        # Gate de consentimento no domínio, dentro do worker (fonte de verdade).
        profile = _state.store.require_consent(voice)
        ref_paths = tuple(
            _state.store.root / profile.name / fname for fname in profile.reference_audios
        )

        proxy = _ProgressSynth(_state.synthesizer, job)
        queue = NarrationQueue(out_dir=job.dir / "blocks", synthesizer=proxy)
        blocks = queue.narrate(
            script=text,
            voice_name=profile.name,
            reference_audios=ref_paths,
            split_target_seconds=block_seconds,
            control=_JobControl(job),
        )

        if job.cancel_event.is_set():
            raise NarrationCancelledError("cancelado antes da exportação")

        job.message = "exportando wav/mp3/SRT/proveniência"
        result = export_narration(
            blocks,
            job.dir / "narracao",
            voice_name=profile.name,
            speed=speed,
            paragraph_pause_ms=paragraph_pause,
            tone=tone,
        )
        job.result = {
            "wav": f"/api/files/{job.id}/wav",
            "mp3": f"/api/files/{job.id}/mp3",
            "srt": f"/api/files/{job.id}/srt",
            "provenance": f"/api/files/{job.id}/provenance",
            "duration_ms": _read_prov_duration(result.provenance_path),
            "block_count": len(blocks),
            "tone": tone,
        }
        job.status = "done"
        job.message = "concluído"
        _write_job_meta(job)  # persiste para o histórico sobreviver ao reinício
    except NarrationCancelledError as exc:
        job.status, job.message = "cancelled", str(exc)
    except ConsentRequiredError as exc:
        job.status, job.error = "error", str(exc)
    except ValidationError as exc:
        job.status, job.error = "error", str(exc)
    except Exception as exc:  # pragma: no cover (defesa contra falha inesperada)
        job.status, job.error = "error", f"falha inesperada: {exc}"


def _read_prov_duration(path: Path) -> int | None:
    """Lê `duration_ms` do sidecar de proveniência (best-effort)."""
    try:
        return int(json.loads(path.read_text(encoding="utf-8")).get("duration_ms", 0))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None


def _run_regenerate_block(job: _Job, index: int) -> None:
    """Worker de fundo: re-narrar um bloco (aproveitando os demais) e re-exportar.

    `drop_block` invalida só o bloco pedido; o manifest reaproveita os demais,
    então a síntese cara acontece apenas para o bloco refeito.
    """
    try:
        job.status = "running"
        job.message = f"re-narrando o bloco {index + 1}"
        profile = _state.store.require_consent(job.voice)
        ref_paths = tuple(
            _state.store.root / profile.name / fname for fname in profile.reference_audios
        )
        proxy = _ProgressSynth(_state.synthesizer, job)
        queue = NarrationQueue(out_dir=job.dir / "blocks", synthesizer=proxy)
        # Invalida só este bloco; os demais são reaproveitados pelo manifest.
        queue.drop_block(index)
        blocks = queue.narrate(
            script=job.script,
            voice_name=profile.name,
            reference_audios=ref_paths,
            split_target_seconds=job.block_seconds,
            control=_JobControl(job),
        )
        if job.cancel_event.is_set():
            raise NarrationCancelledError("cancelado antes da exportação")

        job.message = "exportando wav/mp3/SRT/proveniência"
        result = export_narration(
            blocks,
            job.dir / "narracao",
            voice_name=profile.name,
            speed=job.speed,
            paragraph_pause_ms=job.paragraph_pause,
            tone=job.tone,
        )
        job.result = {
            "wav": f"/api/files/{job.id}/wav",
            "mp3": f"/api/files/{job.id}/mp3",
            "srt": f"/api/files/{job.id}/srt",
            "provenance": f"/api/files/{job.id}/provenance",
            "duration_ms": _read_prov_duration(result.provenance_path),
            "block_count": len(blocks),
            "tone": job.tone,
        }
        job.status = "done"
        job.message = f"bloco {index + 1} re-narrado ✓"
        _write_job_meta(job)  # atualiza o histórico com o bloco refeito
    except NarrationCancelledError as exc:
        job.status, job.message = "cancelled", str(exc)
    except (ConsentRequiredError, ValidationError) as exc:
        job.status, job.error = "error", str(exc)
    except Exception as exc:  # pragma: no cover (defesa contra falha inesperada)
        job.status, job.error = "error", f"falha inesperada: {exc}"
    finally:
        job.busy_lock.release()


@app.post("/api/narrate")
def api_narrate(payload: NarrateIn) -> dict[str, Any]:
    try:
        # Validações de fronteira: falha rápida antes de enfileirar.
        text = validate_script(payload.text)
        if not (_MIN_SPEED <= payload.speed <= _MAX_SPEED):
            raise ValidationError(f"velocidade fora de [{_MIN_SPEED}, {_MAX_SPEED}]")
        if payload.paragraph_pause < 0:
            raise ValidationError("pausa entre parágrafos não pode ser negativa")
        if payload.tone not in TONE_PRESETS:
            raise ValidationError(
                f"tom desconhecido: {payload.tone!r}, use um de {sorted(TONE_PRESETS)}"
            )
        if payload.block_seconds < 0 or (
            payload.block_seconds > 0 and payload.block_seconds < 10
        ):
            raise ValidationError(
                "corte por tempo inválido: use 0 (por parágrafo) ou ≥10 segundos"
            )
        # Gate de consentimento no domínio (não confia no select do browser).
        profile = _state.store.require_consent(payload.voice)
        # Rate limit persistente por voz.
        _state.limiter.check_and_record(profile.name)
    except RateLimitExceededError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ConsentRequiredError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(400, str(exc)) from exc

    job = _state.new_job()
    job.voice, job.script = payload.voice, text
    job.speed, job.paragraph_pause = payload.speed, payload.paragraph_pause
    job.tone, job.block_seconds = payload.tone, payload.block_seconds
    job.total_blocks = len(split_blocks(text, target_seconds=payload.block_seconds))

    def _work() -> None:
        _run_narrate(
            job,
            voice=payload.voice,
            text=text,
            speed=payload.speed,
            paragraph_pause=payload.paragraph_pause,
            tone=payload.tone,
            block_seconds=payload.block_seconds,
        )

    # Enfileira no pool limitado: N narrações simultâneas disputariam a CPU e
    # todas ficariam mais lentas.
    ahead = _state.enqueue(job, _work)
    return {"job_id": job.id, "queue_ahead": ahead}


@app.post("/api/preview")
def api_preview(payload: PreviewIn) -> dict[str, Any]:
    """Pré-escuta curta da 1ª frase, com o tom e a velocidade escolhidos.

    A síntese em CPU custa minutos, então experimentar 6 tons num roteiro longo
    é inviável. Aqui narramos só o começo (~20 s) pelo mesmo pipeline real.

    Aplica a mesma validação da narração: consentimento no domínio, rate limit
    persistente, tom e velocidade; só o trecho escolhido muda.
    """
    try:
        text = validate_script(payload.text)
        preview_text = preview_script(text, max_chars=_PREVIEW_MAX_CHARS)
        if not preview_text:
            raise ValidationError("o roteiro não tem texto para pré-escutar")
        if not (_MIN_SPEED <= payload.speed <= _MAX_SPEED):
            raise ValidationError(f"velocidade fora de [{_MIN_SPEED}, {_MAX_SPEED}]")
        if payload.tone not in TONE_PRESETS:
            raise ValidationError(
                f"tom desconhecido: {payload.tone!r}, use um de {sorted(TONE_PRESETS)}"
            )
        # Mesmo gate de consentimento + rate limit da narração real.
        profile = _state.store.require_consent(payload.voice)
        _state.limiter.check_and_record(profile.name)
    except RateLimitExceededError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ConsentRequiredError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(400, str(exc)) from exc

    job = _state.new_job(kind="preview")
    job.voice, job.script, job.speed = payload.voice, preview_text, payload.speed
    job.tone = payload.tone
    job.total_blocks = 1  # um bloco só: é o trecho curto, não o roteiro

    def _work() -> None:
        _run_narrate(
            job,
            voice=payload.voice,
            text=preview_text,
            speed=payload.speed,
            paragraph_pause=0,  # pré-escuta: nada de pausa entre parágrafos
            tone=payload.tone,
            block_seconds=0,
        )

    ahead = _state.enqueue(job, _work)
    return {
        "job_id": job.id,
        "text": preview_text,
        "chars": len(preview_text),
        "queue_ahead": ahead,
    }


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> dict[str, Any]:
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    return {
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "total_blocks": job.total_blocks,
        "completed_blocks": job.completed_blocks,
        "elapsed_seconds": job.elapsed_seconds,
        "message": job.message,
        "result": job.result,
        "error": job.error,
        "tone": job.tone,
        "block_seconds": job.block_seconds,
        "can_cancel": job.status in {"queued", "running", "paused"},
        "can_pause": job.status in {"queued", "running"},
        "can_resume": job.status == "paused",
    }


@app.get("/api/history")
def api_history() -> dict[str, Any]:
    """Narrações concluídas, inclusive as de execuções anteriores.

    Os jobs são carregados do disco no startup (`_restore_history`), então o
    histórico sobrevive a reiniciar o servidor. Pré-escutas ficam de fora.
    """
    with _state.jobs_lock:
        jobs = [
            j
            for j in _state.jobs.values()
            if j.kind == "narrate" and j.status == "done" and j.result
        ]
    jobs.sort(key=lambda j: j.started_at, reverse=True)

    return {
        "jobs": [
            {
                "id": j.id,
                "voice": j.voice,
                "excerpt": j.script.strip()[:120],
                "recovered": j.recovered,
                "tone": j.tone,
                "block_seconds": j.block_seconds,
                "block_count": (j.result or {}).get("block_count"),
                "duration_ms": (j.result or {}).get("duration_ms"),
                "started_at": j.started_at,
                "wav": f"/api/files/{j.id}/wav",
                "mp3": f"/api/files/{j.id}/mp3",
                "srt": f"/api/files/{j.id}/srt",
                "provenance": f"/api/files/{j.id}/provenance",
            }
            for j in jobs[:_HISTORY_LIMIT]
        ]
    }


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    """Pede cancelamento cooperativo (toma efeito entre blocos)."""
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    if job.status not in {"queued", "running", "paused"}:
        raise HTTPException(409, f"job não está em execução (estado: {job.status})")
    job.cancel_event.set()
    # Desbloqueia um worker pausado para que ele perceba o cancelamento.
    job.pause_event.clear()
    job.message = "cancelando…"
    return {"job_id": job.id, "status": job.status}


@app.post("/api/jobs/{job_id}/pause")
def api_job_pause(job_id: str) -> dict[str, Any]:
    """Pausa a narração (toma efeito antes do próximo bloco)."""
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    if job.status not in {"queued", "running"}:
        raise HTTPException(409, f"não é pausável (estado: {job.status})")
    job.pause_event.set()
    return {"job_id": job.id, "status": job.status}


@app.post("/api/jobs/{job_id}/resume")
def api_job_resume(job_id: str) -> dict[str, Any]:
    """Retoma uma narração pausada."""
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    if job.status != "paused":
        raise HTTPException(409, f"não está pausado (estado: {job.status})")
    job.pause_event.clear()
    return {"job_id": job.id, "status": job.status}


@app.post("/api/jobs/{job_id}/blocks/{index}/regenerate")
def api_regenerate_block(job_id: str, index: int) -> dict[str, Any]:
    """Re-narrar só o bloco `index` (aproveitando os demais) e re-exportar."""
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    if job.status not in {"done", "cancelled"}:
        raise HTTPException(
            409, f"só é permitido refazer um bloco com o job concluído (estado: {job.status})"
        )
    if index < 0 or index >= max(1, job.total_blocks):
        raise HTTPException(404, f"bloco {index} inexistente (0..{job.total_blocks - 1})")
    # Evita dois refazeres (ou refazer + narração) simultâneos no mesmo job.
    if not job.busy_lock.acquire(blocking=False):
        raise HTTPException(409, "outra operação em andamento neste job")

    job.status, job.message = "running", f"re-narrando o bloco {index + 1}"
    job.error = None
    job.completed_blocks = max(0, job.total_blocks - 1)  # 1 bloco a refazer
    job.cancel_event.clear()
    job.pause_event.clear()

    def _redo() -> None:
        _run_regenerate_block(job, index)

    _state.enqueue(job, _redo)  # mesmo pool limitado da narração
    return {"job_id": job.id, "block": index}


@app.get("/api/tones")
def api_tones() -> dict[str, Any]:
    """Lista os presets de tom disponíveis (para o select da UI)."""
    return {
        "tones": [
            {
                "key": p.key,
                "label": p.label,
                "description": p.description,
                "pitch": p.pitch,
                "speed": p.speed,
            }
            for p in TONE_PRESETS.values()
        ]
    }


@app.get("/api/jobs/{job_id}/blocks")
def api_job_blocks(job_id: str) -> dict[str, Any]:
    """Lista os blocos prontos de um job (índice, texto, duração)."""
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")
    queue = NarrationQueue(out_dir=job.dir / "blocks", synthesizer=_state.synthesizer)
    entries = queue.load_manifest_blocks(
        script=job.script, voice_name=job.voice, split_target_seconds=job.block_seconds
    )
    return {
        "blocks": [
            {
                "index": e["index"],
                "text": e["text"],
                "duration_ms": e["duration_ms"],
                "audio": f"/api/files/{job_id}/block?index={e['index']}",
            }
            for e in entries
        ]
    }


@app.post("/api/warmup")
def api_warmup() -> dict[str, Any]:
    """Pré-carrega o modelo em background (UI pode chamar ao abrir)."""
    if not isinstance(_state.synthesizer, XTTSSynthesizer):
        return {"engine": "fake", "model_loaded": True}
    if not _state.synthesizer.loaded:
        threading.Thread(target=_state.synthesizer.warmup, daemon=True).start()
    return {"engine": "xtts", "model_loaded": _state.synthesizer.loaded}


_KIND_FILES = {
    "wav": ("narracao.wav", "audio/wav"),
    "mp3": ("narracao.mp3", "audio/mpeg"),
    "srt": ("narracao.srt", "application/x-subrip"),
    "provenance": ("narracao.provenance.json", "application/json"),
}


@app.get("/api/files/{job_id}/{kind}")
def api_file(job_id: str, kind: str, index: int | None = None) -> FileResponse:
    job = _state.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job não encontrado")

    # Bloco individual: /api/files/{job_id}/block?index=N, só WAVs de bloco.
    if kind == "block":
        if index is None or index < 0 or index >= max(1, job.total_blocks):
            raise HTTPException(404, "bloco inválido")
        path = job.dir / "blocks" / f"block_{index:04d}.wav"
        if not path.is_file():
            raise HTTPException(404, "bloco ainda não gerado")
        return FileResponse(path, media_type="audio/wav", filename=path.name)

    # Allowlist de nomes: evita qualquer traversal e só serve artefatos conhecidos.
    if kind not in _KIND_FILES:
        raise HTTPException(404, "tipo de arquivo desconhecido")
    filename, media_type = _KIND_FILES[kind]
    path = job.dir / filename
    if not path.is_file():
        raise HTTPException(404, "arquivo ainda não gerado")
    return FileResponse(path, media_type=media_type, filename=filename)


def main() -> None:
    """Ponto de entrada `voice-clone-web`, que sobe o servidor em localhost."""
    host = os.environ.get("VOICE_CLONE_HOST", "127.0.0.1")
    port = int(os.environ.get("VOICE_CLONE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
