"""Validação web E2E com o motor real (XTTS-v2), in-process via TestClient.

 exercita os endpoints HTTP de verdade (lifespan, job em background, polling,
 exportação) sobre a voz já registrada `minha-voz`, sem subir um servidor
 separado (o harness de agente mata processos filhos ao fim do comando).

Uso:
    cd <raiz do projeto>
    .venv\\Scripts\\python.exe scripts\\web_validate.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Licença CPML (já aceita) + certificado (só importa se o modelo não estiver em cache).
os.environ.setdefault("COQUI_TOS_AGREED", "1")
_pem = Path("data") / "ca-bundle-combined.pem"
if _pem.is_file():
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_pem.resolve()))

from fastapi.testclient import TestClient  # noqa: E402

from voice_clone import web  # noqa: E402

SCRIPT = "Olá! Esta é uma narração de validação na minha própria voz, gerada pela interface web."
VOCAL_TIMEOUT_S = 300.0  # carga do modelo (~30s) + síntese em CPU (~30-60s/bloco)


def main() -> int:
    print("=== Voice Clone: validação web (motor real XTTS-v2) ===", flush=True)
    t0 = time.monotonic()

    with TestClient(web.app) as client:  # dispara o lifespan (warmup em background)
        # 1) Status e voz registrada.
        status = client.get("/api/status").json()
        print(f"[status] engine={status['engine']} ffmpeg_ok={status['ffmpeg_ok']}", flush=True)
        voices = client.get("/api/voices").json()["voices"]
        names = [v["name"] for v in voices]
        print(f"[voices] registradas: {names}", flush=True)
        if "minha-voz" not in names:
            print("[ERRO] voz 'minha-voz' não encontrada no store.", flush=True)
            return 1

        # 2) Dispara narração na voz registrada.
        resp = client.post(
            "/api/narrate",
            json={"voice": "minha-voz", "text": SCRIPT, "speed": 1.0, "paragraph_pause": 0},
        )
        if resp.status_code != 200:
            print(f"[ERRO] narrate HTTP {resp.status_code}: {resp.text}", flush=True)
            return 1
        job_id = resp.json()["job_id"]
        print(f"[narrate] job {job_id} enfileirado; aguardando síntese real…", flush=True)

        # 3) Poll do job até done/error (síntese bloqueante roda numa thread).
        deadline = time.monotonic() + VOCAL_TIMEOUT_S
        last_msg = ""
        while True:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["message"] != last_msg:
                print(f"  … {job['status']}: {job['message']}", flush=True)
                last_msg = job["message"]
            if job["status"] == "done":
                break
            if job["status"] == "error":
                print(f"[ERRO] narração falhou: {job['error']}", flush=True)
                return 1
            if time.monotonic() > deadline:
                print(f"[ERRO] timeout após {VOCAL_TIMEOUT_S}s", flush=True)
                return 1
            time.sleep(1.0)

        result = job["result"]
        dur_ms = result["duration_ms"]
        print(
            f"[done] blocos={result['block_count']} duração={dur_ms / 1000:.1f}s "
            f"em {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # 4) Baixa e confere os 4 artefatos + proveniência (sintético).
        out_dir = Path("out") / "web_validacao"
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = {"wav": ".wav", "mp3": ".mp3", "srt": ".srt", "provenance": ".json"}
        for kind, suffix in ext.items():
            r = client.get(f"/api/files/{job_id}/{kind}")
            if r.status_code != 200:
                print(f"[ERRO] arquivo '{kind}' HTTP {r.status_code}", flush=True)
                return 1
            destino = out_dir / f"narracao{suffix}"
            destino.write_bytes(r.content)
            print(f"  {kind:10s} -> {destino} ({len(r.content)} bytes)", flush=True)

        prov = json.loads((out_dir / "narracao.json").read_text(encoding="utf-8"))
        if prov.get("synthetic") is not True:
            print("[ERRO] proveniência NÃO marcou synthetic=true", flush=True)
            return 1
        if prov.get("voice_name") != "minha-voz":
            print(f"[ERRO] proveniência voice_name={prov.get('voice_name')!r}", flush=True)
            return 1
        print(
            f"[proveniência] synthetic={prov['synthetic']} "
            f"voice={prov['voice_name']} label={prov['label'][:40]}…",
            flush=True,
        )

    print(
        f"\nOK: app web validado de ponta a ponta com o motor real em "
        f"{time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    print(f"Ouça o resultado em: {out_dir / 'narracao.mp3'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
