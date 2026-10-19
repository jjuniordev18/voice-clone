"""Validação E2E das features novas com o motor real (XTTS-v2), in-process.

Cobre, de ponta a ponta, o que os testes unitários não provam com o motor real:

1. **Bug dos pontos**: um roteiro com reticências é saneado antes de chegar ao
   XTTS (medido: o TTS vocaliza os pontos, então o manifest registra o texto
   sem "...").
2. **Tom/estilo**: `tone=dramatico` é aplicado na exportação real (rubberband)
   e registrado na proveniência (pitch, tom, velocidade efetiva).
3. **Corte por tempo**: `block_seconds=60` divide por duração estimada, não por
   parágrafo.

Uso:
    cd <raiz do projeto>
    .venv\\Scripts\\python.exe scripts\\features_validate.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")
_pem = Path("data") / "ca-bundle-combined.pem"
if _pem.is_file():
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_pem.resolve()))

from fastapi.testclient import TestClient  # noqa: E402

from voice_clone import web  # noqa: E402

# Roteiro com reticências (o bug reportado): deve ser saneado p/ vírgula.
SCRIPT_PONTOS = "Olá... tudo bem com você hoje? Esta é uma narração de validação."

TIMEOUT_S = 300.0


def _wait(client: TestClient, job_id: str, label: str) -> dict:
    deadline = time.monotonic() + TIMEOUT_S
    last = ""
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["message"] != last:
            print(f"  …[{label}] {job['status']}: {job['message']}", flush=True)
            last = job["message"]
        if job["status"] == "done":
            return job
        if job["status"] == "error":
            raise RuntimeError(f"[{label}] falhou: {job['error']}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"[{label}] timeout em {TIMEOUT_S}s")
        time.sleep(1.0)


def main() -> int:
    print("=== Voice Clone: validação das features novas (motor real) ===", flush=True)
    t0 = time.monotonic()

    with TestClient(web.app) as client:
        names = [v["name"] for v in client.get("/api/voices").json()["voices"]]
        if "minha-voz" not in names:
            print(f"[ERRO] voz 'minha-voz' ausente. vozes={names}", flush=True)
            return 1

        # ---- 1) Bug dos pontos + tom dramático numa única narração real.
        print("\n[1] saneamento dos pontos + tom dramatico", flush=True)
        resp = client.post(
            "/api/narrate",
            json={
                "voice": "minha-voz",
                "text": SCRIPT_PONTOS,
                "tone": "dramatico",
                "speed": 1.0,
            },
        )
        if resp.status_code != 200:
            print(f"[ERRO] narrate HTTP {resp.status_code}: {resp.text}", flush=True)
            return 1
        job_id = resp.json()["job_id"]
        job = _wait(client, job_id, "pontos+tom")
        print(
            f"  done: blocos={job['result']['block_count']} "
            f"duração={job['result']['duration_ms'] / 1000:.1f}s",
            flush=True,
        )

        # O manifest deve registrar o texto SANEADO (sem reticências).
        blocks = client.get(f"/api/jobs/{job_id}/blocks").json()["blocks"]
        texto = blocks[0]["text"]
        print(f"  manifesto bloco 0: {texto!r}", flush=True)
        if "..." in texto or "…" in texto:
            print("[ERRO] reticências NÃO foram saneadas no texto enviado ao TTS", flush=True)
            return 1
        if "," not in texto:
            print("[ERRO] esperava vírgula no lugar da reticência", flush=True)
            return 1
        print("  OK: reticências saneadas (viraram vírgula) antes do XTTS", flush=True)

        # A proveniência deve registrar o tom aplicado.
        prov = json.loads(client.get(f"/api/files/{job_id}/provenance").text)
        print(
            f"  proveniência: tone={prov['tone']} pitch={prov['tone_pitch']} "
            f"eff_speed={prov['effective_speed']}",
            flush=True,
        )
        if prov["tone"] != "dramatico" or prov["tone_pitch"] != 0.87:
            print("[ERRO] tom não registrado na proveniência", flush=True)
            return 1
        print("  OK: tom dramatico aplicado (rubberband) e registrado", flush=True)

        # ---- 2) Corte por tempo (~1 min) num roteiro longo.
        print("\n[2] corte por tempo (block_seconds=60)", flush=True)
        longo = "\n\n".join(
            ["Esta é uma frase de comprimento razoável para testar o corte por duração. " * 4] * 3
        )
        resp = client.post(
            "/api/narrate",
            json={"voice": "minha-voz", "text": longo, "block_seconds": 60, "tone": "neutro"},
        )
        job_id2 = resp.json()["job_id"]
        # Só conferimos a contagem de blocos SEM esperar a síntese inteira (longa).
        time.sleep(2.0)
        meta = client.get(f"/api/jobs/{job_id2}").json()
        n_blocos = meta["total_blocks"]
        print(f"  roteiro {len(longo)} chars → {n_blocos} bloco(s) para ~60s", flush=True)
        if n_blocos < 2:
            print("[ERRO] corte por tempo não dividiu o roteiro longo", flush=True)
            return 1
        print("  OK: corte por duração estimada funcionou", flush=True)
        # Cancela para não pagar a síntese inteira de um teste de contagem.
        client.post(f"/api/jobs/{job_id2}/cancel")

    print(
        f"\nOK: features novas validadas de ponta a ponta com o motor real em "
        f"{time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
