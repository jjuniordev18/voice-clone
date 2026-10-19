"""Diagnostica o CERTIFICATE_VERIFY_FAILED ao conectar no huggingface.co.

Identifica quem intercepta o TLS (proxy corporativo / antivírus) expondo a
cadeia de certificados apresentada e comparando com o trust store do Python
(certifi) e do Windows. Só leitura: não baixa nada e não desativa SSL.
"""

from __future__ import annotations

import os
import socket
import ssl
from datetime import datetime

HOST = "huggingface.co"
PORT = 443


def _subject(cert: dict) -> str:
    # cert é um dict 'subject' aninhado; extrai CN e O de forma legível.
    parts = []
    for rdn in cert.get("subject", ()):
        for key, val in rdn:
            if key in ("commonName", "organizationName", "organizationalUnitName"):
                parts.append(f"{key}={val}")
    return ", ".join(parts) or "(sem subject)"


def _issuer(cert: dict) -> str:
    parts = []
    for rdn in cert.get("issuer", ()):
        for key, val in rdn:
            if key in ("commonName", "organizationName"):
                parts.append(f"{key}={val}")
    return ", ".join(parts) or "(sem issuer)"


def main() -> int:
    print("=== variaveis de proxy no ambiente ===")
    for k in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    ):
        v = os.environ.get(k)
        print(f"  {k} = {v!r}" if v else f"  {k} = (ausente)")

    print("\n=== cadeia de certificados apresentada por", f"{HOST}:{PORT} ===")
    ctx = ssl.create_default_context()
    # Mesmo comportamento do requests: verifica a cadeia. Se falhar, mostramos
    # a cadeia de qualquer forma com CERT_NONE para inspeção (não para uso).
    try:
        with (
            socket.create_connection((HOST, PORT), timeout=15) as sock,
            ctx.wrap_socket(sock, server_hostname=HOST) as ssock,
        ):
            cert = ssock.getpeercert()
            print("  [verificacao SSL: PASSOU]")
            print("  subject :", _subject(cert))
            print("  issuer  :", _issuer(cert))
            print("  validade:", cert.get("notBefore"), "->", cert.get("notAfter"))
    except ssl.SSLCertVerificationError as e:
        print(f"  [verificacao SSL: FALHOU] {e.verify_message}")
        print("  Motivo:", e.verify_code, e.reason)
        # Reconecta sem verificacao SO para inspecionar quem intercepta.
        insecure = ssl._create_unverified_context()
        with (
            socket.create_connection((HOST, PORT), timeout=15) as sock,
            insecure.wrap_socket(sock, server_hostname=HOST) as ssock,
        ):
            cert = ssock.getpeercert()
            print("\n  --- cadeia vista (insegura, so p/ inspecao) ---")
            print("  leaf subject:", _subject(cert))
            print("  leaf issuer :", _issuer(cert))
            print("  validade    :", cert.get("notBefore"), "->", cert.get("notAfter"))

    print("\n=== trust store do Python (certifi) ===")
    try:
        import certifi

        print("  certifi bundle:", certifi.where())
    except Exception as e:
        print("  certifi:", e)

    print("\n=== certificados 'root' suspeitos na loja do Windows ===")
    try:
        import subprocess

        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-ChildItem Cert:\\LocalMachine\\Root | "
                "Select-Object Subject, NotAfter | Format-Table -AutoSize | Out-String",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        print(out.stdout[:3000])
    except Exception as e:
        print("  (falha ao ler loja do Windows):", e)

    print(f"hoje: {datetime.now().isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
