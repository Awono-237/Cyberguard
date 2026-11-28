"""Cible HTTP isolée pour simulations contrôlées CyberGuard (jamais exposée sur Internet)."""

from __future__ import annotations

import argparse
import json
import os
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


def create_web_target_server(
    host: str = "127.0.0.1",
    port: int = 0,
    log_file: str = "lab/output/sim_http_access.jsonl",
) -> tuple[ThreadingHTTPServer, list[dict]]:
    """Crée un serveur HTTP de test journalisant toutes les requêtes en JSONL."""
    parent = os.path.dirname(log_file)
    if parent:
        os.makedirs(parent, exist_ok=True)
    lock = threading.Lock()
    captured: list[dict] = []

    class LabWebHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(min(length, 8192)).decode("utf-8", errors="replace") if length > 0 else ""
            parsed = urlsplit(self.path)
            status = 401 if parsed.path.startswith("/login") and self.command == "POST" else 200
            if parsed.path.startswith("/download"):
                status = 403

            rec = {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "src_ip": self.client_address[0],
                "method": self.command,
                "path": parsed.path or "/",
                "query": parsed.query,
                "body": body,
                "user_agent": self.headers.get("User-Agent", ""),
                "status_code": status,
                "simulation": True,
            }
            with lock:
                captured.append(rec)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"lab_target":"cyberguard_isolated","status":"ok"}')

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def do_TRACE(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), LabWebHandler)
    return server, captured


def main() -> None:
    parser = argparse.ArgumentParser(description="Cible HTTP isolée du laboratoire CyberGuard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log-file", default="lab/output/sim_http_access.jsonl")
    args = parser.parse_args()
    srv, _ = create_web_target_server(args.host, args.port, args.log_file)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
