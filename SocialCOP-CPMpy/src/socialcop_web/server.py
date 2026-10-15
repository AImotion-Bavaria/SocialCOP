"""Tiny local HTTP server for the SocialCOP demonstrator."""

from __future__ import annotations

import argparse
import json
import pickle
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .chat import chat, propose_constraint, answer_intent
from .solver import build_model, solve_allocation
from .llm import local_status
from .adaptation import preview_adaptation

STATIC_DIR = Path(__file__).with_name("static")


class SocialCOPHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/llm/status":
            self._send(200, json.dumps(local_status()).encode("utf-8"), "application/json; charset=utf-8")
            return
        files = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/styles.css": ("styles.css", "text/css; charset=utf-8"), "/workspace.css": ("workspace.css", "text/css; charset=utf-8")}
        if path not in files:
            self._send(404, b"Not found", "text/plain; charset=utf-8")
            return
        filename, content_type = files[path]
        self._send(200, (STATIC_DIR / filename).read_bytes(), content_type)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in {"/api/solve", "/api/model/export", "/api/chat", "/api/explain", "/api/constraints/propose", "/api/model/preview"}:
            self._send(404, b'{"error":"Not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 100_000:
                raise ValueError("Anfrage ist zu groß.")
            payload = json.loads(self.rfile.read(length))
            if path == "/api/model/export":
                model, assigned, _, _, _ = build_model(payload)
                # Keep names and the decision-variable matrix available after loading.
                model.socialcop_scenario = payload
                model.socialcop_assigned = assigned
                self._send(200, pickle.dumps(model), "application/octet-stream", "socialcop-model.pickle")
                return
            if path == "/api/solve":
                result = solve_allocation(payload)
            elif path == "/api/model/preview":
                result = preview_adaptation(payload.get("baseline"), payload.get("candidate"))
            elif path == "/api/constraints/propose":
                result = propose_constraint(payload.get("question", ""), payload.get("scenario", {}), payload.get("clarifications"))
            elif path == "/api/explain":
                scenario = payload.get("scenario", {})
                build_model(scenario)
                result = answer_intent(scenario, payload.get("intent", {}))
            else:
                result = chat(payload.get("question", ""), payload.get("scenario", {}))
            body, status = json.dumps(result, ensure_ascii=False).encode("utf-8"), 200
        except TimeoutError as exc:
            body, status = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), 504
        except RuntimeError as exc:
            if path not in {"/api/chat", "/api/constraints/propose"}:
                body, status = json.dumps({"error": f"Interner Solverfehler: {exc}"}, ensure_ascii=False).encode("utf-8"), 500
            else:
                body, status = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), 502
        except (ValueError, json.JSONDecodeError) as exc:
            body, status = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), 400
        except Exception as exc:  # keep the workshop UI responsive without exposing a traceback
            body, status = json.dumps({"error": f"Interner Solverfehler: {exc}"}, ensure_ascii=False).encode("utf-8"), 500
        self._send(status, body, "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[SocialCOP] {self.address_string()} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the SocialCOP CPMpy web demonstrator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), SocialCOPHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"SocialCOP läuft unter {url} (Beenden mit Strg+C)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSocialCOP wurde beendet.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
