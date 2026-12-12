"""Zero-dependency offline HTTP server & REST API for DocForge Offline Copilot."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app import __app_name__, __version__
from app.multi_agent import (
    ArchitectAgent,
    OfflineAuditPipeline,
    PatchSynthesizerAgent,
    SAMPLE_DEMO_FILES,
    SecurityAuditorAgent,
    build_context_blocks,
)
from app.radix_packer import compare_strategies
from app.sglang_client import SGLangClient


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class DocForgeServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding shared SGLangClient and OfflineAuditPipeline."""

    def __init__(
        self,
        server_address: Tuple[str, int],
        client: SGLangClient,
    ) -> None:
        super().__init__(server_address, DocForgeRequestHandler)
        self.client = client
        self.pipeline = OfflineAuditPipeline(client=client)


class DocForgeRequestHandler(BaseHTTPRequestHandler):
    """Handles offline web UI and JSON API routes."""

    server: DocForgeServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Clean concise stderr logging (suppressed cleanly during tests if desired).
        sys.stderr.write(f"[DocForge] {self.address_string()} - {format % args}\n")

    def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_bytes: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 4_000_000:
            raise ValueError("Request payload exceeds 4MB limit.")
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.exists():
                self._send_json({"error": "web/index.html not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_html(index_file.read_bytes())
            return

        if path == "/api/health":
            hc = self.server.client.health_check(timeout_sec=0.6)
            self._send_json(
                {
                    "status": "ok",
                    "app": __app_name__,
                    "version": __version__,
                    "offline_compliant": True,
                    "sglang": hc,
                }
            )
            return

        if path == "/api/sample":
            self._send_json(
                {
                    "project_name": "LocalMed-Clinic-Demo",
                    "files": SAMPLE_DEMO_FILES,
                }
            )
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/audit":
            try:
                if "path" in body and body["path"]:
                    report = self.server.pipeline.run_on_path(str(body["path"]))
                elif "files" in body and isinstance(body["files"], list) and body["files"]:
                    project_name = str(body.get("project_name") or "InlineWorkspace")
                    report = self.server.pipeline.run_on_files(project_name, body["files"])
                else:
                    self._send_json(
                        {"error": "Provide either 'path' (local file/dir) or non-empty 'files' list."},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json(report.to_dict())
            except (FileNotFoundError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # pragma: no cover
                self._send_json({"error": f"Audit failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if path == "/api/benchmark":
            files = body.get("files") if isinstance(body.get("files"), list) and body.get("files") else SAMPLE_DEMO_FILES
            project_name = str(body.get("project_name") or "RadixBenchWorkspace")
            blocks = build_context_blocks(files)
            result = compare_strategies(
                blocks=blocks,
                agent_specs=[
                    (ArchitectAgent.name, ArchitectAgent.instruction, ""),
                    (SecurityAuditorAgent.name, SecurityAuditorAgent.instruction, ""),
                    (PatchSynthesizerAgent.name, PatchSynthesizerAgent.instruction, "Summary of upstream findings."),
                ],
                project_name=project_name,
            )
            self._send_json(result)
            return

        self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    sglang_url: str = "http://localhost:30000/v1",
    model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
    mode: str = "auto",
) -> DocForgeServer:
    client = SGLangClient(base_url=sglang_url, model=model, mode=mode)
    return DocForgeServer((host, port), client=client)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DocForge Offline Copilot — SGLang Multi-Agent Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--sglang-url", default="http://localhost:30000/v1", help="SGLang OpenAI-compatible base URL")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ", help="Model ID served by SGLang")
    parser.add_argument("--mode", choices=["auto", "sglang", "mock"], default="auto", help="Inference backend mode")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        sglang_url=args.sglang_url,
        model=args.model,
        mode=args.mode,
    )
    hc = server.client.health_check(timeout_sec=0.8)
    print(f"DocForge Offline Copilot v{__version__} listening on http://{args.host}:{args.port}")
    print(f"Backend mode: {hc['active_backend']} (SGLang URL: {args.sglang_url})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DocForge Offline Copilot...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
