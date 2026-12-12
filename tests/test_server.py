"""Integration tests for the DocForge offline HTTP server & REST API."""

from __future__ import annotations

import json
import re
import threading
import unittest
import urllib.error
import urllib.request

from app.multi_agent import SAMPLE_DEMO_FILES
from app.server import create_server


class TestDocForgeServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0, mode="mock")
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _get(self, path: str) -> tuple[int, str]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_index_html_is_100_percent_offline(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("DocForge Offline Copilot", html)
        # Strict hackathon rule check: zero external http:// or https:// asset references in UI.
        external_refs = re.findall(r"(?:src|href)\s*=\s*['\"]https?://", html, flags=re.IGNORECASE)
        self.assertEqual(external_refs, [], f"Found disallowed external asset links: {external_refs}")

    def test_health_and_sample_endpoints(self) -> None:
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["offline_compliant"])

        status, sample_body = self._get("/api/sample")
        self.assertEqual(status, 200)
        sample = json.loads(sample_body)
        self.assertEqual(len(sample["files"]), len(SAMPLE_DEMO_FILES))

    def test_audit_and_benchmark_endpoints(self) -> None:
        status, audit = self._post_json(
            "/api/audit",
            {"project_name": "HttpTestRepo", "files": SAMPLE_DEMO_FILES},
        )
        self.assertEqual(status, 200)
        self.assertEqual(audit["project_name"], "HttpTestRepo")
        self.assertIn("radix_stats", audit)
        self.assertEqual(len(audit["latency_breakdown"]), 3)

        status, bench = self._post_json(
            "/api/benchmark",
            {"project_name": "HttpBench", "files": SAMPLE_DEMO_FILES},
        )
        self.assertEqual(status, 200)
        self.assertGreater(
            bench["radix_packed"]["summary"]["warm_hit_rate"],
            bench["naive"]["summary"]["warm_hit_rate"],
        )

    def test_audit_bad_request_returns_400(self) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/api/audit",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
