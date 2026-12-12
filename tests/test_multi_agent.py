"""Unit tests for the 3-agent offline audit pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.multi_agent import OfflineAuditPipeline, SAMPLE_DEMO_FILES
from app.sglang_client import SGLangClient


class TestMultiAgentPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.client = SGLangClient(mode="mock")
        self.pipeline = OfflineAuditPipeline(client=self.client)

    def test_pipeline_audits_sample_demo_files(self) -> None:
        report = self.pipeline.run_on_files("LocalMed-Demo", SAMPLE_DEMO_FILES)
        data = report.to_dict()

        self.assertEqual(data["backend"], "offline-simulator")
        self.assertEqual(len(data["files_audited"]), 3)
        self.assertEqual(len(data["latency_breakdown"]), 3)

        # SecurityAuditorAgent should catch eval, shell=True, hardcoded secret, SQLi, and CDN leak.
        sec = data["agents"]["security"]
        self.assertFalse(sec["offline_compliant"])
        sec_titles = " ".join(f["title"] for f in sec["findings"])
        self.assertIn("eval()", sec_titles)
        self.assertIn("shell=True", sec_titles)
        self.assertIn("Hardcoded credential", sec_titles)
        self.assertIn("External CDN", sec_titles)

        # PatchSynthesizerAgent should mark release as BLOCKED due to critical hardcoded secret.
        patch = data["agents"]["patch_synthesizer"]
        self.assertEqual(patch["release_readiness"], "BLOCKED")
        self.assertGreaterEqual(len(patch["patches"]), 3)

        # RadixAttention warm prefix hit rate across Agents 2 & 3 should be high.
        self.assertGreater(data["latency_breakdown"][1]["prefix_hit_rate"], 0.85)
        self.assertGreater(data["radix_stats"]["warm_hit_rate"], 0.55)
        self.assertGreater(data["radix_stats"]["naive_vs_radix"]["prefill_tokens_saved"], 0)

    def test_pipeline_scans_local_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "clean.py").write_text(
                '"""Clean helper module."""\n\ndef add(a: int, b: int) -> int:\n    return a + b\n',
                encoding="utf-8",
            )
            (root / "README.md").write_text("# Clean Service\n\nAll local.\n", encoding="utf-8")

            report = self.pipeline.run_on_path(str(root))
            self.assertEqual(report.patch_plan["release_readiness"], "READY")
            self.assertTrue(report.security["offline_compliant"])
            self.assertEqual(sorted(report.files_audited), ["README.md", "clean.py"])

    def test_pipeline_missing_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.pipeline.run_on_path("/nonexistent/path/for/docforge/audit")


if __name__ == "__main__":
    unittest.main()
