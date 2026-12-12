"""Unit tests for RadixPacker canonicalization and RadixAttention prefix-cache simulation."""

from __future__ import annotations

import unittest

from app.radix_packer import (
    ContextBlock,
    RadixPacker,
    RadixPrefixCacheSim,
    compare_strategies,
)


class TestRadixPacker(unittest.TestCase):
    def setUp(self) -> None:
        self.blocks_a = [
            ContextBlock(block_id="src/b.py", kind="source_file", content="def b():\r\n    return 2   \r\n"),
            ContextBlock(block_id="policy/rubric", kind="rubric", content="Check security and modularity."),
            ContextBlock(block_id="src/a.py", kind="source_file", content="def a():\n    return 1\n"),
            ContextBlock(block_id="system/const", kind="constitution", content="Offline only."),
        ]
        # Same semantic content, reversed input order and normalized line endings.
        self.blocks_b = [
            ContextBlock(block_id="system/const", kind="constitution", content="Offline only."),
            ContextBlock(block_id="src/a.py", kind="source_file", content="def a():\n    return 1"),
            ContextBlock(block_id="src/b.py", kind="source_file", content="def b():\n    return 2"),
            ContextBlock(block_id="policy/rubric", kind="rubric", content="Check security and modularity.  "),
        ]

    def test_canonical_prefix_is_order_and_whitespace_invariant(self) -> None:
        packer = RadixPacker(project_name="TestRepo")
        prefix_a, hash_a = packer.build_canonical_prefix(self.blocks_a)
        prefix_b, hash_b = packer.build_canonical_prefix(self.blocks_b)
        self.assertEqual(hash_a, hash_b)
        self.assertEqual(prefix_a, prefix_b)
        # Constitution must precede rubric, which must precede source files.
        self.assertLess(prefix_a.index("kind=constitution"), prefix_a.index("kind=rubric"))
        self.assertLess(prefix_a.index("kind=rubric"), prefix_a.index("id=src/a.py"))
        self.assertLess(prefix_a.index("id=src/a.py"), prefix_a.index("id=src/b.py"))

    def test_radix_cache_simulator_tracks_warm_hits(self) -> None:
        packer = RadixPacker(project_name="CacheSimRepo")
        sim = RadixPrefixCacheSim()

        p1 = packer.pack_canonical(self.blocks_a, "ArchitectAgent", "Audit architecture.")
        p2 = packer.pack_canonical(self.blocks_a, "SecurityAuditorAgent", "Audit security.")

        r1 = sim.observe("ArchitectAgent", p1.full_prompt_text)
        r2 = sim.observe("SecurityAuditorAgent", p2.full_prompt_text)

        self.assertEqual(r1.cached_prefix_tokens, 0)
        self.assertGreater(r2.cached_prefix_tokens, 0)
        self.assertGreater(r2.hit_rate, 0.70)
        self.assertLess(r2.estimated_ttft_ms, r1.estimated_ttft_ms)

    def test_compare_strategies_shows_clear_radix_win(self) -> None:
        large_blocks = list(self.blocks_a) + [
            ContextBlock(
                block_id=f"src/mod_{i}.py",
                kind="source_file",
                content="\n".join(f"def fn_{i}_{j}(x): return x + {j}" for j in range(15)),
            )
            for i in range(4)
        ]
        specs = [
            ("ArchitectAgent", "Review architecture.", ""),
            ("SecurityAuditorAgent", "Review security.", ""),
            ("PatchSynthesizerAgent", "Synthesize patches.", "Summary of issues."),
        ]
        comp = compare_strategies(large_blocks, specs, project_name="BenchTest")
        naive_warm = comp["naive"]["summary"]["warm_hit_rate"]
        radix_warm = comp["radix_packed"]["summary"]["warm_hit_rate"]

        self.assertLess(naive_warm, 0.15)
        self.assertGreater(radix_warm, 0.85)
        self.assertGreater(comp["improvement"]["prefill_reduction_pct"], 50.0)
        self.assertGreater(comp["improvement"]["ttft_speedup_x"], 1.5)


if __name__ == "__main__":
    unittest.main()
