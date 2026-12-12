"""Reproducible SGLang RadixAttention Prefix-Sharing Benchmark Harness.

Compares:
- Baseline (Naive): Agent persona + request nonce precede shared codebase context,
  causing SGLang RadixAttention to miss KV-cache prefixes across multi-agent turns.
- Optimized (RadixPacker): Canonicalized, stability-sorted shared prefix placed in
  system message with lightweight per-agent task suffix.

Runs offline by default (using RadixPrefixCacheSim) and also supports live SGLang
endpoint benchmarking via `--sglang-url http://localhost:30000/v1 --live`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure repository root is importable when invoked as `python3 benchmarks/bench_radix.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.multi_agent import (
    ArchitectAgent,
    PatchSynthesizerAgent,
    SAMPLE_DEMO_FILES,
    SecurityAuditorAgent,
    build_context_blocks,
)
from app.radix_packer import ContextBlock, RadixPacker, compare_strategies
from app.sglang_client import SGLangClient


def generate_synthetic_workload(num_files: int, lines_per_file: int) -> List[Dict[str, str]]:
    """Generate a deterministic synthetic codebase of configurable size for scaling benchmarks."""
    files: List[Dict[str, str]] = []
    for idx in range(num_files):
        body_lines = [
            f'"""Synthetic service module {idx} for RadixAttention benchmark."""',
            f"SERVICE_ID = 'svc-{idx:03d}'",
            "",
        ]
        for ln in range(lines_per_file):
            body_lines.append(
                f"def handler_{idx}_{ln}(payload: dict) -> dict: "
                f"return {{'service': SERVICE_ID, 'step': {ln}, 'ok': bool(payload)}}"
            )
        files.append({"path": f"services/mod_{idx:02d}.py", "content": "\n".join(body_lines)})
    return files


def run_live_sglang_benchmark(
    blocks: List[ContextBlock],
    agent_specs: List[Tuple[str, str, str]],
    sglang_url: str,
    model: str,
) -> Dict[str, Any]:
    """Measure real wall-clock latency against a live SGLang server for naive vs. radix-packed."""
    packer = RadixPacker(project_name="LiveSGLangBench")
    client = SGLangClient(base_url=sglang_url, model=model, mode="sglang")

    def _run_strategy(strategy: str) -> Dict[str, Any]:
        t_start = time.perf_counter()
        turns = []
        for idx, (agent_name, instruction, extra) in enumerate(agent_specs):
            if strategy == "naive":
                packed = packer.pack_naive(blocks, agent_name, instruction, extra, request_nonce=f"live-{idx}")
            else:
                packed = packer.pack_canonical(blocks, agent_name, instruction, extra)
            res = client.chat_completions(
                messages=packed.to_messages(),
                temperature=0.0,
                max_tokens=128,
                agent_name=agent_name,
            )
            turns.append(
                {
                    "agent": agent_name,
                    "latency_ms": res.latency_ms,
                    "prompt_tokens": res.prompt_tokens,
                    "cached_prefix_tokens": res.cached_prefix_tokens,
                    "prefix_hit_rate": res.prefix_hit_rate,
                }
            )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return {"total_wall_ms": total_ms, "turns": turns}

    naive_live = _run_strategy("naive")
    packed_live = _run_strategy("radix_packed")
    speedup = round(naive_live["total_wall_ms"] / packed_live["total_wall_ms"], 2) if packed_live["total_wall_ms"] > 0 else 1.0
    return {
        "mode": "live-sglang",
        "sglang_url": sglang_url,
        "model": model,
        "naive": naive_live,
        "radix_packed": packed_live,
        "wall_speedup_x": speedup,
    }


def run_benchmark_suite(live: bool = False, sglang_url: str = "http://localhost:30000/v1", model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ") -> Dict[str, Any]:
    """Run standardized small/medium/large multi-agent RadixAttention benchmarks."""
    agent_specs: List[Tuple[str, str, str]] = [
        (ArchitectAgent.name, ArchitectAgent.instruction, ""),
        (SecurityAuditorAgent.name, SecurityAuditorAgent.instruction, ""),
        (PatchSynthesizerAgent.name, PatchSynthesizerAgent.instruction, "Upstream findings summary."),
        ("ComplianceReviewerAgent", "Verify HIPAA/intranet data residency rules and output JSON.", ""),
    ]

    workloads = [
        ("small_demo_3files", SAMPLE_DEMO_FILES),
        ("medium_repo_8files", generate_synthetic_workload(num_files=8, lines_per_file=20)),
        ("large_repo_16files", generate_synthetic_workload(num_files=16, lines_per_file=30)),
    ]

    results: List[Dict[str, Any]] = []
    for name, files in workloads:
        blocks = build_context_blocks(files)
        sim_report = compare_strategies(blocks=blocks, agent_specs=agent_specs, project_name=name)
        entry: Dict[str, Any] = {"workload": name, "files": len(files), "simulation": sim_report}
        if live:
            entry["live"] = run_live_sglang_benchmark(blocks, agent_specs, sglang_url, model)
        results.append(entry)

    return {"suite": "RadixPacker-SGLang-Benchmark", "workloads": results}


def format_table(suite_result: Dict[str, Any]) -> str:
    header = (
        f"{'Workload':<20} | {'Naive Warm Hit':>14} | {'Radix Warm Hit':>14} | "
        f"{'Prefill Saved':>13} | {'Est. TTFT Speedup':>17}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for item in suite_result["workloads"]:
        sim = item["simulation"]
        n_hit = sim["naive"]["summary"]["warm_hit_rate"] * 100.0
        r_hit = sim["radix_packed"]["summary"]["warm_hit_rate"] * 100.0
        saved = sim["improvement"]["prefill_reduction_pct"]
        speedup = sim["improvement"]["ttft_speedup_x"]
        rows.append(
            f"{item['workload']:<20} | {n_hit:>13.1f}% | {r_hit:>13.1f}% | "
            f"{saved:>12.1f}% | {speedup:>16.2f}x"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Naive vs. RadixPacker multi-agent prefix reuse.")
    parser.add_argument("--live", action="store_true", help="Also run live timing against a running SGLang server.")
    parser.add_argument("--sglang-url", default="http://localhost:30000/v1", help="Live SGLang OpenAI-compatible URL.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ", help="Served model name.")
    parser.add_argument("--output", default="", help="Optional path to write full JSON benchmark report.")
    args = parser.parse_args(argv)

    result = run_benchmark_suite(live=args.live, sglang_url=args.sglang_url, model=args.model)
    print("\n=== DocForge RadixPacker vs. Naive Multi-Agent Benchmark ===\n")
    print(format_table(result))
    print()

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
