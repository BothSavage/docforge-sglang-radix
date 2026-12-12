"""3-Agent Offline Codebase & Technical Document Audit Pipeline sharing a single SGLang Radix prefix.

Agents:
1. ArchitectAgent: Reviews modularity, API boundaries, error handling, and documentation quality.
2. SecurityAuditorAgent: Reviews injection risks, hardcoded secrets, and 100% offline/privacy compliance.
3. PatchSynthesizerAgent: Synthesizes upstream findings into prioritized P0/P1/P2 remediation patches.

All three agents share the exact same canonicalized system prefix compiled by `RadixPacker`,
enabling SGLang RadixAttention to reuse >85-95% of KV-cache tokens across agents 2 and 3.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.radix_packer import ContextBlock, RadixPacker, compare_strategies
from app.sglang_client import CompletionResult, SGLangClient


ALLOWED_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp", ".h",
    ".sh", ".yaml", ".yml", ".json", ".toml", ".md", ".txt", ".html", ".css", ".sql",
    "Dockerfile",
}
IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache",
    "dist", "build", ".idea", ".vscode",
}

DEFAULT_CONSTITUTION = (
    "You are part of DocForge Offline Copilot, a privacy-preserving local engineering review system.\n"
    "Rules:\n"
    "1. All analysis runs 100% locally; never assume external network access.\n"
    "2. Output MUST strictly conform to the requested JSON Schema.\n"
    "3. Cite exact file names and actionable engineering recommendations."
)

DEFAULT_RUBRIC = (
    "Audit Rubric (v1.0):\n"
    "- Architecture: modular file sizes (<250 lines), explicit error handling, docstrings, clear layering.\n"
    "- Security & Privacy: zero hardcoded secrets, no eval/exec/shell=True/pickle on untrusted input, "
    "parameterized SQL, TLS verification enabled, zero external CDN dependencies in offline web apps.\n"
    "- Remediation: prioritize P0 (critical/high), P1 (medium), P2 (low) with concrete diff previews."
)

DEFAULT_GLOSSARY = (
    "Domain Glossary:\n"
    "- RadixAttention: SGLang's radix-tree KV-cache manager enabling automatic prefix reuse across LLM calls.\n"
    "- Constrained Decoding: Grammar/JSON-schema-guided token masking (xgrammar/outlines) guaranteeing valid JSON.\n"
    "- Air-Gapped / Offline Compliance: Zero outbound HTTP/CDN calls at runtime."
)


ARCHITECT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent": {"type": "string"},
        "summary": {"type": "string"},
        "architecture_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                    "file": {"type": "string"},
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "recommendation": {"type": "string"},
                },
                "required": ["id", "severity", "file", "title", "detail", "recommendation"],
            },
        },
    },
    "required": ["agent", "summary", "architecture_score", "findings"],
}

SECURITY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent": {"type": "string"},
        "summary": {"type": "string"},
        "security_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "offline_compliant": {"type": "boolean"},
        "findings": ARCHITECT_SCHEMA["properties"]["findings"],
    },
    "required": ["agent", "summary", "security_score", "offline_compliant", "findings"],
}

PATCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent": {"type": "string"},
        "release_readiness": {"type": "string", "enum": ["READY", "READY_WITH_NOTES", "NEEDS_FIXES", "BLOCKED"]},
        "severity_counts": {
            "type": "object",
            "properties": {
                "critical": {"type": "integer"},
                "high": {"type": "integer"},
                "medium": {"type": "integer"},
                "low": {"type": "integer"},
                "info": {"type": "integer"},
            },
            "required": ["critical", "high", "medium", "low", "info"],
        },
        "executive_summary": {"type": "string"},
        "patches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "patch_id": {"type": "string"},
                    "priority": {"type": "string", "enum": ["P0", "P1", "P2"]},
                    "target": {"type": "string"},
                    "issue_ref": {"type": "string"},
                    "action": {"type": "string"},
                    "diff_preview": {"type": "string"},
                },
                "required": ["patch_id", "priority", "target", "issue_ref", "action", "diff_preview"],
            },
        },
    },
    "required": ["agent", "release_readiness", "severity_counts", "executive_summary", "patches"],
}


def collect_local_files(
    target_path: str,
    max_files: int = 25,
    max_file_bytes: int = 32_000,
) -> Tuple[str, List[Dict[str, str]]]:
    """Safely collect text source & documentation files from a local file or directory."""
    path = Path(target_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Target path does not exist: {target_path}")

    collected: List[Dict[str, str]] = []
    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="replace")[:max_file_bytes]
        collected.append({"path": path.name, "content": text})
        return path.name, collected

    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if len(collected) >= max_files:
                break
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in ALLOWED_EXTENSIONS and fname not in ALLOWED_EXTENSIONS:
                continue
            try:
                if fpath.stat().st_size > max_file_bytes * 4:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")[:max_file_bytes]
            except OSError:
                continue
            rel = str(fpath.relative_to(path)).replace("\\", "/")
            collected.append({"path": rel, "content": content})
        if len(collected) >= max_files:
            break

    return path.name, collected


def build_context_blocks(files: Sequence[Dict[str, str]]) -> List[ContextBlock]:
    """Convert raw file entries + standard rubric/glossary into canonical ContextBlocks."""
    tree_lines = sorted(f"- {f['path']} ({len(f.get('content', '').splitlines())} lines)" for f in files)
    blocks: List[ContextBlock] = [
        ContextBlock(block_id="system/constitution", kind="constitution", content=DEFAULT_CONSTITUTION),
        ContextBlock(block_id="policy/audit_rubric", kind="rubric", content=DEFAULT_RUBRIC),
        ContextBlock(block_id="policy/glossary", kind="glossary", content=DEFAULT_GLOSSARY),
        ContextBlock(block_id="workspace/repo_tree", kind="repo_tree", content="\n".join(tree_lines) or "(empty)"),
    ]
    for item in files:
        fpath = item.get("path", "unnamed.txt")
        content = item.get("content", "")
        kind = "document" if fpath.lower().endswith((".md", ".txt")) else "source_file"
        blocks.append(ContextBlock(block_id=fpath, kind=kind, content=content))
    return blocks


class BaseAuditAgent:
    """Base class for specialized offline audit agents sharing a RadixPacker prefix."""

    name: str = "BaseAgent"
    instruction: str = ""
    json_schema: Dict[str, Any] = {}

    def __init__(self, client: SGLangClient, packer: RadixPacker) -> None:
        self.client = client
        self.packer = packer

    def run(self, blocks: Sequence[ContextBlock], extra_context: str = "") -> Tuple[Dict[str, Any], CompletionResult]:
        packed = self.packer.pack_canonical(
            blocks=blocks,
            agent_name=self.name,
            agent_instruction=self.instruction,
            agent_extra_context=extra_context,
        )
        res = self.client.chat_completions(
            messages=packed.to_messages(),
            json_schema=self.json_schema,
            schema_name=f"{self.name.lower()}_schema",
            temperature=0.0,
            max_tokens=1024,
            agent_name=self.name,
        )
        data = res.parsed_json if isinstance(res.parsed_json, dict) else {"agent": self.name, "raw": res.content}
        return data, res


class ArchitectAgent(BaseAuditAgent):
    name = "ArchitectAgent"
    instruction = (
        "Audit the shared workspace files for architectural modularity, separation of concerns, "
        "error handling quality, and documentation completeness. Return strictly valid JSON."
    )
    json_schema = ARCHITECT_SCHEMA


class SecurityAuditorAgent(BaseAuditAgent):
    name = "SecurityAuditorAgent"
    instruction = (
        "Audit the shared workspace files for security vulnerabilities (code/command/SQL injection, "
        "hardcoded secrets, unsafe deserialization, TLS bypass) and strict offline/air-gapped compliance "
        "(no external CDN links). Return strictly valid JSON."
    )
    json_schema = SECURITY_SCHEMA


class PatchSynthesizerAgent(BaseAuditAgent):
    name = "PatchSynthesizerAgent"
    instruction = (
        "Combine the shared workspace context with the upstream ArchitectAgent and SecurityAuditorAgent "
        "findings to synthesize prioritized P0/P1/P2 remediation patches and an overall release readiness verdict. "
        "Return strictly valid JSON."
    )
    json_schema = PATCH_SCHEMA


@dataclass
class AuditReport:
    """Complete structured output from the 3-agent offline audit pipeline."""

    project_name: str
    backend: str
    model: str
    files_audited: List[str]
    shared_prefix_hash: str
    architect: Dict[str, Any]
    security: Dict[str, Any]
    patch_plan: Dict[str, Any]
    radix_stats: Dict[str, Any]
    latency_breakdown: List[Dict[str, Any]]
    total_wall_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "backend": self.backend,
            "model": self.model,
            "files_audited": self.files_audited,
            "shared_prefix_hash": self.shared_prefix_hash,
            "agents": {
                "architect": self.architect,
                "security": self.security,
                "patch_synthesizer": self.patch_plan,
            },
            "radix_stats": self.radix_stats,
            "latency_breakdown": self.latency_breakdown,
            "total_wall_ms": self.total_wall_ms,
        }


class OfflineAuditPipeline:
    """Orchestrates ArchitectAgent -> SecurityAuditorAgent -> PatchSynthesizerAgent over one shared prefix."""

    def __init__(self, client: Optional[SGLangClient] = None) -> None:
        self.client = client or SGLangClient(mode="auto")

    def run_on_files(self, project_name: str, files: Sequence[Dict[str, str]]) -> AuditReport:
        t0 = time.perf_counter()
        self.client.reset_cache_telemetry()
        packer = RadixPacker(project_name=project_name)
        blocks = build_context_blocks(files)
        _, prefix_hash = packer.build_canonical_prefix(blocks)

        arch_agent = ArchitectAgent(self.client, packer)
        sec_agent = SecurityAuditorAgent(self.client, packer)
        patch_agent = PatchSynthesizerAgent(self.client, packer)

        arch_data, arch_res = arch_agent.run(blocks)
        sec_data, sec_res = sec_agent.run(blocks)

        upstream_payload = json.dumps({"architect": arch_data, "security": sec_data}, ensure_ascii=False)
        patch_data, patch_res = patch_agent.run(blocks, extra_context=upstream_payload)

        # Compute side-by-side comparison vs. naive uncached prompts for the exact same run.
        comparison = compare_strategies(
            blocks=blocks,
            agent_specs=[
                (ArchitectAgent.name, ArchitectAgent.instruction, ""),
                (SecurityAuditorAgent.name, SecurityAuditorAgent.instruction, ""),
                (PatchSynthesizerAgent.name, PatchSynthesizerAgent.instruction, upstream_payload),
            ],
            project_name=project_name,
        )

        cache_summary = self.client.cache_sim.summary()
        radix_stats = {
            "shared_prefix_hash": prefix_hash,
            "overall_hit_rate": cache_summary["overall_hit_rate"],
            "warm_hit_rate": cache_summary["warm_hit_rate"],
            "cached_prefix_tokens": cache_summary["cached_prefix_tokens"],
            "uncached_prefill_tokens": cache_summary["uncached_prefill_tokens"],
            "total_prompt_tokens": cache_summary["total_prompt_tokens"],
            "naive_vs_radix": comparison["improvement"],
        }

        latency_breakdown = [
            {
                "agent": ArchitectAgent.name,
                "latency_ms": arch_res.latency_ms,
                "prompt_tokens": arch_res.prompt_tokens,
                "cached_prefix_tokens": arch_res.cached_prefix_tokens,
                "prefix_hit_rate": arch_res.prefix_hit_rate,
                "completion_tokens": arch_res.completion_tokens,
            },
            {
                "agent": SecurityAuditorAgent.name,
                "latency_ms": sec_res.latency_ms,
                "prompt_tokens": sec_res.prompt_tokens,
                "cached_prefix_tokens": sec_res.cached_prefix_tokens,
                "prefix_hit_rate": sec_res.prefix_hit_rate,
                "completion_tokens": sec_res.completion_tokens,
            },
            {
                "agent": PatchSynthesizerAgent.name,
                "latency_ms": patch_res.latency_ms,
                "prompt_tokens": patch_res.prompt_tokens,
                "cached_prefix_tokens": patch_res.cached_prefix_tokens,
                "prefix_hit_rate": patch_res.prefix_hit_rate,
                "completion_tokens": patch_res.completion_tokens,
            },
        ]

        total_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AuditReport(
            project_name=project_name,
            backend=arch_res.backend,
            model=arch_res.model,
            files_audited=[f.get("path", "unnamed") for f in files],
            shared_prefix_hash=prefix_hash,
            architect=arch_data,
            security=sec_data,
            patch_plan=patch_data,
            radix_stats=radix_stats,
            latency_breakdown=latency_breakdown,
            total_wall_ms=total_wall_ms,
        )

    def run_on_path(self, target_path: str) -> AuditReport:
        project_name, files = collect_local_files(target_path)
        if not files:
            raise ValueError(f"No supported source or documentation files found under: {target_path}")
        return self.run_on_files(project_name=project_name, files=files)


SAMPLE_DEMO_FILES: List[Dict[str, str]] = [
    {
        "path": "src/patient_ingest.py",
        "content": (
            "import subprocess\n"
            "import sqlite3\n\n"
            "API_KEY = 'sk-local-demo-secret-998877'\n\n"
            "def run_report(patient_id, filter_expr):\n"
            "    # TODO: replace eval with safe AST parser\n"
            "    parsed = eval(filter_expr)\n"
            "    conn = sqlite3.connect('clinic.db')\n"
            "    query = f'SELECT * FROM records WHERE patient_id = {patient_id}'\n"
            "    try:\n"
            "        rows = conn.execute(query).fetchall()\n"
            "    except Exception:\n"
            "        rows = []\n"
            "    subprocess.run(f'echo audited {patient_id}', shell=True)\n"
            "    return {'parsed': parsed, 'count': len(rows)}\n"
        ),
    },
    {
        "path": "web/dashboard.html",
        "content": (
            "<!doctype html>\n"
            "<html>\n"
            "<head>\n"
            "  <title>Clinic Portal</title>\n"
            "  <script src='https://cdn.jsdelivr.net/npm/chart.js'></script>\n"
            "</head>\n"
            "<body><h1>Local Clinic Dashboard</h1></body>\n"
            "</html>\n"
        ),
    },
    {
        "path": "docs/architecture.md",
        "content": (
            "# LocalMed Clinical Ingest Service\n\n"
            "This service ingests clinical notes inside a hospital intranet.\n"
            "All inference must remain strictly offline with zero outbound calls.\n"
            "Pending work: migrate report generation to parameterized SQL and remove CDN scripts.\n"
        ),
    },
]
