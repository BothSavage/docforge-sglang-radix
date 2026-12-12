"""OpenAI-compatible SGLang client with constrained JSON decoding & offline simulator fallback.

Uses Python 3.13 standard library only (`urllib.request`, `json`) so the entire app
runs out-of-the-box with zero pip dependencies in offline/dry-run mode, and connects
directly to a live SGLang OpenAI-compatible server (`http://localhost:30000/v1`) when
available.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.radix_packer import CacheLookupResult, RadixPrefixCacheSim, estimate_tokens


@dataclass
class CompletionResult:
    """Structured result from either a live SGLang server or the offline simulator."""

    backend: str  # "sglang" or "offline-simulator"
    model: str
    content: str
    parsed_json: Optional[Dict[str, Any]]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cached_prefix_tokens: int
    prefix_hit_rate: float


class OfflineSGLangSimulator:
    """Deterministic offline inference simulator with real static code & doc analysis.

    Ensures the full multi-agent pipeline and web UI deliver genuine, actionable audit
    findings even without a GPU, while faithfully tracking RadixAttention prefix hits.
    """

    SECURITY_PATTERNS: Sequence[Tuple[str, str, str, str]] = (
        (
            r"\beval\s*\(",
            "high",
            "Dangerous dynamic code execution via eval()",
            "Replace eval() with ast.literal_eval() or an explicit parser.",
        ),
        (
            r"\bexec\s*\(",
            "high",
            "Arbitrary code execution via exec()",
            "Remove exec() and use explicit dispatch tables or structured config.",
        ),
        (
            r"shell\s*=\s*True",
            "high",
            "Command injection risk from subprocess(..., shell=True)",
            "Pass an argument list to subprocess.run(..., shell=False).",
        ),
        (
            r"(?i)(api_key|secret_key|password|token)\s*=\s*['\"][^'\"]{6,}['\"]",
            "critical",
            "Hardcoded credential or secret detected in source",
            "Load secrets from environment variables or a local encrypted keystore.",
        ),
        (
            r"(?i)(https?://(?:cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com|fonts\.googleapis\.com))",
            "medium",
            "External CDN reference violates strict offline/air-gapped deployment policy",
            "Vendor assets locally or inline CSS/JS to guarantee 100% offline execution.",
        ),
        (
            r"(?i)SELECT\s+.+\s+FROM\s+.+[\+\{\%]",
            "high",
            "Potential SQL injection via string concatenation/interpolation",
            "Use parameterized SQL queries with bind placeholders.",
        ),
        (
            r"\bpickle\.loads?\s*\(",
            "high",
            "Unsafe deserialization via pickle.load/loads",
            "Use JSON or a schema-validated serialization format for untrusted data.",
        ),
        (
            r"verify\s*=\s*False",
            "medium",
            "TLS certificate verification disabled (verify=False)",
            "Enable TLS verification or specify an internal CA bundle.",
        ),
    )

    def __init__(self, model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ (offline-sim)") -> None:
        self.model = model

    @staticmethod
    def _extract_blocks(system_prompt: str) -> List[Tuple[str, str, str]]:
        """Parse <<<BLOCK kind=... id=...>>> sections from canonical prefix."""
        pattern = re.compile(
            r"<<<BLOCK kind=([^\s]+) id=([^\s]+) sha256=[^\s>]+>>>\n(.*?)\n<<<END_BLOCK>>>",
            re.DOTALL,
        )
        return [(m.group(1), m.group(2), m.group(3)) for m in pattern.finditer(system_prompt)]

    def _analyze_architecture(self, blocks: List[Tuple[str, str, str]]) -> Dict[str, Any]:
        findings: List[Dict[str, Any]] = []
        source_blocks = [b for b in blocks if b[0] in ("source_file", "document")]
        total_lines = 0
        files_checked = 0

        for kind, block_id, content in source_blocks:
            files_checked += 1
            lines = content.splitlines()
            total_lines += len(lines)

            if len(lines) > 250:
                findings.append(
                    {
                        "id": f"ARCH-{len(findings)+1:02d}",
                        "severity": "medium",
                        "file": block_id,
                        "title": f"Large file ({len(lines)} lines) reduces modularity",
                        "detail": "Files exceeding 250 lines tend to mix orchestration, I/O, and domain logic.",
                        "recommendation": "Split into cohesive submodules with clear interfaces.",
                    }
                )

            if kind == "source_file" and block_id.endswith(".py"):
                if not content.lstrip().startswith(('"""', "'''", "#!")):
                    findings.append(
                        {
                            "id": f"ARCH-{len(findings)+1:02d}",
                            "severity": "low",
                            "file": block_id,
                            "title": "Missing module-level docstring",
                            "detail": "Module lacks a top-level docstring describing its role and public API.",
                            "recommendation": "Add a concise module docstring summarizing responsibilities.",
                        }
                    )
                todo_count = len(re.findall(r"\b(TODO|FIXME|HACK)\b", content))
                if todo_count > 0:
                    findings.append(
                        {
                            "id": f"ARCH-{len(findings)+1:02d}",
                            "severity": "low",
                            "file": block_id,
                            "title": f"Unresolved technical debt markers ({todo_count} TODO/FIXME)",
                            "detail": "Outstanding TODO/FIXME comments indicate unfinished edge cases.",
                            "recommendation": "Track or resolve TODO/FIXME items before release.",
                        }
                    )
                if "except:" in content or "except Exception:" in content:
                    findings.append(
                        {
                            "id": f"ARCH-{len(findings)+1:02d}",
                            "severity": "medium",
                            "file": block_id,
                            "title": "Broad exception handler masks root-cause errors",
                            "detail": "Bare `except:` or broad `except Exception:` can hide unexpected bugs.",
                            "recommendation": "Catch specific exception types and log structured context.",
                        }
                    )

            if kind == "document" and block_id.endswith(".md"):
                if "# " not in content:
                    findings.append(
                        {
                            "id": f"ARCH-{len(findings)+1:02d}",
                            "severity": "low",
                            "file": block_id,
                            "title": "Markdown document missing H1 title",
                            "detail": "Document lacks a top-level heading (`# Title`).",
                            "recommendation": "Add a clear top-level heading and section hierarchy.",
                        }
                    )

        if not findings:
            findings.append(
                {
                    "id": "ARCH-01",
                    "severity": "info",
                    "file": source_blocks[0][1] if source_blocks else "workspace",
                    "title": "Clean modular structure observed",
                    "detail": f"Audited {files_checked} artifact(s) ({total_lines} lines) with no structural blockers.",
                    "recommendation": "Maintain module boundaries and keep documentation synchronized.",
                }
            )

        return {
            "agent": "ArchitectAgent",
            "summary": f"Analyzed {files_checked} file(s) ({total_lines} lines) for modularity, maintainability, and documentation hygiene.",
            "architecture_score": max(45, 96 - len([f for f in findings if f["severity"] in ("high", "medium")]) * 10 - len([f for f in findings if f["severity"] == "low"]) * 3),
            "findings": findings,
        }

    def _analyze_security(self, blocks: List[Tuple[str, str, str]]) -> Dict[str, Any]:
        findings: List[Dict[str, Any]] = []
        source_blocks = [b for b in blocks if b[0] in ("source_file", "document")]

        for _kind, block_id, content in source_blocks:
            for pattern, severity, title, rec in self.SECURITY_PATTERNS:
                matches = list(re.finditer(pattern, content))
                if matches:
                    line_no = content[: matches[0].start()].count("\n") + 1
                    findings.append(
                        {
                            "id": f"SEC-{len(findings)+1:02d}",
                            "severity": severity,
                            "file": f"{block_id}:{line_no}",
                            "title": title,
                            "detail": f"Matched pattern `{matches[0].group(0)[:60]}` at line {line_no} ({len(matches)} occurrence(s)).",
                            "recommendation": rec,
                        }
                    )

        if not findings:
            findings.append(
                {
                    "id": "SEC-01",
                    "severity": "info",
                    "file": source_blocks[0][1] if source_blocks else "workspace",
                    "title": "No critical security or offline-compliance violations found",
                    "detail": "Static checks for code injection, hardcoded secrets, and external CDN leaks passed.",
                    "recommendation": "Continue enforcing offline-first dependencies and parameterized I/O.",
                }
            )

        penalty = sum(
            25 if f["severity"] == "critical" else 15 if f["severity"] == "high" else 8 if f["severity"] == "medium" else 0
            for f in findings
        )
        return {
            "agent": "SecurityAuditorAgent",
            "summary": f"Completed offline security & privacy compliance audit across {len(source_blocks)} file(s); identified {len([f for f in findings if f['severity'] != 'info'])} actionable issue(s).",
            "security_score": max(20, 100 - penalty),
            "offline_compliant": not any("CDN" in f["title"] for f in findings),
            "findings": findings,
        }

    def _synthesize_patches(self, user_prompt: str) -> Dict[str, Any]:
        # Parse upstream findings embedded in user_prompt if present.
        upstream_findings: List[Dict[str, Any]] = []
        marker = "[UPSTREAM_FINDINGS]\n"
        if marker in user_prompt:
            raw = user_prompt.split(marker, 1)[1].strip()
            try:
                upstream_data = json.loads(raw)
                for key in ("architect", "security"):
                    upstream_findings.extend(upstream_data.get(key, {}).get("findings", []))
            except json.JSONDecodeError:
                pass

        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        actionable = [f for f in upstream_findings if f.get("severity") != "info"]
        actionable.sort(key=lambda f: sev_order.get(f.get("severity", "info"), 5))

        patches: List[Dict[str, Any]] = []
        for idx, item in enumerate(actionable[:8], start=1):
            patches.append(
                {
                    "patch_id": f"PATCH-{idx:02d}",
                    "priority": "P0" if item.get("severity") in ("critical", "high") else "P1" if item.get("severity") == "medium" else "P2",
                    "target": item.get("file", "workspace"),
                    "issue_ref": item.get("id", f"ISSUE-{idx:02d}"),
                    "action": item.get("recommendation", "Refactor per audit guidance."),
                    "diff_preview": f"# Target: {item.get('file', 'workspace')}\n- # Issue: {item.get('title', '')}\n+ # Fix: {item.get('recommendation', '')}",
                }
            )

        if not patches:
            patches.append(
                {
                    "patch_id": "PATCH-01",
                    "priority": "P2",
                    "target": "workspace",
                    "issue_ref": "ALL-CLEAR",
                    "action": "No blocking patches required; ready for offline deployment.",
                    "diff_preview": "# All architecture and security checks passed.",
                }
            )

        counts = {lvl: sum(1 for f in upstream_findings if f.get("severity") == lvl) for lvl in ("critical", "high", "medium", "low", "info")}
        readiness = "BLOCKED" if counts["critical"] > 0 else "NEEDS_FIXES" if counts["high"] > 0 else "READY_WITH_NOTES" if counts["medium"] > 0 else "READY"
        return {
            "agent": "PatchSynthesizerAgent",
            "release_readiness": readiness,
            "severity_counts": counts,
            "executive_summary": (
                f"Synthesized {len(patches)} prioritized remediation step(s). "
                f"Release readiness: {readiness} "
                f"(critical={counts['critical']}, high={counts['high']}, medium={counts['medium']}, low={counts['low']})."
            ),
            "patches": patches,
        }

    def generate(
        self,
        messages: List[Dict[str, str]],
        cache_result: CacheLookupResult,
        agent_hint: str = "",
    ) -> CompletionResult:
        t0 = time.perf_counter()
        system_prompt = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user_prompt = next((m["content"] for m in messages if m.get("role") == "user"), "")
        blocks = self._extract_blocks(system_prompt)

        hint = agent_hint.lower()
        if "patch" in hint or "synthesiz" in hint:
            payload = self._synthesize_patches(user_prompt)
        elif "security" in hint:
            payload = self._analyze_security(blocks)
        elif "architect" in hint:
            payload = self._analyze_architecture(blocks)
        else:
            role_text = user_prompt[:120].lower()
            if "patch" in role_text or "synthesiz" in role_text:
                payload = self._synthesize_patches(user_prompt)
            elif "security" in role_text:
                payload = self._analyze_security(blocks)
            else:
                payload = self._analyze_architecture(blocks)

        content = json.dumps(payload, ensure_ascii=False, indent=2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Combine real local analysis time with simulated SGLang TTFT for realistic telemetry.
        simulated_total_ms = round(elapsed_ms + cache_result.estimated_ttft_ms, 2)
        return CompletionResult(
            backend="offline-simulator",
            model=self.model,
            content=content,
            parsed_json=payload,
            latency_ms=simulated_total_ms,
            prompt_tokens=cache_result.total_tokens,
            completion_tokens=estimate_tokens(content),
            cached_prefix_tokens=cache_result.cached_prefix_tokens,
            prefix_hit_rate=cache_result.hit_rate,
        )


class SGLangClient:
    """OpenAI-compatible SGLang client with automatic offline simulator fallback."""

    def __init__(
        self,
        base_url: str = "http://localhost:30000/v1",
        model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        api_key: str = "EMPTY",
        mode: str = "auto",  # "auto" | "sglang" | "mock"
        timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.mode = mode
        self.timeout_sec = timeout_sec
        self.simulator = OfflineSGLangSimulator()
        self.cache_sim = RadixPrefixCacheSim()

    def health_check(self, timeout_sec: float = 1.5) -> Dict[str, Any]:
        """Check whether a live SGLang OpenAI-compatible server is reachable."""
        if self.mode == "mock":
            return {"reachable": False, "active_backend": "offline-simulator", "url": self.base_url}
        url = f"{self.base_url}/models"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
                return {
                    "reachable": True,
                    "active_backend": "sglang",
                    "url": self.base_url,
                    "models": models,
                }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return {
                "reachable": False,
                "active_backend": "offline-simulator" if self.mode == "auto" else "sglang-unreachable",
                "url": self.base_url,
                "error": str(exc),
            }

    def reset_cache_telemetry(self) -> None:
        """Reset local RadixAttention telemetry tracker for a fresh audit session."""
        self.cache_sim = RadixPrefixCacheSim()

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        schema_name: str = "structured_output",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        agent_name: str = "agent",
    ) -> CompletionResult:
        """Call live SGLang `/chat/completions` with constrained JSON decoding, or fall back offline."""
        full_text = "\n".join(f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}" for m in messages)
        cache_result = self.cache_sim.observe(agent_name, full_text)

        use_live = False
        if self.mode == "sglang":
            use_live = True
        elif self.mode == "auto":
            use_live = bool(self.health_check(timeout_sec=0.8).get("reachable"))

        if not use_live:
            return self.simulator.generate(messages, cache_result, agent_hint=agent_name)

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_schema is not None:
            # SGLang OpenAI-compatible constrained decoding (xgrammar / outlines).
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if self.mode == "auto":
                return self.simulator.generate(messages, cache_result, agent_hint=agent_name)
            raise RuntimeError(f"SGLang server request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = raw["choices"][0]["message"]["content"]
        usage = raw.get("usage", {})
        parsed: Optional[Dict[str, Any]] = None
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None

        cached_tokens = (
            usage.get("prompt_tokens_details", {}).get("cached_tokens", cache_result.cached_prefix_tokens)
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else cache_result.cached_prefix_tokens
        )
        prompt_tokens = usage.get("prompt_tokens", cache_result.total_tokens)
        hit_rate = round((cached_tokens / prompt_tokens), 4) if prompt_tokens > 0 else cache_result.hit_rate

        return CompletionResult(
            backend="sglang",
            model=raw.get("model", self.model),
            content=content,
            parsed_json=parsed,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=usage.get("completion_tokens", estimate_tokens(content)),
            cached_prefix_tokens=cached_tokens,
            prefix_hit_rate=hit_rate,
        )
