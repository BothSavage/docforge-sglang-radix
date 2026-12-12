"""RadixPacker: Prefix-cache optimizer for SGLang RadixAttention multi-agent workloads.

SGLang's RadixAttention stores KV-cache states in a radix tree keyed by token prefixes.
When multiple agents inspect the same codebase or technical document set, placing
agent-specific instructions, timestamps, or unsorted files before the shared context
destroys prefix reuse and forces full prefill recomputation on every agent call.

RadixPacker solves this by:
1. Canonicalizing whitespace/newlines and sorting shared context blocks by stability tier
   (constitution -> rubric -> glossary -> repo_tree -> files) with deterministic SHA-256
   tie-breaking.
2. Emitting a single immutable shared system prefix followed by a lightweight per-agent
   task suffix.
3. Providing a token-level Radix Tree simulator (`RadixPrefixCacheSim`) to quantify
   prefix reuse ratio, prefill token savings, and estimated TTFT speedup.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# Lower tier number = higher stability = placed earlier in the prefix for maximum KV reuse.
STABILITY_TIERS: Dict[str, int] = {
    "constitution": 0,
    "rubric": 10,
    "glossary": 20,
    "repo_tree": 30,
    "document": 40,
    "source_file": 50,
    "dynamic": 90,
}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize_approx(text: str) -> List[str]:
    """Deterministic lightweight tokenizer approximating subword tokens without external deps."""
    if not text:
        return []
    raw_tokens = _TOKEN_RE.findall(text)
    tokens: List[str] = []
    for tok in raw_tokens:
        # Split long identifiers/strings into ~4-char chunks to approximate BPE token counts.
        if len(tok) > 8:
            for i in range(0, len(tok), 4):
                tokens.append(tok[i : i + 4])
        else:
            tokens.append(tok)
    return tokens


def estimate_tokens(text: str) -> int:
    """Return estimated token count for a string."""
    return len(tokenize_approx(text))


@dataclass(frozen=True)
class ContextBlock:
    """A single context unit to be packed into a shared prompt prefix."""

    block_id: str
    kind: str  # e.g. constitution, rubric, glossary, repo_tree, document, source_file
    content: str
    stability_override: Optional[int] = None

    @property
    def canonical_content(self) -> str:
        """Normalize line endings and trailing whitespace so identical content hashes identically."""
        lines = [line.rstrip() for line in self.content.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        return "\n".join(lines).strip()

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_content.encode("utf-8")).hexdigest()[:16]

    @property
    def sort_key(self) -> Tuple[int, str, str]:
        tier = self.stability_override if self.stability_override is not None else STABILITY_TIERS.get(self.kind, 60)
        return (tier, self.block_id, self.content_hash)


@dataclass
class PackedPrompt:
    """Result of compiling shared context + agent-specific suffix into chat messages."""

    agent_name: str
    strategy: str  # "radix_packed" or "naive"
    system_prompt: str
    user_prompt: str
    shared_prefix_hash: str
    shared_prefix_tokens: int
    suffix_tokens: int
    total_tokens: int

    def to_messages(self) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt},
        ]

    @property
    def full_prompt_text(self) -> str:
        # Mirrors standard chat-template serialization where system precedes user.
        return f"<|system|>\n{self.system_prompt}\n<|user|>\n{self.user_prompt}"


@dataclass
class CacheLookupResult:
    """Metrics for a single request evaluated against the Radix prefix tree."""

    agent_name: str
    total_tokens: int
    cached_prefix_tokens: int
    uncached_prefill_tokens: int
    hit_rate: float
    estimated_ttft_ms: float


class RadixPrefixCacheSim:
    """Token-level Radix Tree simulator modeling SGLang RadixAttention prefix cache hits."""

    def __init__(
        self,
        prefill_ms_per_token: float = 0.085,
        cached_lookup_ms_per_token: float = 0.004,
        base_overhead_ms: float = 18.0,
    ) -> None:
        self._root: Dict[str, dict] = {}
        self.prefill_ms_per_token = prefill_ms_per_token
        self.cached_lookup_ms_per_token = cached_lookup_ms_per_token
        self.base_overhead_ms = base_overhead_ms
        self.history: List[CacheLookupResult] = []

    def observe(self, agent_name: str, full_prompt_text: str) -> CacheLookupResult:
        """Compute longest matched prefix in the radix tree, then insert the new tokens."""
        tokens = tokenize_approx(full_prompt_text)
        node = self._root
        matched = 0
        for tok in tokens:
            nxt = node.get(tok)
            if nxt is None:
                break
            matched += 1
            node = nxt

        # Insert remaining tokens into the radix tree.
        for tok in tokens[matched:]:
            nxt = {}
            node[tok] = nxt
            node = nxt

        total = len(tokens)
        uncached = total - matched
        hit_rate = (matched / total) if total > 0 else 0.0
        est_ttft = (
            self.base_overhead_ms
            + matched * self.cached_lookup_ms_per_token
            + uncached * self.prefill_ms_per_token
        )
        result = CacheLookupResult(
            agent_name=agent_name,
            total_tokens=total,
            cached_prefix_tokens=matched,
            uncached_prefill_tokens=uncached,
            hit_rate=round(hit_rate, 4),
            estimated_ttft_ms=round(est_ttft, 2),
        )
        self.history.append(result)
        return result

    def summary(self) -> Dict[str, float]:
        """Aggregate cache statistics across all observed requests."""
        total_tokens = sum(r.total_tokens for r in self.history)
        cached_tokens = sum(r.cached_prefix_tokens for r in self.history)
        uncached_tokens = sum(r.uncached_prefill_tokens for r in self.history)
        total_ttft_ms = sum(r.estimated_ttft_ms for r in self.history)
        overall_hit_rate = (cached_tokens / total_tokens) if total_tokens > 0 else 0.0
        # Subsequent-turn hit rate (excluding cold-start request #1)
        warm = self.history[1:]
        warm_total = sum(r.total_tokens for r in warm)
        warm_cached = sum(r.cached_prefix_tokens for r in warm)
        warm_hit_rate = (warm_cached / warm_total) if warm_total > 0 else 0.0
        return {
            "requests": len(self.history),
            "total_prompt_tokens": total_tokens,
            "cached_prefix_tokens": cached_tokens,
            "uncached_prefill_tokens": uncached_tokens,
            "overall_hit_rate": round(overall_hit_rate, 4),
            "warm_hit_rate": round(warm_hit_rate, 4),
            "total_estimated_ttft_ms": round(total_ttft_ms, 2),
        }


class RadixPacker:
    """Compiles shared multi-agent context blocks into a canonical RadixAttention-friendly prefix."""

    def __init__(self, project_name: str = "LocalWorkspace") -> None:
        self.project_name = project_name

    def build_canonical_prefix(self, blocks: Sequence[ContextBlock]) -> Tuple[str, str]:
        """Sort and render shared blocks into a deterministic, byte-identical prefix string.

        Returns:
            (prefix_text, sha256_prefix_hash)
        """
        ordered = sorted(blocks, key=lambda b: b.sort_key)
        sections: List[str] = [
            f"# DOCFORGE CANONICAL SHARED CONTEXT :: {self.project_name}",
            "All agents share this immutable context prefix to maximize SGLang RadixAttention KV-cache reuse.",
        ]
        for blk in ordered:
            body = blk.canonical_content
            if not body:
                continue
            sections.append(
                f"<<<BLOCK kind={blk.kind} id={blk.block_id} sha256={blk.content_hash}>>>\n"
                f"{body}\n"
                f"<<<END_BLOCK>>>"
            )
        prefix = "\n\n".join(sections)
        prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]
        return prefix, prefix_hash

    def pack_canonical(
        self,
        blocks: Sequence[ContextBlock],
        agent_name: str,
        agent_instruction: str,
        agent_extra_context: str = "",
    ) -> PackedPrompt:
        """Pack shared blocks into the immutable system prompt and place agent-specific task in user prompt."""
        shared_prefix, prefix_hash = self.build_canonical_prefix(blocks)
        user_parts = [f"[AGENT_ROLE: {agent_name}]", agent_instruction.strip()]
        if agent_extra_context.strip():
            user_parts.append(f"[UPSTREAM_FINDINGS]\n{agent_extra_context.strip()}")
        user_prompt = "\n\n".join(user_parts)

        prefix_tokens = estimate_tokens(shared_prefix)
        suffix_tokens = estimate_tokens(user_prompt)
        return PackedPrompt(
            agent_name=agent_name,
            strategy="radix_packed",
            system_prompt=shared_prefix,
            user_prompt=user_prompt,
            shared_prefix_hash=prefix_hash,
            shared_prefix_tokens=prefix_tokens,
            suffix_tokens=suffix_tokens,
            total_tokens=prefix_tokens + suffix_tokens,
        )

    def pack_naive(
        self,
        blocks: Sequence[ContextBlock],
        agent_name: str,
        agent_instruction: str,
        agent_extra_context: str = "",
        request_nonce: str = "",
    ) -> PackedPrompt:
        """Baseline anti-pattern: places agent persona & nonce BEFORE shared context, breaking KV prefix sharing."""
        nonce_line = f"Request-ID: {request_nonce or agent_name}\n"
        system_prompt = f"{nonce_line}You are {agent_name}.\n{agent_instruction.strip()}"

        # Unsorted/raw block order in user message after agent-specific header.
        rendered_blocks = "\n\n".join(
            f"--- {b.block_id} ({b.kind}) ---\n{b.content.strip()}" for b in blocks if b.content.strip()
        )
        user_parts = [f"Project: {self.project_name}\n{rendered_blocks}"]
        if agent_extra_context.strip():
            user_parts.append(f"Previous agent notes:\n{agent_extra_context.strip()}")
        user_prompt = "\n\n".join(user_parts)

        prefix_tokens = estimate_tokens(system_prompt)
        suffix_tokens = estimate_tokens(user_prompt)
        return PackedPrompt(
            agent_name=agent_name,
            strategy="naive",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            shared_prefix_hash="uncached-naive",
            shared_prefix_tokens=0,
            suffix_tokens=prefix_tokens + suffix_tokens,
            total_tokens=prefix_tokens + suffix_tokens,
        )


def compare_strategies(
    blocks: Sequence[ContextBlock],
    agent_specs: Sequence[Tuple[str, str, str]],
    project_name: str = "BenchmarkWorkspace",
) -> Dict[str, object]:
    """Compare naive vs. RadixPacker prompt compilation across a multi-agent sequence."""
    packer = RadixPacker(project_name=project_name)
    naive_sim = RadixPrefixCacheSim()
    packed_sim = RadixPrefixCacheSim()

    naive_turns: List[Dict[str, object]] = []
    packed_turns: List[Dict[str, object]] = []

    for idx, (agent_name, instruction, extra) in enumerate(agent_specs):
        p_naive = packer.pack_naive(blocks, agent_name, instruction, extra, request_nonce=f"req-{idx}-{agent_name}")
        r_naive = naive_sim.observe(agent_name, p_naive.full_prompt_text)
        naive_turns.append(
            {
                "agent": agent_name,
                "total_tokens": r_naive.total_tokens,
                "cached_tokens": r_naive.cached_prefix_tokens,
                "hit_rate": r_naive.hit_rate,
                "estimated_ttft_ms": r_naive.estimated_ttft_ms,
            }
        )

        p_packed = packer.pack_canonical(blocks, agent_name, instruction, extra)
        r_packed = packed_sim.observe(agent_name, p_packed.full_prompt_text)
        packed_turns.append(
            {
                "agent": agent_name,
                "total_tokens": r_packed.total_tokens,
                "cached_tokens": r_packed.cached_prefix_tokens,
                "hit_rate": r_packed.hit_rate,
                "estimated_ttft_ms": r_packed.estimated_ttft_ms,
            }
        )

    naive_summary = naive_sim.summary()
    packed_summary = packed_sim.summary()
    naive_ttft = naive_summary["total_estimated_ttft_ms"]
    packed_ttft = packed_summary["total_estimated_ttft_ms"]
    ttft_speedup = round(naive_ttft / packed_ttft, 2) if packed_ttft > 0 else 1.0
    prefill_saved = naive_summary["uncached_prefill_tokens"] - packed_summary["uncached_prefill_tokens"]
    prefill_reduction_pct = (
        round((prefill_saved / naive_summary["uncached_prefill_tokens"]) * 100.0, 2)
        if naive_summary["uncached_prefill_tokens"] > 0
        else 0.0
    )

    return {
        "project_name": project_name,
        "naive": {"summary": naive_summary, "turns": naive_turns},
        "radix_packed": {"summary": packed_summary, "turns": packed_turns},
        "improvement": {
            "prefill_tokens_saved": prefill_saved,
            "prefill_reduction_pct": prefill_reduction_pct,
            "ttft_speedup_x": ttft_speedup,
            "warm_hit_rate_gain": round(
                packed_summary["warm_hit_rate"] - naive_summary["warm_hit_rate"], 4
            ),
        },
    }
