"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 1: Systems Architect (Starter Template)
Deliverable: adaptive_rag_tpu_router.py

Instructions:
Implement the `# TODO` methods in `AdaptiveRagTpuRouter`, then run:
    python adaptive_rag_tpu_router.py
All assertions in the verification harness at the bottom must pass.
"""

from dataclasses import dataclass
from typing import List, Literal
import re
import torch

# Optional TorchTPU import (available on Google Colab TPU v5e-1 / Kaggle / Cloud TPU VMs)
try:
    import torch_tpu  # type: ignore
    HAS_TORCHTPU = True
except ImportError:
    HAS_TORCHTPU = False

RouteType = Literal["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]


@dataclass
class HardwareTelemetry:
    device_type: str
    device_name: str
    dtype: str
    is_tpu_native: bool
    torch_compile_backend: str


@dataclass
class RoutingDecision:
    query: str
    route: RouteType
    complexity_score: float
    planned_hops: int
    sub_queries: List[str]
    estimated_ttft_ms: float
    estimated_token_cost: int
    rationale: str


def get_compute_device() -> torch.device:
    """
    Detects Open-Source TorchTPU ('tpu') first, then 'cuda', then 'cpu'.
    Ensures identical execution across Colab Free TPU v5e-1 and local laptops.
    """
    if HAS_TORCHTPU and hasattr(torch, "tpu") and torch.tpu.is_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_telemetry() -> HardwareTelemetry:
    """Returns diagnostic telemetry for AURA Subsystem 09 hardware status."""
    dev = get_compute_device()
    if dev.type == "tpu":
        return HardwareTelemetry(
            device_type="tpu",
            device_name="Google Cloud TPU (torch_tpu OpenXLA/Pallas)",
            dtype="torch.bfloat16",
            is_tpu_native=True,
            torch_compile_backend="tpu",
        )
    elif dev.type == "cuda":
        return HardwareTelemetry(
            device_type="cuda",
            device_name=torch.cuda.get_device_name(0),
            dtype="torch.bfloat16",
            is_tpu_native=False,
            torch_compile_backend="inductor",
        )
    return HardwareTelemetry(
        device_type="cpu",
        device_name="Host CPU (bfloat16 Emulation Fallback)",
        dtype="torch.bfloat16",
        is_tpu_native=False,
        torch_compile_backend="eager",
    )


class AdaptiveRagTpuRouter:
    """
    Adaptive RAG Query Complexity Classifier & Execution Topology Router (Jeong et al., 2024).
    """

    MULTI_HOP_INDICATORS = (
        "compare", "contrast", "difference between", "correlate", "both",
        "how does", "impact of", "versus", "vs", "across", "reconcile",
        "before and after", "pre-collapse", "multi-hop", "and determine"
    )
    DOMAIN_ENTITY_INDICATORS = (
        "r136", "sn 1987a", "1987a", "30 doradus", "tarantula", "sanduleak",
        "sec-09-lmc", "lmc", "magellanic", "wolf-rayet", "bfloat16", "torchtpu",
        "aura", "noosphere", "neutrino", "ring"
    )

    # Routing thresholds of the briefing:  score < tau_param -> A,  score >= tau_agent -> C
    TAU_PARAM = 0.25
    TAU_AGENT = 0.70

    # Latency / token cost model (ms and tokens) used for TTFT and budget estimates.
    PREFILL_MS_PER_TOKEN = 0.5        # prompt prefill cost per token on the reference CPU
    BASE_MS = 60.0                    # fixed model-call overhead
    RETRIEVAL_MS = 85.0               # one MaxSim retrieval pass over the local HBM index
    CONTEXT_TOKENS_PER_HOP = 512      # retrieved context injected per hop
    REASONING_TOKENS_PER_HOP = 128    # intermediate reasoning tokens per agentic hop
    ANSWER_TOKENS = 64
    DEVICE_SPEEDUP = {"tpu": 0.45, "cuda": 0.60, "cpu": 1.00}   # relative latency factor

    # Connectors that separate the clauses of a compositional (multi-hop) question.
    _SPLIT_RE = re.compile(
        r"[,;]?\s+(?:and\s+(?=(?:determine|compare|how|what|explain|estimate)\b)"
        r"|while\s+|whereas\s+|versus\s+|vs\.?\s+|as\s+well\s+as\s+)",
        re.IGNORECASE,
    )

    def __init__(self, max_hops: int = 3):
        self.max_hops = max_hops
        self.device = get_compute_device()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _count_hits(text: str, indicators, whole_word: bool) -> List[str]:
        """Return the indicators found in `text`.
        whole_word=True  -> boundary on both sides ('vs' must not match 'vsx').
        whole_word=False -> boundary only at the start ('r136' matches 'r136a1')."""
        found = []
        for ind in indicators:
            pat = r"(?<![a-z0-9])" + re.escape(ind) + (r"(?![a-z0-9])" if whole_word else "")
            if re.search(pat, text):
                found.append(ind)
        return found

    @staticmethod
    def _approx_tokens(text: str) -> int:
        """~0.75 words per token rule of thumb for sub-word tokenizers."""
        return max(1, round(len(text.split()) / 0.75))

    def _estimate_cost(self, query: str, hops: int) -> tuple:
        """Return (estimated_ttft_ms, estimated_token_cost) for a plan with `hops` retrieval hops."""
        q_tok = self._approx_tokens(query)
        prompt_tok = q_tok + hops * self.CONTEXT_TOKENS_PER_HOP
        reasoning_tok = max(0, hops - 1) * self.REASONING_TOKENS_PER_HOP   # only agentic hops reason
        ttft = (self.BASE_MS
                + hops * self.RETRIEVAL_MS
                + (prompt_tok + reasoning_tok) * self.PREFILL_MS_PER_TOKEN)
        ttft *= self.DEVICE_SPEEDUP.get(self.device.type, 1.0)
        tokens = prompt_tok + reasoning_tok + self.ANSWER_TOKENS
        return round(ttft, 1), int(tokens)

    # ------------------------------------------------------------ decompose
    def decompose_multi_hop_query(self, query: str) -> List[str]:
        """
        Split a compositional multi-hop query into bounded atomic sub-queries (<= self.max_hops).

        1. Split on relational/conjunctive connectors (`and determine`, `and compare`, `and how`,
           `while`, `versus`, `vs.`, `as well as` ...), case-insensitive. The verb after
           "and" is kept so each sub-query still reads as a question ("determine how ...").
        2. Strip whitespace and trailing punctuation, keep clauses longer than 8 chars.
        3. If <= 1 clause results, fall back to splitting on the bare word "and".
        4. Cap at `self.max_hops` (extra clauses are merged into the last hop); else `[query]`.
        """
        def clean(parts):
            out = [p.strip().strip(" ,?.;") for p in parts]
            return [p for p in out if len(p) > 8]

        clauses = clean(self._SPLIT_RE.split(query))
        if len(clauses) <= 1:
            clauses = clean(re.split(r"\band\b", query, flags=re.IGNORECASE))
        if len(clauses) <= 1:
            return [query.strip()]
        if len(clauses) > self.max_hops:                      # bounded plan: merge the tail
            clauses = clauses[: self.max_hops - 1] + ["; ".join(clauses[self.max_hops - 1:])]
        return clauses

    # Alias with the name used in the PDF briefing.
    def decompose_multihop_query(self, query: str) -> List[str]:
        return self.decompose_multi_hop_query(query)

    # ---------------------------------------------------------------- route
    def complexity_score(self, multi_hits: int, entity_hits: int, clause_count: int) -> float:
        """
        Additive, bounded complexity score in [0, 1]:

            0.30 * [entity_hits >= 1]           domain entity -> parametric memory insufficient
          + 0.05 * min(entity_hits - 1, 3)      more entities -> more to retrieve
          + 0.10 * min(multi_hits, 2)           relational / comparative wording
          + 0.10 * min(clause_count - 1, 2)     compositional structure
          + 0.50 * [multi_hits >= 1 and (entity_hits >= 2 or clause_count >= 2)]   multi-hop gate

        The weights are chosen so that the threshold rule of the briefing
        (A: s < 0.25, B: 0.25 <= s < 0.70, C: s >= 0.70) gives exactly the same
        decisions as the rule-based specification in the starter docstring.
        """
        s = 0.0
        if entity_hits >= 1:
            s += 0.30 + 0.05 * min(entity_hits - 1, 3)
        s += 0.10 * min(multi_hits, 2)
        s += 0.10 * min(max(clause_count - 1, 0), 2)
        if multi_hits >= 1 and (entity_hits >= 2 or clause_count >= 2):
            s += 0.50
        return round(min(1.0, s), 2)

    def route_query(self, query: str) -> RoutingDecision:
        """
        Classify `query` into "NO_RETRIEVAL" (Route A), "SINGLE_STEP_RAG" (Route B) or
        "MULTI_HOP_AGENT" (Route C) and return a populated `RoutingDecision`.
        """
        text = query.lower()
        multi = self._count_hits(text, self.MULTI_HOP_INDICATORS, whole_word=True)
        entities = self._count_hits(text, self.DOMAIN_ENTITY_INDICATORS, whole_word=False)
        sub_queries = self.decompose_multi_hop_query(query)
        clause_count = len(sub_queries)
        score = self.complexity_score(len(multi), len(entities), clause_count)

        if score >= self.TAU_AGENT:
            route: RouteType = "MULTI_HOP_AGENT"
            if clause_count < 2:                       # gate fired on entities: one hop per entity group
                sub_queries = [query.strip()]
            hops = max(2, min(self.max_hops, clause_count))
            rationale = (f"Route C: multi-hop cues {multi} with {len(entities)} domain entities and "
                         f"{clause_count} clause(s) -> iterative agentic retrieval, {hops} hops.")
        elif score >= self.TAU_PARAM:
            route, hops, sub_queries = "SINGLE_STEP_RAG", 1, [query.strip()]
            rationale = (f"Route B: domain entities {entities} are outside reliable parametric "
                         f"memory -> one local HBM MaxSim retrieval pass.")
        else:
            route, hops, sub_queries = "NO_RETRIEVAL", 0, []
            rationale = "Route A: self-contained general/parametric question -> answer from weights, no retrieval."

        ttft, tokens = self._estimate_cost(query, hops)
        return RoutingDecision(query=query, route=route, complexity_score=score, planned_hops=hops,
                               sub_queries=sub_queries, estimated_ttft_ms=ttft,
                               estimated_token_cost=tokens, rationale=rationale)

    def savings_vs_static_baseline(self, query: str) -> dict:
        """Compare the adaptive plan with a static pipeline that always runs `max_hops` hops."""
        dec = self.route_query(query)
        base_ttft, base_tok = self._estimate_cost(query, self.max_hops)
        return {
            "route": dec.route,
            "adaptive_ttft_ms": dec.estimated_ttft_ms, "static_ttft_ms": base_ttft,
            "ttft_saving_pct": round(100 * (1 - dec.estimated_ttft_ms / base_ttft), 1),
            "adaptive_tokens": dec.estimated_token_cost, "static_tokens": base_tok,
            "token_saving_pct": round(100 * (1 - dec.estimated_token_cost / base_tok), 1),
        }


# Name used in the PDF briefing (same class).
AdaptiveRAGRouter = AdaptiveRagTpuRouter


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    hw = get_hardware_telemetry()
    print(f"[Architect Hardware Check] Device={hw.device_type} ({hw.device_name}) | Backend={hw.torch_compile_backend}")

    router = AdaptiveRagTpuRouter(max_hops=3)
    test_queries = [
        "What is the speed of light c in km/s?",
        "What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Doradus?",
        "Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ring kinematics and determine how R136 UV flux ionizes the surrounding LMC filaments.",
    ]
    expected_routes: List[RouteType] = ["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]

    for q, exp in zip(test_queries, expected_routes):
        dec = router.route_query(q)
        print(f"Query: {q[:68]}...")
        print(f" -> Route: {dec.route} (score={dec.complexity_score}, hops={dec.planned_hops}, TTFT={dec.estimated_ttft_ms}ms)")
        assert dec.route == exp, f"Expected {exp}, got {dec.route}"

    print("[PASS] Part 1 Adaptive RAG TorchTPU Router verified successfully!")
