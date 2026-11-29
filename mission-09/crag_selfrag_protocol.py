"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 2: Communications & Protocol Officer (Starter Template)
Deliverable: crag_selfrag_protocol.py

Instructions:
Implement the `# TODO` methods in `CragSelfRagProtocol`, then run:
    python crag_selfrag_protocol.py
All assertions in the verification harness at the bottom must pass.
"""

from dataclasses import dataclass
from typing import Dict, List, Literal
import re

CragAction = Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]
SupportLevel = Literal["FULLY_SUPPORTED", "PARTIALLY_SUPPORTED", "NO_SUPPORT"]


@dataclass
class CragEvaluationResult:
    query: str
    action: CragAction
    max_confidence: float
    retained_strips: List[str]
    rewritten_relay_query: str


@dataclass
class SelfRagCandidateScore:
    candidate_id: str
    response_text: str
    is_relevant: bool
    support_level: SupportLevel
    utility_score: int  # 1 to 5
    composite_critique_score: float


class CragSelfRagProtocol:
    """
    Corrective RAG (CRAG) Evaluator, Decompose-then-Recompose Strip Filter,
    and Self-RAG Segment Critique Scorer.
    """

    STOPWORDS = {
        "what", "is", "the", "of", "in", "and", "how", "does", "to", "a", "an",
        "for", "with", "on", "at", "by", "from", "compare", "determine"
    }

    def __init__(
        self,
        theta_high: float = 0.65,
        theta_low: float = 0.32,
        strip_threshold: float = 0.35,
    ):
        self.theta_high = theta_high
        self.theta_low = theta_low
        self.strip_threshold = strip_threshold

    def _tokenize_keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9\-]+", text.lower())
        return [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]

    def score_relevance(self, query: str, text_segment: str) -> float:
        """
        Lightweight lexical + entity overlap evaluator E_psi(q, segment) in [0.0, 1.0].

        Hint: compute keyword overlap `|Q ∩ S| / |Q|` using `self._tokenize_keywords`,
        scale slightly (e.g. `* 1.25`) and clamp to `1.0`.
        """
        # TODO: Implement relevance scoring in [0.0, 1.0].
        raise NotImplementedError("TODO: Implement CragSelfRagProtocol.score_relevance()")

    def decompose_into_strips(self, document: str) -> List[str]:
        """Splits a document into atomic 1-sentence knowledge strips."""
        raw_sentences = re.split(r"(?<=[.!?])\s+", document.strip())
        return [s.strip() for s in raw_sentences if len(s.strip()) > 12]

    def rewrite_for_deep_space_relay(self, query: str) -> str:
        """Reformulates query into compact high-recall keywords for external LMC Relay search."""
        kws = self._tokenize_keywords(query)
        top_kws = " ".join(kws[:8])
        return f"SEC-09-LMC ASTRO-RELAY SEARCH: {top_kws} 2026 telemetry"

    def evaluate_and_filter(self, query: str, documents: List[str]) -> CragEvaluationResult:
        """
        Execute CRAG three-way branching (`CORRECT` / `AMBIGUOUS` / `INCORRECT`) and
        Decompose-then-Recompose strip pruning.

        Requirements:
        1. Score each document with `self.score_relevance(query, doc)` and take `max_conf`.
        2. Decompose each document into sentence strips (`self.decompose_into_strips`) and
           retain only strips with `score_relevance(query, strip) >= self.strip_threshold`.
        3. Branch on `max_conf`:
           - `>= self.theta_high` -> `action = "CORRECT"`, `rewritten_relay_query = ""`
           - `< self.theta_low`   -> `action = "INCORRECT"`, discard local strips (`[]`), rewrite query
           - otherwise            -> `action = "AMBIGUOUS"`, keep filtered strips and rewrite query
        """
        # TODO: Implement CRAG evaluator and knowledge-strip filter.
        raise NotImplementedError("TODO: Implement CragSelfRagProtocol.evaluate_and_filter()")

    def score_self_rag_candidates(
        self,
        query: str,
        evidence_strips: List[str],
        candidates: List[Dict[str, str]],
        w_rel: float = 1.0,
        w_sup: float = 2.0,
        w_use: float = 0.5,
    ) -> List[SelfRagCandidateScore]:
        """
        Score candidate generations using Self-RAG reflection tokens `[ISREL]`, `[ISSUP]`, `[ISUSE]`,
        and return `List[SelfRagCandidateScore]` sorted descending by `composite_critique_score`.

        Requirements:
        1. Check relevance `[ISREL]`: `is_rel = self.score_relevance(query, text) >= 0.30`.
        2. Check grounding `[ISSUP]` against `evidence_strips`:
           - Compute keyword entailment ratio `|cand_kws ∩ ev_kws| / |cand_kws|`.
           - Extract numeric literals (`r"\\b\\d+(?:\\.\\d+)?\\b"`) from both candidate and evidence;
             detect unverified/hallucinated numbers (`cand_nums - ev_nums`).
           - Assign `"FULLY_SUPPORTED"` only if entailment is high (e.g. `>= 0.55`) AND there are
             zero unverified numbers; otherwise `"PARTIALLY_SUPPORTED"` or `"NO_SUPPORT"`.
        3. Combine weighted `[ISREL]`, `[ISSUP]`, and `[ISUSE]` into `composite_critique_score`
           and sort candidates best-first.
        """
        # TODO: Implement Self-RAG critique scoring and numeric grounding verification.
        raise NotImplementedError("TODO: Implement CragSelfRagProtocol.score_self_rag_candidates()")


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    protocol = CragSelfRagProtocol()
    q = "What is the bolometric luminosity and mass of Wolf-Rayet star R136a1 in 30 Doradus?"
    docs = [
        "R136a1 in the Tarantula Nebula (30 Doradus) is a Wolf-Rayet star with a bolometric luminosity of 4.7 million solar luminosities and a mass of approximately 196 solar masses. The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays.",
    ]
    res = protocol.evaluate_and_filter(q, docs)
    print(f"[CRAG Action] {res.action} (max_conf={res.max_confidence}) | Retained Strips: {len(res.retained_strips)}")
    assert res.action == "CORRECT"
    assert len(res.retained_strips) == 1  # Irrelevant cafeteria strip pruned!

    cands = [
        {
            "id": "cand_hallucinated",
            "text": "R136a1 in 30 Doradus has a bolometric luminosity of 99.9 million solar luminosities and mass of 850 solar masses.",
        },
        {
            "id": "cand_grounded",
            "text": "Wolf-Rayet star R136a1 in 30 Doradus has a bolometric luminosity of 4.7 million solar luminosities and a mass of 196 solar masses.",
        },
    ]
    ranked = protocol.score_self_rag_candidates(q, res.retained_strips, cands)
    print(f"[Self-RAG Winner] {ranked[0].candidate_id} | Support={ranked[0].support_level} | Score={ranked[0].composite_critique_score}")
    assert ranked[0].candidate_id == "cand_grounded"
    assert ranked[0].support_level == "FULLY_SUPPORTED"
    print("[PASS] Part 2 CRAG & Self-RAG Protocol verified successfully!")
