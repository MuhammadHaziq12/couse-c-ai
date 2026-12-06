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
        theta_high: float = 0.72,     # alpha_upper of the briefing
        theta_low: float = 0.38,      # alpha_lower of the briefing
        strip_threshold: float = 0.35,
    ):
        assert 0.0 <= theta_low < theta_high <= 1.0
        self.theta_high = theta_high
        self.theta_low = theta_low
        self.strip_threshold = strip_threshold

    def _tokenize_keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9\-]+", text.lower())
        return [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]

    NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

    def score_relevance(self, query: str, text_segment: str) -> float:
        """
        Lightweight lexical + entity overlap evaluator E_psi(q, segment) in [0.0, 1.0]:
            E = min(1, 1.25 * |Q ∩ S| / |Q|)
        Q and S are keyword *sets* (stop-words removed). The 1.25 factor means a segment
        covering 80 % of the query keywords already counts as fully relevant.
        """
        q = set(self._tokenize_keywords(query))
        if not q:
            return 0.0
        seg = set(self._tokenize_keywords(text_segment))
        return round(min(1.0, 1.25 * len(q & seg) / len(q)), 4)

    def decompose_into_strips(self, document: str) -> List[str]:
        """Splits a document into atomic 1-sentence knowledge strips."""
        raw_sentences = re.split(r"(?<=[.!?])\s+", document.strip())
        return [s.strip() for s in raw_sentences if len(s.strip()) > 12]

    def decompose_and_filter_strips(self, doc_text: str, query: str) -> List[str]:
        """Decompose-then-Recompose: keep only the strips relevant to `query` (original order)."""
        return [s for s in self.decompose_into_strips(doc_text)
                if self.score_relevance(query, s) >= self.strip_threshold]

    def rewrite_for_deep_space_relay(self, query: str) -> str:
        """Reformulates query into compact high-recall keywords for external LMC Relay search."""
        kws = self._tokenize_keywords(query)
        top_kws = " ".join(kws[:8])
        return f"SEC-09-LMC ASTRO-RELAY SEARCH: {top_kws} 2026 telemetry"

    def evaluate_and_filter(self, query: str, documents: List[str]) -> CragEvaluationResult:
        """
        CRAG three-way branching + Decompose-then-Recompose strip pruning.

            max_conf >= theta_high            -> CORRECT   : keep filtered local strips, no relay
            theta_low <= max_conf < theta_high -> AMBIGUOUS : keep filtered strips AND query the relay
            max_conf <  theta_low             -> INCORRECT : discard local knowledge, query the relay
        """
        if not documents:
            return CragEvaluationResult(query, "INCORRECT", 0.0, [], self.rewrite_for_deep_space_relay(query))

        max_conf = max(self.score_relevance(query, d) for d in documents)
        strips: List[str] = []
        for d in documents:
            for s in self.decompose_and_filter_strips(d, query):
                if s not in strips:                       # de-duplicate across documents
                    strips.append(s)

        if max_conf >= self.theta_high:
            action: CragAction = "CORRECT"
            relay = ""
        elif max_conf < self.theta_low:
            action, strips = "INCORRECT", []
            relay = self.rewrite_for_deep_space_relay(query)
        else:
            action = "AMBIGUOUS"
            relay = self.rewrite_for_deep_space_relay(query)

        return CragEvaluationResult(query=query, action=action, max_confidence=round(max_conf, 4),
                                    retained_strips=strips, rewritten_relay_query=relay)

    # ----------------------------------------------------------------- Self-RAG
    # Scores S(.) of each reflection token, mapped to [-1, 1]
    ISREL_SCORE = {True: 1.0, False: -1.0}
    ISSUP_SCORE = {"FULLY_SUPPORTED": 1.0, "PARTIALLY_SUPPORTED": 0.0, "NO_SUPPORT": -1.0}

    def _support_level(self, text: str, evidence_strips: List[str]) -> tuple:
        """[ISSUP]: keyword entailment ratio + numeric grounding check against the evidence."""
        evidence = " ".join(evidence_strips)
        cand_kws = set(self._tokenize_keywords(text))
        ev_kws = set(self._tokenize_keywords(evidence))
        entail = len(cand_kws & ev_kws) / len(cand_kws) if cand_kws else 0.0

        cand_nums = set(self.NUM_RE.findall(text))
        ev_nums = set(self.NUM_RE.findall(evidence))
        unverified = sorted(cand_nums - ev_nums)
        bad_ratio = len(unverified) / len(cand_nums) if cand_nums else 0.0

        if entail >= 0.55 and not unverified:
            level: SupportLevel = "FULLY_SUPPORTED"
        elif entail >= 0.30 and bad_ratio < 0.5:
            level = "PARTIALLY_SUPPORTED"     # mostly grounded, at most a minority of unverified numbers
        else:
            level = "NO_SUPPORT"              # ungrounded, or most numeric claims are not in the evidence
        return level, round(entail, 3), unverified

    def _utility(self, query: str, text: str, support: SupportLevel) -> int:
        """[ISUSE] on the Self-RAG 1..5 scale: how much of the question the answer covers,
        capped when the answer is not grounded (a confident wrong answer is not useful)."""
        q = set(self._tokenize_keywords(query))
        coverage = len(q & set(self._tokenize_keywords(text))) / len(q) if q else 0.0
        u = 1 + round(4 * coverage)
        if support == "NO_SUPPORT":
            u = min(u, 1)
        elif support == "PARTIALLY_SUPPORTED":
            u = min(u, 3)
        return int(max(1, min(5, u)))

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
        Rank candidate beams with the Self-RAG critique score

            Score(y) = log P(y | x, D) + w_rel * S([ISREL]) + w_sup * S([ISSUP]) + w_use * S([ISUSE])

        S([ISREL]) in {-1, 1}, S([ISSUP]) in {-1, 0, 1}, S([ISUSE]) = (utility - 3) / 2 in [-1, 1].
        log P(y | x, D) is taken from the candidate dict key "log_prob" if the generator
        provides it (default 0.0, i.e. critique-only ranking).
        """
        scored: List[SelfRagCandidateScore] = []
        for c in candidates:
            text = c["text"]
            is_rel = self.score_relevance(query, text) >= 0.30
            support, _, _ = self._support_level(text, evidence_strips)
            utility = self._utility(query, text, support)
            log_p = float(c.get("log_prob", 0.0))
            score = (log_p
                     + w_rel * self.ISREL_SCORE[is_rel]
                     + w_sup * self.ISSUP_SCORE[support]
                     + w_use * (utility - 3) / 2)
            scored.append(SelfRagCandidateScore(candidate_id=c["id"], response_text=text,
                                                is_relevant=is_rel, support_level=support,
                                                utility_score=utility,
                                                composite_critique_score=round(score, 4)))
        return sorted(scored, key=lambda r: r.composite_critique_score, reverse=True)

    def explain_support(self, text: str, evidence_strips: List[str]) -> dict:
        """Audit helper: shows why a candidate got its [ISSUP] label."""
        level, entail, unverified = self._support_level(text, evidence_strips)
        return {"support": level, "entailment_ratio": entail, "unverified_numbers": unverified}


# ------------------------------------------------------------------------------
# Class names used in the PDF briefing (thin wrappers around the same logic)
# ------------------------------------------------------------------------------
class CRAGEvaluator(CragSelfRagProtocol):
    def evaluate_and_action(self, query: str, retrieved_chunks: List[str]) -> CragEvaluationResult:
        return self.evaluate_and_filter(query, retrieved_chunks)


class SelfRAGCritiqueScorer(CragSelfRagProtocol):
    def score_candidate_beam(self, query: str, evidence_strips: List[str],
                             candidates: List[Dict[str, str]], **weights) -> List[SelfRagCandidateScore]:
        return self.score_self_rag_candidates(query, evidence_strips, candidates, **weights)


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
