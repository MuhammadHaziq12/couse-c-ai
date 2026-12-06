"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 3: Data & Payload Specialist (Starter Template)
Deliverable: torchtpu_hbm_indexer.py

Instructions:
Implement the `# TODO` blocks in `colbert_maxsim_bfloat16` and
`TorchTpuHbmIndexer.resolve_contradictions`, then run:
    python torchtpu_hbm_indexer.py
All assertions in the verification harness at the bottom must pass.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn.functional as F

try:
    import torch_tpu  # type: ignore
    HAS_TORCHTPU = True
except ImportError:
    HAS_TORCHTPU = False


def get_compute_device() -> torch.device:
    if HAS_TORCHTPU and hasattr(torch, "tpu") and torch.tpu.is_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class EpistemicClaim:
    doc_id: str
    entity: str
    attribute: str
    value: str
    timestamp_year: int
    authority_tier: float  # in [0.0, 1.0], e.g. 1.0 = Primary Observatory Telemetry, 0.4 = Legacy Archive


@dataclass
class ContradictionResolution:
    entity: str
    attribute: str
    winning_doc_id: str
    winning_value: str
    winning_weight: float
    superseded_claims: List[Tuple[str, str, int]]
    audit_explanation: str


def colbert_maxsim_bfloat16(
    query_Interaction: torch.Tensor,
    doc_Interaction: torch.Tensor,
    query_mask: Optional[torch.Tensor] = None,
    doc_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Batched ColBERT late-interaction MaxSim in `torch.bfloat16` (TorchTPU / CUDA / CPU).

        MaxSim(Q, D) = sum_{i=1}^{|Q|} max_{j=1}^{|D|} ( E_{Q,i} . E_{D,j}^T )

    Args:
        query_Interaction: [B, Q_len, D] query token embeddings
        doc_Interaction:   [B, D_len, D] document token embeddings
        query_mask: optional [B, Q_len] bool, True = real token (padded query tokens add 0)
        doc_mask:   optional [B, D_len] bool, True = real token (padded doc tokens never win the max)
    Returns:
        scores: [B] in torch.float32
    """
    # 1. bfloat16 + L2 normalisation -> every dot product is a cosine similarity in [-1, 1]
    q = F.normalize(query_Interaction.to(torch.bfloat16), p=2, dim=-1)
    d = F.normalize(doc_Interaction.to(torch.bfloat16), p=2, dim=-1)
    # 2. token-by-token similarity matrix [B, Q_len, D_len] (one systolic-array matmul)
    sim = torch.matmul(q, d.transpose(-1, -2))
    if doc_mask is not None:
        sim = sim.masked_fill(~doc_mask.to(torch.bool).unsqueeze(1), float("-inf"))
    # 3. best document token per query token, accumulate in float32 for a stable sum
    best = sim.max(dim=-1).values.to(torch.float32)          # [B, Q_len]
    if query_mask is not None:
        best = best.masked_fill(~query_mask.to(torch.bool), 0.0)
    return best.sum(dim=-1)


class TorchTpuHbmIndexer:
    """
    Hardware-accelerated bfloat16 Late-Interaction Indexer & Epistemic Contradiction Resolver.
    Supports optional torch.compile(backend='tpu') when running on Google Cloud TPU / Colab TPU v5e-1.
    """

    def __init__(self, use_torch_compile: bool = False):
        self.device = get_compute_device()
        self.scorer_fn = colbert_maxsim_bfloat16
        if use_torch_compile and self.device.type == "tpu":
            self.scorer_fn = torch.compile(colbert_maxsim_bfloat16, backend="tpu")

    def rank_documents_maxsim(
        self,
        query_emb: torch.Tensor,
        doc_embs: torch.Tensor,
        doc_ids: List[str],
    ) -> List[Tuple[str, float]]:
        """
        Ranks N candidate documents against a query tensor on active compute device.
        query_emb: [1, Q_len, D] or [Q_len, D]
        doc_embs:  [N, D_len, D]
        """
        if query_emb.dim() == 2:
            query_emb = query_emb.unsqueeze(0)
        n_docs = doc_embs.size(0)
        q_expanded = query_emb.expand(n_docs, -1, -1).to(self.device)
        d_tensor = doc_embs.to(self.device)

        with torch.no_grad():
            scores = self.scorer_fn(q_expanded, d_tensor).cpu().tolist()

        paired = list(zip(doc_ids, [round(float(s), 4) for s in scores]))
        return sorted(paired, key=lambda x: x[1], reverse=True)

    def resolve_contradictions(
        self,
        claims: List[EpistemicClaim],
        current_year: int = 2026,
        alpha: float = 0.55,
        decay_lambda: float = 0.04,
    ) -> ContradictionResolution:
        """Delegates to EpistemicContradictionResolver (see below)."""
        return EpistemicContradictionResolver(alpha, decay_lambda).resolve(claims, current_year)


class EpistemicContradictionResolver:
    """
    Reconciles conflicting claims about the same (entity, attribute):

        W(c) = alpha_auth * Authority(c) + (1 - alpha_auth) * exp(-lambda * (T_curr - T_pub))

    The highest-weight claim wins; conflicting claims are superseded, claims that agree
    with the winner are reported as corroborating.
    """

    def __init__(self, alpha: float = 0.55, decay_lambda: float = 0.04):
        assert 0.0 <= alpha <= 1.0 and decay_lambda >= 0.0
        self.alpha = alpha
        self.decay_lambda = decay_lambda

    def weight(self, claim: EpistemicClaim, current_year: int) -> float:
        age = max(0, current_year - claim.timestamp_year)
        recency = math.exp(-self.decay_lambda * age)
        return self.alpha * claim.authority_tier + (1.0 - self.alpha) * recency

    def resolve(self, claims: List[EpistemicClaim], current_year: int = 2026) -> ContradictionResolution:
        if not claims:
            raise ValueError("resolve() needs at least one claim")
        keys = {(c.entity, c.attribute) for c in claims}
        if len(keys) > 1:
            raise ValueError(f"claims mix several (entity, attribute) pairs: {keys}; use resolve_all()")

        ranked = sorted(((self.weight(c, current_year), c) for c in claims),
                        key=lambda t: (t[0], t[1].timestamp_year), reverse=True)
        w_win, win = ranked[0]
        superseded = [(c.doc_id, c.value, c.timestamp_year) for _, c in ranked[1:] if c.value != win.value]
        corroborating = [c.doc_id for _, c in ranked[1:] if c.value == win.value]

        parts = [f"{win.entity}.{win.attribute}: '{win.value}' from {win.doc_id} "
                 f"({win.timestamp_year}, authority={win.authority_tier:.2f}) wins with W={w_win:.3f}."]
        for w, c in ranked[1:]:
            tag = "corroborates" if c.value == win.value else "SUPERSEDED"
            parts.append(f"{c.doc_id} ({c.timestamp_year}, authority={c.authority_tier:.2f}, "
                         f"W={w:.3f}) {tag}: '{c.value}'.")
        if corroborating:
            parts.append(f"Corroborated by {len(corroborating)} source(s).")

        return ContradictionResolution(entity=win.entity, attribute=win.attribute,
                                       winning_doc_id=win.doc_id, winning_value=win.value,
                                       winning_weight=round(w_win, 4), superseded_claims=superseded,
                                       audit_explanation=" ".join(parts))

    def resolve_all(self, claims: List[EpistemicClaim], current_year: int = 2026) -> List[ContradictionResolution]:
        groups: Dict[Tuple[str, str], List[EpistemicClaim]] = {}
        for c in claims:
            groups.setdefault((c.entity, c.attribute), []).append(c)
        return [self.resolve(g, current_year) for g in groups.values()]


class TorchTPUHBMIndexer:
    """
    In-HBM late-interaction index (name used in the PDF briefing).
    Document token embeddings are padded to [M, J_max, D], L2-normalised, cast to bfloat16
    and pinned on the compute device once; queries are scored against all M documents
    with a single einsum:  sim[m, i, j] = einsum("id,mjd->mij", Q, D).
    """

    def __init__(self, doc_token_embs: List[torch.Tensor], doc_ids: List[str]):
        assert len(doc_token_embs) == len(doc_ids) and doc_ids
        self.device = get_compute_device()
        self.doc_ids = list(doc_ids)
        dim = doc_token_embs[0].size(-1)
        j_max = max(int(e.size(0)) for e in doc_token_embs)
        padded = torch.zeros(len(doc_token_embs), j_max, dim)
        mask = torch.zeros(len(doc_token_embs), j_max, dtype=torch.bool)
        for m, e in enumerate(doc_token_embs):
            n = int(e.size(0))
            padded[m, :n] = e.to(torch.float32)
            mask[m, :n] = True
        self.doc_emb = F.normalize(padded, p=2, dim=-1).to(torch.bfloat16).to(self.device)   # pinned in HBM
        self.doc_mask = mask.to(self.device)

    def compute_maxsim(self, query_emb: torch.Tensor) -> torch.Tensor:
        """query_emb [Q_len, D] -> MaxSim score per document [M] (float32)."""
        q = F.normalize(query_emb.to(torch.float32), p=2, dim=-1).to(torch.bfloat16).to(self.device)
        with torch.no_grad():
            sim = torch.einsum("id,mjd->mij", q, self.doc_emb)                  # [M, Q_len, J_max]
            sim = sim.masked_fill(~self.doc_mask.unsqueeze(1), float("-inf"))   # padding never wins
            return sim.max(dim=-1).values.to(torch.float32).sum(dim=-1)

    def search(self, query_emb: torch.Tensor, top_k: int = 3) -> List[Tuple[str, float]]:
        scores = self.compute_maxsim(query_emb).cpu().tolist()
        ranked = sorted(zip(self.doc_ids, scores), key=lambda t: t[1], reverse=True)
        return [(d, round(float(s), 4)) for d, s in ranked[:top_k]]


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    indexer = TorchTpuHbmIndexer(use_torch_compile=False)
    print(f"[Data Specialist] Running bfloat16 ColBERT MaxSim on device: {indexer.device}")

    q_vec = torch.randn(1, 8, 64)
    # Create 3 docs where doc_1 is strongly aligned with q_vec
    d0 = torch.randn(8, 64)
    d1 = q_vec.squeeze(0) + 0.05 * torch.randn(8, 64)
    d2 = torch.randn(8, 64)
    docs_tensor = torch.stack([d0, d1, d2], dim=0)

    ranked = indexer.rank_documents_maxsim(q_vec, docs_tensor, ["DOC_NOISE_0", "DOC_R136_TELEMETRY", "DOC_NOISE_2"])
    print("MaxSim Ranking:", ranked)
    assert ranked[0][0] == "DOC_R136_TELEMETRY"

    # Test SN 1987A vs Sanduleak -69 202 contradiction resolution
    conflicting_claims = [
        EpistemicClaim(
            doc_id="EARTH_CATALOG_1978",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Intact Luminous Blue Supergiant (LMC)",
            timestamp_year=1978,
            authority_tier=0.60,
        ),
        EpistemicClaim(
            doc_id="NOOSPHERE_LMC_TELEMETRY_2026",
            entity="Sanduleak -69 202",
            attribute="stellar_state",
            value="Collapsed Core-Collapse Supernova Remnant SN 1987A with Equatorial Ring",
            timestamp_year=2026,
            authority_tier=0.98,
        ),
    ]
    res = indexer.resolve_contradictions(conflicting_claims)
    print("[Contradiction Resolver]", res.audit_explanation)
    assert res.winning_doc_id == "NOOSPHERE_LMC_TELEMETRY_2026"
    print("[PASS] Part 3 TorchTPU bfloat16 MaxSim Indexer & Contradiction Resolver verified!")
