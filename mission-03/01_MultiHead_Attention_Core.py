"""
Mission 03 - Part 1: Systems Architect (Lead Engineer)
Multi-Head Self-Attention from first principles (pure PyTorch), causal masking,
and the empirical 1/sqrt(d_k) variance-preservation test.

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-03-M45 (Pleiades Open Cluster, Seven Sisters)
Subsystem 03: Distributed Multi-Head Attention Mesh & KV-Cache Transceiver

Run:  python 01_MultiHead_Attention_Core.py
No high-level attention wrapper (nn.MultiheadAttention) is used in the module.
F.scaled_dot_product_attention is used ONLY inside a test, as an independent reference.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V, computed in h parallel heads.

    W_Q, W_K, W_V, W_O in R^{d_model x d_model}  (nn.Linear without bias = a learned matrix)
    Shapes:  x (B, N, d_model) -> q,k,v (B, N, h, d_k) -> transpose -> (B, h, N, d_k)
    Causal mask M: 0 on/below the diagonal, -inf above it (token t only sees tokens <= t).
    """

    def __init__(self, d_model: int = 512, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, N, d_model) -> (B, N, h, d_k) -> (B, h, N, d_k)"""
        b, n, _ = t.shape
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, h, N, d_k) -> (B, N, h, d_k) -> (B, N, d_model)"""
        b, h, n, d = t.shape
        return t.transpose(1, 2).contiguous().view(b, n, h * d)

    @staticmethod
    def causal_mask(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
        """Lower-triangular additive mask: 0 where j <= i, -inf where j > i (shape (N, N))."""
        return torch.triu(torch.full((n, n), float("-inf"), device=device, dtype=dtype), diagonal=1)

    def forward(self, x: torch.Tensor, causal: bool = True,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, N, d_model); attention_mask: optional bool (B, N), True = real token (padding = False).
        Returns (output (B, N, d_model), attention weights (B, h, N, N)).
        """
        b, n, _ = x.shape
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale          # (B, h, N, N)
        if causal and n > 1:
            scores = scores + self.causal_mask(n, x.device, scores.dtype)
        if attention_mask is not None:                                       # mask padded KEYS
            scores = scores.masked_fill(~attention_mask[:, None, None, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)                                      # (B, h, N, d_k)
        return self.w_o(self.merge_heads(context)), attn


# =============================================================================
# Verification suite
# =============================================================================
def banner(title: str):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def verify_variance_preservation() -> None:
    """
    For q, k with i.i.d. zero-mean, unit-variance components:
      Var(q . k) = sum_i Var(q_i k_i) = d_k  ->  Var(q . k / sqrt(d_k)) = 1.
    Empirical check for several d_k, plus why it matters: without scaling the softmax saturates.
    """
    banner("TEST 1: Variance preservation of the 1/sqrt(d_k) scaling")
    torch.manual_seed(42)
    batch, seq = 32, 128
    print(f"{'d_k':>6} | {'Var(q.k) unscaled':>18} | {'expected':>8} | {'Var scaled':>10} | "
          f"{'max softmax (unscaled)':>22} | {'max softmax (scaled)':>20}")
    print("-" * 100)
    ok = True
    for d_k in (16, 64, 256, 1024):
        q = torch.randn(batch, seq, d_k)
        k = torch.randn(batch, seq, d_k)
        unscaled = q @ k.transpose(-2, -1)
        scaled = unscaled / math.sqrt(d_k)
        v_s = scaled.var().item()
        ok &= abs(v_s - 1.0) < 0.1
        sat_u = F.softmax(unscaled, -1).max(-1).values.mean().item()   # how peaked each row is
        sat_s = F.softmax(scaled, -1).max(-1).values.mean().item()
        print(f"{d_k:>6} | {unscaled.var().item():>18.3f} | {d_k:>8} | {v_s:>10.4f} | {sat_u:>22.4f} | {sat_s:>20.4f}")
    print(f"Inputs: mean {q.mean().item():+.4f}, variance {q.var().item():.4f} (zero mean, unit variance)")
    assert ok, "Variance preservation check failed!"
    print("[PASS] Scaled scores keep unit variance for every d_k; unscaled scores grow like d_k and push the "
          "softmax towards one-hot rows (vanishing gradients).")


def verify_head_split_against_loop() -> None:
    """Vectorised head split must equal computing each head separately with its own weight slice."""
    banner("TEST 2: Multi-head reshaping == explicit per-head computation")
    torch.manual_seed(0)
    mha = MultiHeadSelfAttention(d_model=64, num_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 10, 64)
    with torch.no_grad():
        out, attn = mha(x, causal=True)
        heads = []
        for h in range(mha.num_heads):
            sl = slice(h * mha.head_dim, (h + 1) * mha.head_dim)
            qh = x @ mha.w_q.weight[sl].T
            kh = x @ mha.w_k.weight[sl].T
            vh = x @ mha.w_v.weight[sl].T
            s = qh @ kh.transpose(-2, -1) / math.sqrt(mha.head_dim) + mha.causal_mask(10)
            heads.append(F.softmax(s, -1) @ vh)
        ref = mha.w_o(torch.cat(heads, dim=-1))
    err = (out - ref).abs().max().item()
    print(f"shapes: input {tuple(x.shape)} -> output {tuple(out.shape)}, attention {tuple(attn.shape)}")
    print(f"max |vectorised - per-head loop| = {err:.2e}")
    assert err < 1e-5
    print("[PASS] (B, N, h, d_k) -> (B, h, N, d_k) reshaping is correct.")


def verify_causal_mask() -> None:
    """Upper triangle of the attention matrix is exactly 0, rows sum to 1, and future tokens cannot
    change past outputs."""
    banner("TEST 3: Causal masking (-inf above the diagonal)")
    torch.manual_seed(1)
    mha = MultiHeadSelfAttention(d_model=32, num_heads=4, dropout=0.0).eval()
    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        out, attn = mha(x, causal=True)
        upper = torch.triu(attn, diagonal=1).abs().max().item()
        rowsum = (attn.sum(-1) - 1).abs().max().item()
        x2 = x.clone()
        x2[:, 5:] = torch.randn(1, 3, 32)            # change only the future (positions 5..7)
        out2, _ = mha(x2, causal=True)
        past_change = (out[:, :5] - out2[:, :5]).abs().max().item()
    print("Mask for N=5 (0 = visible, -inf = blocked):")
    print(MultiHeadSelfAttention.causal_mask(5))
    print(f"max attention weight above diagonal = {upper:.1e};  max |row sum - 1| = {rowsum:.1e}")
    print(f"max change of outputs 0..4 after editing tokens 5..7 = {past_change:.1e}")
    assert upper == 0.0 and rowsum < 1e-6 and past_change < 1e-6
    print("[PASS] No information flows from future tokens: valid for autoregressive decoding.")


def verify_against_pytorch_reference() -> None:
    """Independent check: same projections through F.scaled_dot_product_attention (test-only reference)."""
    banner("TEST 4: Agreement with PyTorch's reference scaled_dot_product_attention")
    torch.manual_seed(2)
    mha = MultiHeadSelfAttention(d_model=128, num_heads=8, dropout=0.0).eval()
    x = torch.randn(3, 20, 128)
    with torch.no_grad():
        out, _ = mha(x, causal=True)
        q, k, v = (mha.split_heads(w(x)) for w in (mha.w_q, mha.w_k, mha.w_v))
        ref = mha.w_o(mha.merge_heads(F.scaled_dot_product_attention(q, k, v, is_causal=True)))
    err = (out - ref).abs().max().item()
    print(f"max |ours - reference| = {err:.2e}")
    assert err < 1e-5
    print("[PASS] From-scratch attention matches the reference implementation.")


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 03 Part 1 - Multi-Head Self-Attention Core")
    print(f"PyTorch {torch.__version__} | device: cpu")
    verify_variance_preservation()
    verify_head_split_against_loop()
    verify_causal_mask()
    verify_against_pytorch_reference()
    mha = MultiHeadSelfAttention(d_model=256, num_heads=4)
    out, attn = mha(torch.randn(2, 16, 256), causal=True)
    banner("SUMMARY")
    print(f"Demo forward pass: output {tuple(out.shape)}, attention {tuple(attn.shape)}")
    print(f"Parameters: {sum(p.numel() for p in mha.parameters()):,} (4 x d_model^2 = {4 * 256 * 256:,})")
    print("[PASS] All Part 1 checks passed - Subsystem 03 attention matrix stabilised.")
