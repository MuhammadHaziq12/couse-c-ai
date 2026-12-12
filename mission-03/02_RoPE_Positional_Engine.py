"""
Mission 03 - Part 2: Communications & Protocol Officer
Rotary Positional Embeddings (RoPE, Su et al. 2021): complex 2D planar rotation,
relative-shift invariance proof + test, context-length extrapolation check,
and a RoPE vs. ALiBi attention-decay curve and heatmap.

Run:  python 02_RoPE_Positional_Engine.py      -> terminal report + rope_vs_alibi_decay.png

Mathematics
-----------
Pair the head dimensions (x_{2j}, x_{2j+1}) into complex numbers z_j = x_{2j} + i x_{2j+1},
j = 0 .. d/2 - 1, with frequencies  theta_j = base^{-2j/d}  (= base^{-2(i-1)/d} for i = j + 1).
RoPE at position m multiplies each pair by the unit complex number e^{i m theta_j}:
        RoPE(x, m)_j = z_j * e^{i m theta_j}          (a planar rotation by angle m theta_j)
For a query q at position m and a key k at position n, the real dot product equals
        <RoPE(q,m), RoPE(k,n)> = Re sum_j q_j conj(k_j) e^{i (m - n) theta_j} =: g(q, k, m - n)
because |e^{i a}| = 1 and e^{i m t} conj(e^{i n t}) = e^{i (m-n) t}. Hence the score depends only on
the RELATIVE offset m - n, and shifting both positions by any delta leaves it unchanged.
"""

import math
import os
from typing import Tuple

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0,
                         dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """cis(m * theta_j) = e^{i m theta_j} for m = 0..end-1 -> complex tensor (end, dim // 2)."""
    assert dim % 2 == 0, "Dimension must be even for RoPE 2D pairing."
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim))       # theta_j = base^{-2j/d}
    t = torch.arange(end, dtype=dtype)
    angles = torch.outer(t, freqs)                                               # (end, dim/2): m * theta_j
    return torch.polar(torch.ones_like(angles), angles)


def freqs_cis_at(dim: int, positions, theta: float = 10000.0,
                 dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """e^{i m theta_j} only for the given positions (avoids a huge table for very large m)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim))
    angles = torch.outer(torch.as_tensor(positions, dtype=dtype), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Rotate a Query or Key tensor.
    x: (batch, heads, seq_len, head_dim);  freqs_cis: (seq_len, head_dim // 2) for the SAME positions.
    Each consecutive pair (x_{2j}, x_{2j+1}) is rotated by the angle m * theta_j.
    """
    real_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xc = torch.view_as_complex(x.to(real_dtype).reshape(*x.shape[:-1], -1, 2).contiguous())
    rotated = xc * freqs_cis.to(xc.dtype)[None, None, :, :]
    return torch.view_as_real(rotated).flatten(-2).type_as(x)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor,
                     freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper (LLaMA-style API): rotate queries and keys with the same frequencies."""
    return apply_rope(xq, freqs_cis), apply_rope(xk, freqs_cis)


def rope_dot(q: torch.Tensor, k: torch.Tensor, m: int, n: int, freqs_cis: torch.Tensor) -> float:
    """<RoPE(q, m), RoPE(k, n)> for single vectors q, k of shape (head_dim,)."""
    qm = apply_rope(q.view(1, 1, 1, -1), freqs_cis[m:m + 1])
    kn = apply_rope(k.view(1, 1, 1, -1), freqs_cis[n:n + 1])
    return (qm * kn).sum().item()


def banner(title: str):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# =============================================================================
# Verification suite
# =============================================================================
def verify_rotation_properties() -> None:
    banner("TEST 1: RoPE is a pure rotation (norm-preserving, position 0 = identity)")
    torch.manual_seed(0)
    d = 64
    f = precompute_freqs_cis(d, 512, dtype=torch.float64)
    x = torch.randn(2, 4, 512, d, dtype=torch.float64)
    xr = apply_rope(x, f)
    norm_err = (xr.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()
    id_err = (xr[:, :, 0] - x[:, :, 0]).abs().max().item()
    print(f"max | ||RoPE(x)|| - ||x|| | = {norm_err:.2e};  max |RoPE(x, 0) - x| = {id_err:.2e}")
    print(f"theta_j = 10000^(-2j/d): theta_0 = {1.0:.4f} rad/token ... theta_31 = {10000 ** (-62 / 64):.6f} rad/token")
    assert norm_err < 1e-10 and id_err < 1e-12
    print("[PASS] Rotation preserves vector length; only the angle (position) changes.")


def verify_relative_invariance() -> None:
    banner("TEST 2: Relative-shift invariance  <RoPE(q,m),RoPE(k,n)> = <RoPE(q,m+delta),RoPE(k,n+delta)>")
    torch.manual_seed(42)
    d, max_len = 64, 4096
    f64 = precompute_freqs_cis(d, max_len, dtype=torch.float64)
    q = torch.randn(d, dtype=torch.float64)
    k = torch.randn(d, dtype=torch.float64)
    print(f"{'m':>5} {'n':>5} {'delta':>6} | {'<q_m, k_n>':>14} | {'<q_(m+d), k_(n+d)>':>19} | {'|diff|':>9}")
    print("-" * 70)
    worst = 0.0
    for m, n, delta in [(10, 25, 40), (0, 7, 1000), (300, 12, 2500), (3000, 3001, 1), (5, 5, 3333)]:
        a, b = rope_dot(q, k, m, n, f64), rope_dot(q, k, m + delta, n + delta, f64)
        worst = max(worst, abs(a - b))
        print(f"{m:>5} {n:>5} {delta:>6} | {a:>14.8f} | {b:>19.8f} | {abs(a - b):>9.1e}")
    # random sweep
    g = torch.Generator().manual_seed(7)
    for _ in range(500):
        m, n = torch.randint(0, 2000, (2,), generator=g).tolist()
        delta = int(torch.randint(-min(m, n), 2000, (1,), generator=g))
        worst = max(worst, abs(rope_dot(q, k, m, n, f64) - rope_dot(q, k, m + delta, n + delta, f64)))
    # closed form g(q, k, m - n)
    m, n = 10, 25
    qc = torch.view_as_complex(q.view(-1, 2).contiguous())
    kc = torch.view_as_complex(k.view(-1, 2).contiguous())
    thetas = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    g_closed = (qc * kc.conj() * torch.exp(1j * (m - n) * thetas)).real.sum().item()
    print(f"\nWorst |diff| over 505 (m, n, delta) triples (float64): {worst:.2e}")
    print(f"Closed form g(q, k, m-n) = Re sum q_j conj(k_j) e^(i(m-n)theta_j) = {g_closed:.8f}  "
          f"vs RoPE dot {rope_dot(q, k, m, n, f64):.8f}")
    # contrast: absolute sinusoidal ADDITIVE embeddings are not shift-invariant
    pe = torch.zeros(max_len, d, dtype=torch.float64)
    pos = torch.arange(max_len, dtype=torch.float64)[:, None]
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * thetas), torch.cos(pos * thetas)
    abs_a = ((q + pe[10]) @ (k + pe[25])).item()
    abs_b = ((q + pe[50]) @ (k + pe[65])).item()
    print(f"Contrast - additive sinusoidal PE: <q+p10, k+p25> = {abs_a:.4f} vs <q+p50, k+p65> = {abs_b:.4f} "
          f"(diff {abs(abs_a - abs_b):.3f})")
    assert worst < 1e-9 and abs(g_closed - rope_dot(q, k, m, n, f64)) < 1e-9
    print("[PASS] RoPE scores depend only on m - n; additive absolute embeddings do not have this property.")


def evaluate_extrapolation_precision() -> None:
    banner("TEST 3: Context-length extrapolation - numerical precision at large absolute positions")
    torch.manual_seed(3)
    d, rel = 128, 15
    q, k = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
    print(f"Fixed relative offset m - n = {rel}. Reference: positions (0, {rel}) in float64.")
    ref = None
    print(f"{'absolute position m':>20} | {'float64 |error|':>16} | {'float32 |error|':>16}")
    print("-" * 60)
    for m in (0, 1_000, 10_000, 100_000, 1_000_000):
        vals = {}
        for dt in (torch.float64, torch.float32):
            f = freqs_cis_at(d, [m + rel, m], dtype=dt)             # row 0: position m+rel, row 1: m
            vals[dt] = rope_dot(q.to(dt), k.to(dt), 0, 1, f)
        if ref is None:
            ref = vals[torch.float64]
        print(f"{m:>20,} | {abs(vals[torch.float64] - ref):>16.2e} | {abs(vals[torch.float32] - ref):>16.2e}")
    print("Exact in theory, but float32 angles m*theta_j lose precision as m grows (float32 spacing near 1e6 "
          "is 0.0625 rad): long-context RoPE needs float32/64 angle computation or position scaling "
          "(e.g. Position Interpolation, NTK-aware scaling, YaRN) to extrapolate beyond the trained length.")


def plot_rope_vs_alibi(path: str) -> None:
    banner("TEST 4: Attention decay with distance - RoPE vs. ALiBi")
    d, n_keys, s0 = 128, 512, 8.0
    thetas = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    dist = torch.arange(n_keys, dtype=torch.float64)
    # q = k = constant vector scaled so that the unrotated scaled score is s0
    rope_logit = s0 * torch.cos(dist[:, None] * thetas[None, :]).mean(-1)          # s0 * mean_j cos(D theta_j)
    slopes = {"ALiBi m=1/2": 0.5, "ALiBi m=1/16": 1 / 16, "ALiBi m=1/256": 1 / 256}  # 8-head slopes 2^-h
    alibi_logits = {k: s0 - m * dist for k, m in slopes.items()}
    w_rope = torch.softmax(rope_logit, 0)
    w_alibi = {k: torch.softmax(v, 0) for k, v in alibi_logits.items()}

    print(f"{'distance':>9} | {'RoPE logit':>10} | " + " | ".join(f"{k:>13}" for k in slopes))
    for D in (0, 1, 4, 16, 64, 128, 256, 511):
        print(f"{D:>9} | {rope_logit[D].item():>10.3f} | " +
              " | ".join(f"{alibi_logits[k][D].item():>13.3f}" for k in slopes))
    print("RoPE: smooth, oscillating long-term decay (no hard penalty). ALiBi: strictly linear penalty -m*distance.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[skip] matplotlib not installed - plot not written")
        return
    n_h = 64
    i = torch.arange(n_h, dtype=torch.float64)
    rel_m = (i[:, None] - i[None, :])
    causal = rel_m >= 0
    rope_map = s0 * torch.cos(rel_m.abs()[..., None] * thetas).mean(-1)
    alibi_map = s0 - (1 / 16) * rel_m.abs()
    rope_map = torch.softmax(rope_map.masked_fill(~causal, float("-inf")), -1)
    alibi_map = torch.softmax(alibi_map.masked_fill(~causal, float("-inf")), -1)

    fig = plt.figure(figsize=(15, 4.6))
    ax = fig.add_subplot(1, 3, 1)
    ax.plot(dist, rope_logit, label="RoPE (q = k, d = 128)", lw=2)
    for k, v in alibi_logits.items():
        ax.plot(dist, v, "--", label=k)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_ylim(-10, 9)
    ax.set_xlabel("relative distance |m - n| (tokens)")
    ax.set_ylabel("attention logit")
    ax.set_title("Attention-logit decay with distance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    for j, (title, mat) in enumerate([("RoPE causal attention weights", rope_map),
                                      ("ALiBi (m=1/16) causal attention weights", alibi_map)]):
        a = fig.add_subplot(1, 3, 2 + j)
        im = a.imshow(mat.numpy() ** 0.5, cmap="magma", origin="upper")
        a.set_title(title)
        a.set_xlabel("key position n")
        a.set_ylabel("query position m")
        fig.colorbar(im, ax=a, fraction=0.046, label="sqrt(weight)")
    fig.suptitle("USSE Noosphere SEC-03-M45 - RoPE relative decay vs. ALiBi linear distance penalty")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"[ok] plot written -> {path}")


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 03 Part 2 - RoPE Positional Engine")
    print(f"PyTorch {torch.__version__}")
    verify_rotation_properties()
    verify_relative_invariance()
    evaluate_extrapolation_precision()
    plot_rope_vs_alibi(os.path.join(HERE, "rope_vs_alibi_decay.png"))
    banner("SUMMARY")
    print("[PASS] All Part 2 checks passed - RoPE engine verified.")
