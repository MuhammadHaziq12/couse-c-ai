"""
Mission 03 - Part 3: Data & Payload Specialist
Grouped-Query Attention (GQA), stateful KV-Cache for autoregressive decoding,
MHA vs GQA 4:1 vs MQA 32:1 benchmark (memory, bandwidth, latency) and KV-cache DoS simulation.

Run:  python 03_GQA_and_KVCache_Benchmark.py
Uses CUDA (float16) if available, otherwise CPU (float32). Peak RAM on CPU ~3 GB.

Reference model for the benchmark: LLaMA-3-8B-like decoder - 32 layers, d_model 4096,
32 query heads of head_dim 128, KV cache stored in float16 (2 bytes per element).
  MHA      = 32 KV heads (32:32)
  GQA 4:1  =  8 KV heads (32:8, the LLaMA-3 configuration)
  MQA 32:1 =  1 KV head  (32:1)
"""

import math
import statistics
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVCache:
    """
    Pre-allocated Key/Value buffer (B, H_kv, max_seq_len, head_dim) for autoregressive decoding.
    Each decoding step appends the new token's (K_t, V_t) slice instead of recomputing K, V for the
    whole prefix: per step O(1) new projections instead of O(t).
    """

    def __init__(self, max_batch_size: int, max_seq_len: int, n_kv_heads: int, head_dim: int,
                 device="cpu", dtype=torch.float32):
        shape = (max_batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.max_seq_len = max_seq_len
        self.seq_len = 0

    def update(self, k_val: torch.Tensor, v_val: torch.Tensor,
               start_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write new slices at positions start_pos .. start_pos+s-1; return all cached K, V so far."""
        b, h, s, _ = k_val.shape
        if start_pos + s > self.max_seq_len:
            raise RuntimeError(f"KV cache overflow: {start_pos + s} > max_seq_len {self.max_seq_len}")
        self.k_cache[:b, :h, start_pos:start_pos + s] = k_val
        self.v_cache[:b, :h, start_pos:start_pos + s] = v_val
        self.seq_len = start_pos + s
        return self.k_cache[:b, :h, :self.seq_len], self.v_cache[:b, :h, :self.seq_len]

    def append(self, k_val: torch.Tensor, v_val: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append at the current end (sequential decoding)."""
        return self.update(k_val, v_val, self.seq_len)

    def reset(self):
        self.seq_len = 0

    def allocated_mb(self) -> float:
        return self.k_cache.element_size() * (self.k_cache.nelement() + self.v_cache.nelement()) / 2 ** 20

    def used_mb(self) -> float:
        frac = self.seq_len / self.max_seq_len
        return self.allocated_mb() * frac


class GQAAttention(nn.Module):
    """
    Grouped-Query Attention: H_Q query heads share H_KV key/value heads (group size g = H_Q / H_KV).
    Query head h uses KV head h // g.  H_KV = H_Q -> MHA;  H_KV = 1 -> MQA.
    Three mathematically identical kernels:
      * mode="repeat":    torch.repeat_interleave copies K, V up to H_Q heads (as in the ps03 directive)
      * mode="broadcast": Q as (B, H_KV, g, s, d) times K as (B, H_KV, 1, T, d) - a 5-D broadcasting
                          matmul; PyTorch silently expands (copies) K, V to g groups -> slow (our 1st run)
      * mode="grouped":   folds the g query heads of a group into the row dimension,
                          Q as (B, H_KV, g*s, d) times K^T as (B, H_KV, d, T): a plain batched matmul
                          that reads each cached K, V exactly once and never copies them (default)
    """

    def __init__(self, d_model: int = 1024, num_q_heads: int = 16, num_kv_heads: int = 4,
                 head_dim: Optional[int] = None):
        super().__init__()
        assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group = num_q_heads // num_kv_heads
        self.head_dim = head_dim or d_model // num_q_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.w_q = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(num_q_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0, kv_cache: Optional[KVCache] = None,
                mode: str = "grouped") -> torch.Tensor:
        b, s, _ = x.shape
        q = self.w_q(x).view(b, s, self.num_q_heads, self.head_dim).transpose(1, 2)    # (b, Hq, s, d)
        k = self.w_k(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)   # (b, Hkv, s, d)
        v = self.w_v(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, start_pos)                                   # (b, Hkv, T, d)
        t = k.shape[2]

        # causal mask in absolute positions: query i (= start_pos + row) may see keys j <= i
        mask = None
        if s > 1:
            qpos = torch.arange(start_pos, start_pos + s, device=x.device)[:, None]
            kpos = torch.arange(t, device=x.device)[None, :]
            mask = kpos > qpos                                                         # True = blocked

        if mode == "repeat":
            k_r = torch.repeat_interleave(k, repeats=self.group, dim=1)                # (b, Hq, T, d)
            v_r = torch.repeat_interleave(v, repeats=self.group, dim=1)
            scores = torch.matmul(q, k_r.transpose(-2, -1)) * self.scale              # (b, Hq, s, T)
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            out = torch.matmul(F.softmax(scores.float(), dim=-1).to(v_r.dtype), v_r)
        elif mode == "broadcast":
            qg = q.view(b, self.num_kv_heads, self.group, s, self.head_dim)            # heads h = j*g + r
            scores = torch.matmul(qg, k.unsqueeze(2).transpose(-2, -1)) * self.scale  # (b, Hkv, g, s, T)
            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))
            out = torch.matmul(F.softmax(scores.float(), dim=-1).to(v.dtype), v.unsqueeze(2))
            out = out.reshape(b, self.num_q_heads, s, self.head_dim)
        elif mode == "grouped":
            qf = q.reshape(b, self.num_kv_heads, self.group * s, self.head_dim)        # rows = (r, i) g-major
            scores = torch.matmul(qf, k.transpose(-2, -1)) * self.scale              # (b, Hkv, g*s, T)
            if mask is not None:
                scores = scores.masked_fill(mask.repeat(self.group, 1), float("-inf"))
            out = torch.matmul(F.softmax(scores.float(), dim=-1).to(v.dtype), v)      # (b, Hkv, g*s, d)
            out = out.view(b, self.num_q_heads, s, self.head_dim)
        else:
            raise ValueError(mode)
        return self.w_o(out.transpose(1, 2).contiguous().view(b, s, self.num_q_heads * self.head_dim))


# =============================================================================
# Verification
# =============================================================================
def banner(title: str):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def verify_grouping() -> None:
    banner("TEST 1: GQA head grouping (32 query heads : 8 KV heads)")
    torch.manual_seed(0)
    layer = GQAAttention(d_model=256, num_q_heads=32, num_kv_heads=8, head_dim=8).eval()
    kv = torch.arange(8.0).view(1, 8, 1, 1).expand(1, 8, 3, 2)          # KV head j filled with value j
    mapped = torch.repeat_interleave(kv, 4, dim=1)[0, :, 0, 0].long().tolist()
    print(f"query head -> KV head: {mapped}")
    assert mapped == [h // 4 for h in range(32)]
    x = torch.randn(2, 12, 256)
    with torch.no_grad():
        a, b, c = layer(x, mode="repeat"), layer(x, mode="broadcast"), layer(x, mode="grouped")
    e1, e2 = (a - b).abs().max().item(), (a - c).abs().max().item()
    print(f"max |repeat_interleave - 5-D broadcast| = {e1:.2e};  max |repeat_interleave - folded grouped| = {e2:.2e}")
    assert e1 < 1e-5 and e2 < 1e-5
    print("[PASS] Query head h uses KV head h // 4; all three kernels are identical.")


def verify_kv_cache() -> None:
    banner("TEST 2: KV-cache decoding == full causal forward pass")
    torch.manual_seed(1)
    for hkv, name in ((8, "MHA 8:8"), (2, "GQA 4:1"), (1, "MQA 8:1")):
        layer = GQAAttention(d_model=128, num_q_heads=8, num_kv_heads=hkv).eval()
        x = torch.randn(2, 20, 128)
        with torch.no_grad():
            full = layer(x)                                       # all 20 tokens at once (causal)
            cache = KVCache(2, 32, hkv, layer.head_dim)
            outs = [layer(x[:, :6], start_pos=0, kv_cache=cache)]  # prefill 6 tokens
            for t in range(6, 20):                                # then decode one token at a time
                outs.append(layer(x[:, t:t + 1], start_pos=t, kv_cache=cache))
            inc = torch.cat(outs, dim=1)
        err = (full - inc).abs().max().item()
        print(f"{name:8s}: max |full - prefill+cached decode| = {err:.2e}   cache length = {cache.seq_len}, "
              f"allocated {cache.allocated_mb() * 1024:.1f} KiB, used {cache.used_mb() * 1024:.1f} KiB")
        assert err < 1e-5
    print("[PASS] Cached decoding reproduces the full forward pass exactly, for MHA, GQA and MQA.")


# =============================================================================
# Benchmark
# =============================================================================
LAYERS, HQ, HEAD_DIM, D_MODEL, BYTES = 32, 32, 128, 4096, 2      # LLaMA-3-8B-like, fp16 cache
VARIANTS = [("MHA 32:32", 32), ("GQA 4:1 (32:8)", 8), ("MQA 32:1", 1)]
SEQ_LENS = [1024, 4096, 16384, 32768]
TOKENS_PER_S = 50
H100_HBM = 3.35e12                                                # bytes/s (H100 SXM HBM3)


def kv_bytes(n: int, hkv: int, layers: int = LAYERS) -> int:
    """K and V, all layers, batch 1:  2 * L * H_kv * d_head * N * bytes."""
    return 2 * layers * hkv * HEAD_DIM * n * BYTES


def measure_decode_ms(n: int, hkv: int, device, dtype, mode="grouped", reps=None) -> float:
    """Wall-clock time of ONE decoding step of ONE attention layer with N cached tokens."""
    torch.manual_seed(0)
    layer = GQAAttention(D_MODEL, HQ, hkv, HEAD_DIM).to(device=device, dtype=dtype).eval()
    cache = KVCache(1, n + 1, hkv, HEAD_DIM, device=device, dtype=dtype)
    cache.k_cache.normal_()
    cache.v_cache.normal_()
    x = torch.randn(1, 1, D_MODEL, device=device, dtype=dtype)
    reps = reps or (20 if device.type == "cuda" else 5)
    times = []
    with torch.no_grad():
        for i in range(reps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            layer(x, start_pos=n, kv_cache=cache, mode=mode)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i:                                               # first call = warm-up
                times.append((time.perf_counter() - t0) * 1e3)
    del layer, cache
    return statistics.median(times)


def run_benchmark() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    banner("BENCHMARK: KV-cache memory, bandwidth and decoding latency - MHA vs GQA 4:1 vs MQA 32:1")
    print(f"Model: {LAYERS} layers, {HQ} query heads x head_dim {HEAD_DIM} (d_model {D_MODEL}), KV cache in fp16, batch 1")
    print(f"Measurement device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), "
          f"compute dtype {dtype}")
    print("Columns: KV MB = cache size, all 32 layers (MiB, fp16) | GB/s = KV bytes read per token x 50 tok/s |\n"
          "         meas. ms = measured 1-layer decode step on this device | H100 ms = 32-layer HBM-bound estimate "
          "(KV bytes / 3.35 TB/s)")
    hdr = f"{'N':>6} | {'Variant':<15} | {'KV MB':>10} | {'GB/s @50tok/s':>13} | {'meas. ms (1 layer)':>18} | {'H100 ms (32 layers)':>19} | {'vs MHA':>7}"
    print(hdr)
    print("-" * len(hdr))
    for n in SEQ_LENS:
        base = kv_bytes(n, 32)
        for name, hkv in VARIANTS:
            nb = kv_bytes(n, hkv)
            ms = measure_decode_ms(n, hkv, device, dtype)
            print(f"{n:>6} | {name:<15} | {nb / 2 ** 20:>10.1f} | {nb * TOKENS_PER_S / 1e9:>13.2f} | "
                  f"{ms:>18.3f} | {nb / H100_HBM * 1e3:>19.3f} | {nb / base:>6.1%}")
        print("-" * len(hdr))
    print("Memory and bandwidth scale linearly with N and with H_KV: GQA 4:1 needs 25 %, MQA 32:1 3.1 % of MHA.")

    n = 16384
    t = {m: measure_decode_ms(n, 8, device, dtype, mode=m) for m in ("repeat", "broadcast", "grouped")}
    t_mha = measure_decode_ms(n, 32, device, dtype)
    print(f"\nKernel comparison, GQA 4:1, N={n}, 1 layer (MHA reference {t_mha:.3f} ms):")
    for m, label in (("repeat", "repeat_interleave (copies K,V to 32 heads)"),
                     ("broadcast", "5-D broadcasting matmul (implicit expand)"),
                     ("grouped", "folded grouped matmul (no copy)")):
        print(f"  {label:<44} {t[m]:8.3f} ms   ({t[m] / t_mha:5.2f} x MHA)")
    best = min(t, key=t.get)
    print(f"Fastest GQA kernel here: {best}. A GQA kernel is only faster than MHA if it reads each cached KV head "
          f"once; kernels that materialise copies spend the saved bandwidth on memory copies.")


def simulate_kv_dos() -> None:
    banner("KV-CACHE DENIAL-OF-SERVICE SIMULATION (80 GB GPU, LLaMA-3-8B-like model)")
    gpu, weights, overhead = 80e9, 8.03e9 * 2, 4e9                  # bytes
    free = gpu - weights - overhead
    n_attack = 65536
    print(f"GPU 80 GB - weights {weights / 1e9:.1f} GB (8.03B params, fp16) - runtime overhead 4 GB "
          f"= {free / 1e9:.1f} GB for KV caches")
    per_token = {"MHA 32:32": kv_bytes(1, 32), "GQA 4:1": kv_bytes(1, 8), "MQA 32:1": kv_bytes(1, 1),
                 "MLA (d_c=512, +64 RoPE)": 576 * LAYERS * BYTES}
    hdr = (f"{'Variant':<24} | {'KV/token':>9} | {'1 session @65,536':>17} | {'sessions to OOM':>15} | "
           f"{'paged, 2,048 used':>17}")
    print(hdr)
    print("-" * len(hdr))
    for name, bpt in per_token.items():
        sess = bpt * n_attack
        paged = bpt * 2048
        print(f"{name:<24} | {bpt / 1024:>6.0f} KiB | {sess / 1e9:>14.2f} GB | {math.floor(free / sess):>15d} | "
              f"{math.floor(free / paged):>17,d}")
    print("Sessions to OOM: concurrent sessions that each reserve the maximum context (contiguous pre-allocation).\n"
          "The (N+1)-th session triggers CUDA OOM. 'paged': PagedAttention allocates 16-token blocks only for tokens\n"
          "actually present; an attacker who requests 65,536 tokens but uses 2,048 no longer exhausts memory.")


if __name__ == "__main__":
    print("USSE NOOSPHERE - Mission 03 Part 3 - GQA & KV-Cache Benchmark")
    print(f"PyTorch {torch.__version__}")
    verify_grouping()
    verify_kv_cache()
    run_benchmark()
    simulate_kv_dos()
    banner("SUMMARY")
    print("[PASS] All Part 3 checks passed - KV-cache transceiver optimised.")
