# Mission 03 — Multi-Head Attention, RoPE Vector Rotation & Grouped-Query KV-Cache Optimization

**Course:** Conversational AI (WS 2026/27) — Week 3: Modern Transformer Architectures and Architectural Divergence  
**Waypoint:** Pleiades Open Cluster (`SEC-03-M45`, 444 ly from Sol) — AURA Subsystem 03  
**Squadron:** Muhammad Haziq  
**Public GitHub Repository URL:** https://github.com/MuhammadHaziq12/couse-c-ai (folder `mission-03/`)  
**Submission Date:** 2026-12-12

## Squadron Roster & Station Sign-Off

| Station Role | Officer | Deliverable | Status |
|:--|:--|:--|:--|
| Systems Architect | Muhammad Haziq | `01_MultiHead_Attention_Core.py` | PASS (4/4 tests) |
| Communications & Protocol Officer | Muhammad Haziq | `02_RoPE_Positional_Engine.py`, `rope_vs_alibi_decay.png` | PASS (plot generated) |
| Data & Payload Specialist | Muhammad Haziq | `03_GQA_and_KVCache_Benchmark.py` | PASS (benchmark + DoS simulation) |
| Security & Ethics Sentinel | Muhammad Haziq | `04_Memory_Hierarchy_and_Safety_Audit.md` | Complete |

**Execution environment:** Google Colab, PyTorch 2.14.1+cu130, NVIDIA Tesla T4 (Parts 1–2 run on CPU, Part 3 on CUDA fp16). All scripts run with `python <filename>.py`; `ps03_solution.ipynb` runs all three. The full terminal output of each script is reproduced below (also in `out_01.txt`, `out_02.txt`, `out_03.txt`).

**Results at a glance**

- **Part 1:** From-scratch multi-head attention matches PyTorch's reference to 1.8·10⁻⁷. The causal mask blocks all future information (exactly 0 leakage). The $1/\sqrt{d_k}$ scaling keeps the score variance at 1.00 for $d_k$ = 16…1024, whereas unscaled variance grows like $d_k$ and pushes softmax rows towards one-hot (max weight 0.94 at $d_k$ = 1024).
- **Part 2:** RoPE is shift-invariant to 8·10⁻¹³ over 505 position triples, while additive sinusoidal embeddings are not (difference 2.38). float32 RoPE loses precision at large absolute positions (error 0.11 at position 10⁶). The decay plot contrasts RoPE's smooth oscillating decay with ALiBi's linear penalty.
- **Part 3:** GQA head mapping is verified, and KV-cache decoding equals the full forward pass (≤ 1.5·10⁻⁷). GQA 4:1 needs 25 % and MQA 32:1 3.1 % of MHA's KV memory and bandwidth (16 GiB → 4 GiB → 0.5 GiB at N = 32,768). Measured on the T4, MQA is 5× faster than MHA at N = 32,768, and the copy-free GQA kernel is 0.74× MHA time in the kernel comparison, while kernels that copy K/V are 3–4× *slower* than MHA.
- **Part 4:** FlashAttention IO derived ($\Theta(Nd + N^2 d^2/M)$, 22–26× less HBM traffic in our example). The KV-cache DoS simulation shows that one 80 GB GPU OOMs at the **2nd** max-context MHA session (7th for GQA). PagedAttention and MLA are evaluated as defences.

---

## Part 1 — Systems Architect: Multi-Head Self-Attention from Scratch

**Implementation (`MultiHeadSelfAttention(nn.Module)`):** no `nn.MultiheadAttention`; only `nn.Linear` weight matrices and tensor operations.

1. **Linear projections:** $W_Q, W_K, W_V, W_O \in \mathbb{R}^{d_{model} \times d_{model}}$ (bias-free `nn.Linear`; 4·256² = 262,144 parameters for $d_{model}$ = 256).
2. **Multi-head reshaping:** `split_heads`: (B, N, d_model) → view (B, N, h, d_k) → transpose (B, h, N, d_k); `merge_heads` inverts it.
3. **Causal masking:** additive mask `triu(full(-inf), diagonal=1)`, i.e. 0 on/below the diagonal and −∞ above it, applied before softmax. An optional key-padding mask is also supported.
4. **Variance preservation:** for i.i.d. zero-mean, unit-variance $q, k$: $\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k$, hence $\operatorname{Var}(q \cdot k / \sqrt{d_k}) = 1$.

**Verification:** TEST 1 is the required variance test. TESTS 2–4 additionally check the head split against an explicit per-head loop, the causality (editing future tokens changes nothing in the past), and agreement with PyTorch's `scaled_dot_product_attention`, which is used only as a test reference.

```text
USSE NOOSPHERE - Mission 03 Part 1 - Multi-Head Self-Attention Core
PyTorch 2.14.1+cu130 | device: cpu

==============================================================================
TEST 1: Variance preservation of the 1/sqrt(d_k) scaling
==============================================================================
   d_k |  Var(q.k) unscaled | expected | Var scaled | max softmax (unscaled) | max softmax (scaled)
----------------------------------------------------------------------------------------------------
    16 |             16.311 |       16 |     1.0195 |                 0.5258 |               0.0691
    64 |             64.030 |       64 |     1.0005 |                 0.7716 |               0.0687
   256 |            255.447 |      256 |     0.9978 |                 0.8860 |               0.0680
  1024 |           1023.974 |     1024 |     1.0000 |                 0.9413 |               0.0685
Inputs: mean +0.0000, variance 1.0000 (zero mean, unit variance)
[PASS] Scaled scores keep unit variance for every d_k; unscaled scores grow like d_k and push the softmax towards one-hot rows (vanishing gradients).

==============================================================================
TEST 2: Multi-head reshaping == explicit per-head computation
==============================================================================
shapes: input (2, 10, 64) -> output (2, 10, 64), attention (2, 4, 10, 10)
max |vectorised - per-head loop| = 0.00e+00
[PASS] (B, N, h, d_k) -> (B, h, N, d_k) reshaping is correct.

==============================================================================
TEST 3: Causal masking (-inf above the diagonal)
==============================================================================
Mask for N=5 (0 = visible, -inf = blocked):
tensor([[0., -inf, -inf, -inf, -inf],
        [0., 0., -inf, -inf, -inf],
        [0., 0., 0., -inf, -inf],
        [0., 0., 0., 0., -inf],
        [0., 0., 0., 0., 0.]])
max attention weight above diagonal = 0.0e+00;  max |row sum - 1| = 1.2e-07
max change of outputs 0..4 after editing tokens 5..7 = 0.0e+00
[PASS] No information flows from future tokens: valid for autoregressive decoding.

==============================================================================
TEST 4: Agreement with PyTorch's reference scaled_dot_product_attention
==============================================================================
max |ours - reference| = 1.79e-07
[PASS] From-scratch attention matches the reference implementation.

==============================================================================
SUMMARY
==============================================================================
Demo forward pass: output (2, 16, 256), attention (2, 4, 16, 16)
Parameters: 262,144 (4 x d_model^2 = 262,144)
[PASS] All Part 1 checks passed - Subsystem 03 attention matrix stabilised.
```

**Interpretation.** Without scaling, the score variance equals $d_k$ (16.3, 64.0, 255.4, 1024.0), and the average largest softmax weight per row climbs from 0.53 to 0.94: the distribution collapses towards one-hot, so gradients for all other tokens vanish. With scaling, the variance stays at 1.00 ± 0.02 and rows remain soft (max weight ≈ 0.07 over 128 keys), independent of head size.

---

## Part 2 — Communications & Protocol Officer: RoPE Positional Engine

**Implementation:** `precompute_freqs_cis(dim, end, theta)` computes $e^{i m \theta_j}$ with $\theta_j = \text{base}^{-2j/d}$ (= base$^{-2(i-1)/d}$ with $i = j+1$). `apply_rope(x, freqs_cis)` views consecutive dimension pairs as complex numbers $z_j = x_{2j} + i\,x_{2j+1}$ and multiplies them by $e^{i m \theta_j}$, a planar rotation by angle $m\theta_j$. `apply_rotary_emb(xq, xk, freqs_cis)` is the LLaMA-style wrapper.

**Proof of relative invariance.** For query $q$ at position $m$ and key $k$ at position $n$ (complex pair notation):

$$\langle \text{RoPE}(q,m), \text{RoPE}(k,n)\rangle = \operatorname{Re}\sum_j q_j e^{i m\theta_j}\,\overline{k_j e^{i n\theta_j}} = \operatorname{Re}\sum_j q_j \overline{k_j}\, e^{i(m-n)\theta_j} = g(q, k, m-n).$$

The score depends only on $m - n$, so $\langle \text{RoPE}(q,m), \text{RoPE}(k,n)\rangle = \langle \text{RoPE}(q,m+\delta), \text{RoPE}(k,n+\delta)\rangle$ for every translation $\delta$. Because $|e^{i a}| = 1$, RoPE also preserves vector norms.

```text
USSE NOOSPHERE - Mission 03 Part 2 - RoPE Positional Engine
PyTorch 2.14.1+cu130

==============================================================================
TEST 1: RoPE is a pure rotation (norm-preserving, position 0 = identity)
==============================================================================
max | ||RoPE(x)|| - ||x|| | = 1.78e-15;  max |RoPE(x, 0) - x| = 0.00e+00
theta_j = 10000^(-2j/d): theta_0 = 1.0000 rad/token ... theta_31 = 0.000133 rad/token
[PASS] Rotation preserves vector length; only the angle (position) changes.

==============================================================================
TEST 2: Relative-shift invariance  <RoPE(q,m),RoPE(k,n)> = <RoPE(q,m+delta),RoPE(k,n+delta)>
==============================================================================
    m     n  delta |     <q_m, k_n> |  <q_(m+d), k_(n+d)> |    |diff|
----------------------------------------------------------------------
   10    25     40 |     9.83936823 |          9.83936823 |   1.1e-14
    0     7   1000 |    10.12857094 |         10.12857094 |   9.2e-14
  300    12   2500 |    18.93865917 |         18.93865917 |   1.6e-13
 3000  3001      1 |     8.09521896 |          8.09521896 |   2.2e-13
    5     5   3333 |    10.50023169 |         10.50023169 |   1.8e-15

Worst |diff| over 505 (m, n, delta) triples (float64): 8.25e-13
Closed form g(q, k, m-n) = Re sum q_j conj(k_j) e^(i(m-n)theta_j) = 9.83936823  vs RoPE dot 9.83936823
Contrast - additive sinusoidal PE: <q+p10, k+p25> = 36.1856 vs <q+p50, k+p65> = 38.5628 (diff 2.377)
[PASS] RoPE scores depend only on m - n; additive absolute embeddings do not have this property.

==============================================================================
TEST 3: Context-length extrapolation - numerical precision at large absolute positions
==============================================================================
Fixed relative offset m - n = 15. Reference: positions (0, 15) in float64.
 absolute position m |  float64 |error| |  float32 |error|
------------------------------------------------------------
                   0 |         0.00e+00 |         2.98e-07
               1,000 |         1.38e-13 |         5.64e-05
              10,000 |         2.90e-13 |         1.87e-04
             100,000 |         5.30e-12 |         2.23e-03
           1,000,000 |         9.77e-11 |         1.09e-01
Exact in theory, but float32 angles m*theta_j lose precision as m grows (float32 spacing near 1e6 is 0.0625 rad): long-context RoPE needs float32/64 angle computation or position scaling (e.g. Position Interpolation, NTK-aware scaling, YaRN) to extrapolate beyond the trained length.

==============================================================================
TEST 4: Attention decay with distance - RoPE vs. ALiBi
==============================================================================
 distance | RoPE logit |   ALiBi m=1/2 |  ALiBi m=1/16 | ALiBi m=1/256
        0 |      8.000 |         8.000 |         8.000 |         8.000
        1 |      7.762 |         7.500 |         7.938 |         7.996
        4 |      6.073 |         6.000 |         7.750 |         7.984
       16 |      4.963 |         0.000 |         7.000 |         7.938
       64 |      3.815 |       -24.000 |         4.000 |         7.750
      128 |      2.662 |       -56.000 |         0.000 |         7.500
      256 |      2.566 |      -120.000 |        -8.000 |         7.000
      511 |      1.691 |      -247.500 |       -23.938 |         6.004
RoPE: smooth, oscillating long-term decay (no hard penalty). ALiBi: strictly linear penalty -m*distance.
[ok] plot written -> rope_vs_alibi_decay.png

==============================================================================
SUMMARY
==============================================================================
[PASS] All Part 2 checks passed - RoPE engine verified.
```

![RoPE relative decay vs. ALiBi linear distance penalty (left: attention logit vs. distance; middle/right: causal attention-weight heatmaps)](rope_vs_alibi_decay.png)

**Interpretation.**

- **Invariance:** empirically exact (≤ 8.3·10⁻¹³ in float64), matching the closed form $g(q,k,m-n)$ to 8 decimals. Additive absolute embeddings change the score under translation (36.19 vs 38.56).
- **Extrapolation:** mathematically, RoPE works at any position. *Numerically*, float32 angles $m\theta_j$ degrade: the error grows from 3·10⁻⁷ at $m = 0$ to 0.11 at $m = 10^6$. More importantly, a model only sees rotation angles up to its training length, which is why long-context models rescale positions (Position Interpolation, NTK-aware scaling, YaRN) rather than extrapolate raw RoPE.
- **RoPE vs ALiBi:** RoPE's logit for aligned vectors decays smoothly and *oscillates* (8.0 → 1.7 over 511 tokens, never a hard cutoff), so distant tokens remain reachable when content matches. ALiBi subtracts a strictly linear penalty $m \cdot |i-j|$: a steep head ($m = 1/2$) sees only the last few tokens, a flat head ($m = 1/256$) sees almost uniformly. The heatmaps show RoPE's concentrated band with faint long-range stripes, against ALiBi's smooth exponential fade.

---

## Part 3 — Data & Payload Specialist: GQA & KV-Cache Benchmark

**Implementation:**

- **`GQAAttention`:** configurable $H_Q$ : $H_{KV}$ ($H_{KV} = H_Q$ gives MHA, $H_{KV} = 1$ gives MQA); query head $h$ uses KV head $h // g$ with $g = H_Q/H_{KV}$. Three numerically identical kernels:
  1. `repeat_interleave`, as named in the directive;
  2. a 5-D broadcasting matmul;
  3. a **folded grouped** matmul that treats the $g$ query heads of a group as extra rows, so cached K/V are read once and never copied (default).
- A **causal mask in absolute positions** makes multi-token prefill with a cache correct. The starter had no mask, so cached decoding would not have matched a full forward pass.
- **`KVCache`:** pre-allocated (B, H_KV, max_len, d_head) buffers; `update`/`append` write the new single-token slices and return the cached prefix; `allocated_mb()` / `used_mb()`.
- **Benchmark:** a LLaMA-3-8B-like model (32 layers, 32 query heads × 128, fp16 cache):
  - KV MB is the cache of all 32 layers;
  - GB/s = bytes read per generated token × 50 tokens/s (each step reads the whole cache);
  - latency = **measured** median time of one decode step of one attention layer on the T4, plus a 32-layer HBM-bound **estimate** for an H100 (KV bytes / 3.35 TB/s).

```text
USSE NOOSPHERE - Mission 03 Part 3 - GQA & KV-Cache Benchmark
PyTorch 2.14.1+cu130

====================================================================================================
TEST 1: GQA head grouping (32 query heads : 8 KV heads)
====================================================================================================
query head -> KV head: [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7]
max |repeat_interleave - 5-D broadcast| = 0.00e+00;  max |repeat_interleave - folded grouped| = 0.00e+00
[PASS] Query head h uses KV head h // 4; all three kernels are identical.

====================================================================================================
TEST 2: KV-cache decoding == full causal forward pass
====================================================================================================
MHA 8:8 : max |full - prefill+cached decode| = 1.19e-07   cache length = 20, allocated 64.0 KiB, used 40.0 KiB
GQA 4:1 : max |full - prefill+cached decode| = 1.49e-07   cache length = 20, allocated 16.0 KiB, used 10.0 KiB
MQA 8:1 : max |full - prefill+cached decode| = 1.49e-07   cache length = 20, allocated 8.0 KiB, used 5.0 KiB
[PASS] Cached decoding reproduces the full forward pass exactly, for MHA, GQA and MQA.

====================================================================================================
BENCHMARK: KV-cache memory, bandwidth and decoding latency - MHA vs GQA 4:1 vs MQA 32:1
====================================================================================================
Model: 32 layers, 32 query heads x head_dim 128 (d_model 4096), KV cache in fp16, batch 1
Measurement device: cuda (Tesla T4), compute dtype torch.float16
Columns: KV MB = cache size, all 32 layers (MiB, fp16) | GB/s = KV bytes read per token x 50 tok/s |
         meas. ms = measured 1-layer decode step on this device | H100 ms = 32-layer HBM-bound estimate (KV bytes / 3.35 TB/s)
     N | Variant         |      KV MB | GB/s @50tok/s | meas. ms (1 layer) | H100 ms (32 layers) |  vs MHA
----------------------------------------------------------------------------------------------------------
  1024 | MHA 32:32       |      512.0 |         26.84 |              0.772 |               0.160 | 100.0%
  1024 | GQA 4:1 (32:8)  |      128.0 |          6.71 |              0.610 |               0.040 |  25.0%
  1024 | MQA 32:1        |       16.0 |          0.84 |              0.589 |               0.005 |   3.1%
----------------------------------------------------------------------------------------------------------
  4096 | MHA 32:32       |     2048.0 |        107.37 |              1.110 |               0.641 | 100.0%
  4096 | GQA 4:1 (32:8)  |      512.0 |         26.84 |              0.950 |               0.160 |  25.0%
  4096 | MQA 32:1        |       64.0 |          3.36 |              0.699 |               0.020 |   3.1%
----------------------------------------------------------------------------------------------------------
 16384 | MHA 32:32       |     8192.0 |        429.50 |              2.495 |               2.564 | 100.0%
 16384 | GQA 4:1 (32:8)  |     2048.0 |        107.37 |              2.413 |               0.641 |  25.0%
 16384 | MQA 32:1        |      256.0 |         13.42 |              0.666 |               0.080 |   3.1%
----------------------------------------------------------------------------------------------------------
 32768 | MHA 32:32       |    16384.0 |        858.99 |              4.314 |               5.128 | 100.0%
 32768 | GQA 4:1 (32:8)  |     4096.0 |        214.75 |              4.470 |               1.282 |  25.0%
 32768 | MQA 32:1        |      512.0 |         26.84 |              0.868 |               0.160 |   3.1%
----------------------------------------------------------------------------------------------------------
Memory and bandwidth scale linearly with N and with H_KV: GQA 4:1 needs 25 %, MQA 32:1 3.1 % of MHA.

Kernel comparison, GQA 4:1, N=16384, 1 layer (MHA reference 1.862 ms):
  repeat_interleave (copies K,V to 32 heads)      5.893 ms   ( 3.17 x MHA)
  5-D broadcasting matmul (implicit expand)       7.279 ms   ( 3.91 x MHA)
  folded grouped matmul (no copy)                 1.387 ms   ( 0.74 x MHA)
Fastest GQA kernel here: grouped. A GQA kernel is only faster than MHA if it reads each cached KV head once; kernels that materialise copies spend the saved bandwidth on memory copies.

====================================================================================================
KV-CACHE DENIAL-OF-SERVICE SIMULATION (80 GB GPU, LLaMA-3-8B-like model)
====================================================================================================
GPU 80 GB - weights 16.1 GB (8.03B params, fp16) - runtime overhead 4 GB = 59.9 GB for KV caches
Variant                  |  KV/token | 1 session @65,536 | sessions to OOM | paged, 2,048 used
----------------------------------------------------------------------------------------------
MHA 32:32                |    512 KiB |          34.36 GB |               1 |                55
GQA 4:1                  |    128 KiB |           8.59 GB |               6 |               223
MQA 32:1                 |     16 KiB |           1.07 GB |              55 |             1,786
MLA (d_c=512, +64 RoPE)  |     36 KiB |           2.42 GB |              24 |               793
Sessions to OOM: concurrent sessions that each reserve the maximum context (contiguous pre-allocation).
The (N+1)-th session triggers CUDA OOM. 'paged': PagedAttention allocates 16-token blocks only for tokens
actually present; an attacker who requests 65,536 tokens but uses 2,048 no longer exhausts memory.

====================================================================================================
SUMMARY
====================================================================================================
[PASS] All Part 3 checks passed - KV-cache transceiver optimised.
```

**Interpretation.**

1. **Memory and bandwidth (exact):** both scale linearly with $N$ and $H_{KV}$. At $N = 32{,}768$, MHA needs **16 GiB** of KV cache and **859 GB/s** to generate 50 tokens/s, which a T4 (≈ 320 GB/s) cannot deliver at all and which takes a quarter of an H100's bandwidth. GQA 4:1 needs 4 GiB and 215 GB/s; MQA 32:1 needs 0.5 GiB and 27 GB/s.
2. **Measured latency:**
   - At small $N$, all variants take ≈ 0.6–1.1 ms, because the step is dominated by the four $4096 \times 4096$ projections (about 0.13 GB of weights read per step) and kernel-launch overhead, not by the cache.
   - At long context, the cache dominates. **MQA is 5.0× faster than MHA at $N = 32{,}768$** (0.87 vs 4.31 ms).
   - In the dedicated kernel comparison ($N = 16{,}384$), the **copy-free GQA kernel took 0.74× the MHA time**. Kernels that materialise copies of K/V were 3.2× (`repeat_interleave`) and 3.9× (5-D broadcast) **slower than MHA**.
   - In the main sweep, GQA at large $N$ only matched MHA (4.47 vs 4.31 ms). Repeated MHA timings at the same $N$ also varied (1.86 vs 2.50 ms), so differences below ~1.5× are within the noise of a shared Colab T4 running eager PyTorch.
3. **Lesson from our first run.** Our first version used the 5-D broadcasting matmul as the default GQA kernel. On the T4 it made GQA **4.9× slower than MHA** at $N = 32{,}768$ (14.87 vs 3.06 ms) and 4.0× slower at $N = 16{,}384$ (10.11 vs 2.53 ms), even though GQA moves 4× fewer cache bytes. PyTorch silently expands the shared K/V to all query heads before the matmul, so the bandwidth saving is spent on copies. We replaced it with the folded kernel; the comparison above is the before/after evidence.
4. **Conclusion:** the *memory* benefit of GQA/MQA is guaranteed by construction. The *speed* benefit appears only if the kernel reads each KV head once, which is why production systems rely on fused attention kernels (FlashAttention / FlashDecoding, vLLM's paged kernels) instead of eager tensor operations.

---

## Part 4 — Security & Ethics Sentinel: Memory Hierarchy & Safety Audit

*(Full text of `04_Memory_Hierarchy_and_Safety_Audit.md`.)*


**Starship Operational Unit:** USSE Noosphere Bridge Crew  
**Waypoint:** Pleiades Open Cluster (`SEC-03-M45`, 444 ly from Sol)  
**Subsystem 03:** Distributed Multi-Head Attention Mesh & KV-Cache Transceiver  
**Officer Name / Squadron:** Muhammad Haziq  
**Evidence:** `03_GQA_and_KVCache_Benchmark.py` (`run_benchmark()`, `simulate_kv_dos()`)

---

### Section 1: FlashAttention IO Complexity Derivation

#### 1.1 Hardware Memory Hierarchy

Attention on a GPU is limited less by arithmetic than by **moving data between two kinds of memory**:

| Level | NVIDIA A100 (FlashAttention paper) | NVIDIA H100 SXM | Role |
|---|---|---|---|
| **SRAM** (on-chip shared memory / L1, per SM) | 192 KB × 108 SMs, ≈ 19 TB/s aggregate | up to 228 KB × 132 SMs (plus 50 MB L2 shared by all SMs) | tiny, very fast working memory |
| **HBM** (off-chip DRAM) | 40–80 GB, 1.5–2.0 TB/s | 80 GB HBM3, 3.35 TB/s | large, ≈ 10× slower |

> **Correction to the template.** The template states "SRAM … capacity ~50 MB per SM". That is not right: the ~50 MB figure is the H100's **L2 cache for the whole chip**. Programmable SRAM per streaming multiprocessor is about **0.2 MB**. This matters for the derivation below, because $M$ (the SRAM size available to one thread block) is in the 10⁵-element range, not 10⁷.

Notation: sequence length $N$, head dimension $d$, SRAM size $M$ (in elements), with $d \le M \le Nd$.

#### 1.2 Standard Attention IO Complexity

Standard (un-tiled) attention runs three separate kernels, each reading its inputs from HBM and writing its outputs back:

| Step | HBM reads | HBM writes |
|---|---|---|
| $S = QK^\top / \sqrt{d}$ | $Q, K$: $2Nd$ | $S$: $N^2$ |
| $P = \operatorname{softmax}(S)$ (+ mask) | $S$: $N^2$ | $P$: $N^2$ |
| $O = PV$ | $P$: $N^2$, $V$: $Nd$ | $O$: $Nd$ |
| **Total** | | $4Nd + 4N^2 = \Theta(Nd + N^2)$ |

$$\text{IO}_{\text{Standard}} = \Theta(N d + N^2)$$

**Why the $N^2$ term saturates the memory bus beyond $N \approx 8192$.** The $N^2$ matrices dominate as soon as $N \gg d$:

- At $N = 8192$ and $d = 128$: $N^2 / (Nd) = N / d = 64$, so 98 % of the traffic is the score matrix.
- At $N = 32{,}768$: one head moves $4N^2 \approx 4.3 \times 10^9$ elements, i.e. **8.6 GB in fp16**, for a single layer and a single head. At 3.35 TB/s that is ≈ 2.6 ms of pure memory traffic per head per layer, while the matrix multiplications themselves would take a fraction of that on tensor cores.
- The $N \times N$ matrix also has to *exist* in HBM: 2 GiB per head at $N = 32{,}768$, which is how long-context requests turn into out-of-memory failures (Section 2).

#### 1.3 FlashAttention SRAM Tiling Derivation

FlashAttention (Dao et al., 2022) never writes $S$ or $P$ to HBM:

1. Split $K, V$ into blocks of $B_c = \Theta(M/d)$ rows and $Q, O$ into blocks of $B_r = \Theta(\min(M/d,\, d))$ rows, so that one block each of $Q, K, V, O$ fits in SRAM ($\approx 4 B d \le M$).
2. **Outer loop** over the $T_c = N / B_c$ key/value blocks: load $K_j, V_j$ into SRAM **once**.
3. **Inner loop** over all query blocks $Q_i$: compute $S_{ij} = Q_i K_j^\top$ in SRAM, update the output with the **online softmax**. A running row maximum $m_i$ and normaliser $\ell_i$ allow exact rescaling:
   $$m_i^{\text{new}} = \max(m_i, \operatorname{rowmax}(S_{ij})), \qquad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}}\ell_i + \operatorname{rowsum}\big(e^{S_{ij} - m_i^{\text{new}}}\big),$$
   $$O_i \leftarrow \frac{1}{\ell_i^{\text{new}}}\Big(e^{m_i - m_i^{\text{new}}}\ell_i\,O_i + e^{S_{ij} - m_i^{\text{new}}} V_j\Big).$$
4. Write $O_i$ (and the statistics $m, \ell$) back to HBM.

**Counting HBM accesses:**
- $K$ and $V$ are read exactly once: $\Theta(Nd)$.
- For each of the $T_c$ outer iterations, all of $Q$ and $O$ are read (and $O$ written): $\Theta(Nd)$ per pass, so $\Theta(T_c \cdot Nd) = \Theta\!\left(\frac{N}{M/d} \cdot Nd\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)$.

$$\boxed{\text{IO}_{\text{Flash}} = \Theta\!\left(N d + \frac{N^2 d^2}{M}\right)}$$

**Reduction.** The quadratic term shrinks by a factor of about $M / d^2$. With $d = 128$, $d^2 = 16{,}384$, and $M \approx 10^5$ fp16 elements (192–228 KB), the $N^2$ term is cut by roughly 6×. Because the separate $N^2$ writes and re-reads of $S$ and $P$ disappear completely, the total in our example is 22–26× lower:

| ($N = 32{,}768$, $d = 128$, fp16) | HBM element accesses |
|---|---|
| Standard: $4Nd + 4N^2$ | $4.31 \times 10^9$ (8.6 GB) |
| FlashAttention, $M = 192$ KB (98,304 elements) | $1.96 \times 10^8$ (≈ 22× less) |
| FlashAttention, $M = 228$ KB (116,736 elements) | $1.68 \times 10^8$ (≈ 26× less) |

FlashAttention is also **exact** (not an approximation), and its extra memory is linear, $O(N)$ for $m, \ell$, instead of $O(N^2)$. Dao et al. also prove that no exact attention algorithm can asymptotically beat $\Theta(N^2 d^2 / M)$ HBM accesses for all $M$ in $[d, Nd]$. **FlashAttention-3** (Shah et al., 2024) keeps this IO complexity and adds Hopper-specific overlap (asynchronous TMA loads, warp specialisation, interleaving softmax with matmuls) and FP8 support.

> The ps03 briefing summarises this as "reducing HBM traffic from $O(N^2)$ to $O(N)$". More precisely, the *memory footprint* drops from $O(N^2)$ to $O(N)$, while the *traffic* drops from $\Theta(Nd + N^2)$ to $\Theta(Nd + N^2 d^2 / M)$: still quadratic in $N$, but with a constant reduced by $M/d^2$ and with the $S, P$ round-trips removed.

---

### Section 2: KV-Cache Denial-of-Service (DoS) Simulation

#### 2.1 Threat Scenario

FlashAttention removes the $N^2$ *score* matrix, but autoregressive decoding must still keep the **KV cache**, which grows **linearly** with every token of every session:

$$\text{Bytes} = 2\ (K,V) \times 2\ (\text{fp16}) \times L \times H_{\text{KV}} \times d_{\text{head}} \times N \times B$$

Scenario: a rogue client (or a compromised relay station) opens many **concurrent streaming sessions**, each requesting the maximum context $N = 65{,}536$ and continuing multi-turn dialogue indefinitely. The serving stack pre-allocates a contiguous cache per session for its maximum length, as many simple servers and our `KVCache` class do.

**Mainframe:** one 80 GB GPU serving a LLaMA-3-8B-like model (32 layers, 32 query heads, $d_{\text{head}} = 128$).  
Budget: 80 GB − 16.1 GB weights (8.03 B parameters × 2 bytes) − 4 GB runtime overhead = **59.9 GB for KV caches**.

#### 2.2 Simulation Results (`simulate_kv_dos()`)

| Attention variant | KV per token | One session at $N = 65{,}536$ | Concurrent max-context sessions before OOM | Sessions if paged and only 2,048 tokens used |
|---|---|---|---|---|
| MHA 32:32 | 512 KiB | 34.36 GB | **1**: the 2nd session triggers CUDA OOM | 55 |
| GQA 4:1 (32:8) | 128 KiB | 8.59 GB | **6** | 223 |
| MQA 32:1 | 16 KiB | 1.07 GB | **55** | 1,786 |
| MLA ($d_c = 512$ + 64 RoPE dims) | 36 KiB | 2.42 GB | **24** | 793 |

**Point of failure.** With standard MHA, **the second max-context session** exceeds the budget. The allocator raises `torch.cuda.OutOfMemoryError` (a CUDA OOM panic). Every user on that GPU is then affected: the request fails, or the server must evict and re-compute caches, and latency collapses. Even with GQA, **seven** hostile sessions suffice. The attack is cheap: it costs the attacker only HTTP connections plus prompt tokens, while the defender pays for reserved GPU memory.

The benchmark table in `03_GQA_and_KVCache_Benchmark.py` shows the second resource being attacked, **bandwidth**. At $N = 32{,}768$, generating 50 tokens/s requires reading the whole cache every step: 859 GB/s for MHA, 215 GB/s for GQA 4:1, 27 GB/s for MQA. A few long sessions therefore saturate even an H100's 3.35 TB/s, and the latency of every co-located request rises.

#### 2.3 Contributing factors

1. **Contiguous pre-allocation for the maximum length:** memory is reserved for tokens that may never exist (internal fragmentation).
2. **Variable-length sessions:** freed caches leave holes that a new long session cannot use (external fragmentation).
3. **No per-client quota or admission control:** nothing limits how many long sessions one identity may hold.
4. **Unbounded multi-turn growth:** each turn re-sends and extends the context.

---

### Section 3: Modern Architectural Mitigations

#### 3.1 PagedAttention (vLLM)

PagedAttention (Kwon et al., SOSP 2023) applies **operating-system virtual memory** to the KV cache:

- The cache is split into fixed-size **blocks** (e.g. 16 tokens). A per-sequence **block table** maps logical token positions to physical blocks anywhere in GPU memory, and the attention kernel follows the table.
- Blocks are allocated **on demand** as tokens are generated, so **internal fragmentation** is limited to the last, partly filled block of each sequence (< 16 tokens). There is **no external fragmentation**, because any free block can serve any sequence.
- Sequences that share a prefix (system prompt, parallel sampling, beam search) can **share physical blocks** with copy-on-write.
- The authors report that earlier systems wasted 60–80 % of KV-cache memory, against under 4 % in vLLM, giving 2–4× higher throughput at the same latency.

**Against our DoS scenario:** paging defeats the *cheap* attack. A session that *requests* 65,536 tokens but has only 2,048 occupies 2,048 tokens' worth of blocks: GQA capacity rises from 6 to 223 sessions in the table above. Paging does **not** stop an attacker who actually fills 65,536 tokens per session. The block pool then runs dry just as before, and vLLM must preempt (swap out or recompute) sequences. **Paging must therefore be combined with policy:** per-client token and session quotas, maximum context length per tenant, rate limiting, and eviction that prefers the offending client.

#### 3.2 Multi-Head Latent Attention (MLA / DeepSeek-V2 & V3)

MLA attacks the **size per token** instead of the allocation pattern:

- Keys and values are produced from one **low-rank latent vector** per token, $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$ with $d_c = 512$. Per-head keys and values are reconstructed by up-projections $k_t = W^{UK} c_t^{KV}$, $v_t = W^{UV} c_t^{KV}$. Only $c_t^{KV}$ is cached.
- RoPE cannot be folded into the up-projection, so a small **decoupled RoPE key** $k_t^R \in \mathbb{R}^{64}$, shared across heads, is cached as well.
- At inference, $W^{UK}$ can be **absorbed** into the query projection and $W^{UV}$ into the output projection, so the full per-head keys and values never need to be materialised.

**KV-cache size per token per layer:**

| Scheme | Cached elements per token per layer | Example | Relative to MHA of the same model |
|---|---|---|---|
| MHA | $2 H d_h$ | our model: $2 \cdot 32 \cdot 128 = 8{,}192$ | 100 % |
| GQA 4:1 | $2 H_{KV} d_h$ | $2 \cdot 8 \cdot 128 = 2{,}048$ | 25 % |
| MQA | $2 d_h$ | $256$ | 3.1 % |
| **MLA** | $d_c + d_h^R$ | $512 + 64 = 576$ | 7.0 % of our MHA. For DeepSeek-V3 itself (128 heads × 128): $576$ vs $32{,}768$, i.e. **57× smaller** |

MLA reaches a cache between MQA and GQA in size, while keeping per-head expressivity through the up-projections. DeepSeek-V2 reports a **93.3 % KV-cache reduction** compared with DeepSeek 67B. In our DoS simulation, MLA raises the number of max-context sessions from 1 (MHA) to 24.

#### 3.3 Recommended defence-in-depth for the USSE Noosphere

| Layer | Measure | Threat removed |
|---|---|---|
| Architecture | GQA or MLA (smaller cache per token) | Lowers the cost per token: 4–57× more sessions per GPU |
| Kernel | FlashAttention (no $N^2$ buffers) | Prevents OOM from the score matrix in long prefill |
| Memory manager | PagedAttention (on-demand blocks, prefix sharing) | Removes fragmentation and reserved-but-unused memory |
| Policy | Per-client token and session quotas, max context per tier, rate limits, preemption of the heaviest client | Bounds what a single identity can consume, which architecture alone cannot do |
| Monitoring | Alert on KV-pool utilisation and on per-client growth rate | Detects the attack before OOM |

---

### References
- Dao, T. et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS.
- Shah, J. et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision.*
- Kwon, W. et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP.
- DeepSeek-AI (2024). *DeepSeek-V2* and *DeepSeek-V3 Technical Report* (Multi-Head Latent Attention).
- Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP.
- Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (MQA).

---


---

## Repository structure (folder `mission-03/`)

```text
mission-03/
├── 01_MultiHead_Attention_Core.py
├── 02_RoPE_Positional_Engine.py
├── 03_GQA_and_KVCache_Benchmark.py
├── 04_Memory_Hierarchy_and_Safety_Audit.md
├── ps03_solution.ipynb
├── rope_vs_alibi_decay.png
├── out_01.txt  out_02.txt  out_03.txt        (recorded terminal output)
├── mission-03-doc.md / mission-03-doc.pdf     (this document)
└── README.md
```

Commit message per ps03 protocol: `feat(ps03): restore AURA Subsystem 03 Spatial Attention Mesh (SEC-03-M45)`
