# Mission 03 — Part 4: Security & Ethics Sentinel
## FlashAttention IO Analysis & KV-Cache Denial-of-Service Audit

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

### Squadron Sign-Off
- [x] Systems Architect: Muhammad Haziq
- [x] Communications Officer: Muhammad Haziq
- [x] Data Specialist: Muhammad Haziq
- [x] Security Sentinel: Muhammad Haziq
