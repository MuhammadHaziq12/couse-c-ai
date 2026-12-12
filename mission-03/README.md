# Mission 03 — Multi-Head Attention, RoPE Vector Rotation & Grouped-Query KV-Cache Optimization (Squad Solution)

**Squad:** Muhammad Haziq  **Course:** Conversational AI — WS 2026/27  
**Waypoint:** Pleiades Open Cluster (SEC-03-M45) — AURA Subsystem 03

## Deliverables

| File | Station | Content |
|---|---|---|
| `01_MultiHead_Attention_Core.py` | Systems Architect | Pure-PyTorch `MultiHeadSelfAttention` (W_Q, W_K, W_V, W_O), head reshaping, causal mask, variance-preservation test + 3 correctness tests |
| `02_RoPE_Positional_Engine.py` | Communications & Protocol Officer | `apply_rope(x, freqs_cis)`, relative-shift invariance (proof + test), extrapolation precision, RoPE vs ALiBi decay plot |
| `rope_vs_alibi_decay.png` | Communications & Protocol Officer | Attention-decay curve and heatmaps (generated) |
| `03_GQA_and_KVCache_Benchmark.py` | Data & Payload Specialist | `GQAAttention`, `KVCache`, cache-correctness test, MHA / GQA 4:1 / MQA 32:1 benchmark (MB, GB/s @50 tok/s, ms/token), KV-cache DoS simulation |
| `04_Memory_Hierarchy_and_Safety_Audit.md` | Security & Ethics Sentinel | FlashAttention IO derivation, KV-cache DoS / OOM scenario, PagedAttention & MLA mitigation |
| `ps03_solution.ipynb` | All | Notebook that runs all three scripts and shows the plot |
| `out_01.txt`, `out_02.txt`, `out_03.txt` | All | Recorded terminal output (Google Colab, PyTorch 2.14.1, Tesla T4) |
| `mission-03-doc.md` / `mission-03-doc.pdf` | All | Compiled squadron documentation including the recorded terminal output |

## Run it

```bash
cd mission-03
python 01_MultiHead_Attention_Core.py
python 02_RoPE_Positional_Engine.py        # writes rope_vs_alibi_decay.png
python 03_GQA_and_KVCache_Benchmark.py     # uses CUDA if available (fp16), else CPU (fp32)
```

Requirements: PyTorch 2.4+, matplotlib (for the plot). No API keys.

## Squad Station Authorization

- [x] **Systems Architect:** `MultiHeadSelfAttention`, causal masking and variance test verified. (name: Muhammad Haziq)
- [x] **Communications & Protocol Officer:** RoPE engine and relative invariance verified. (name: Muhammad Haziq)
- [x] **Data & Payload Specialist:** GQA layer, KV cache and benchmark verified. (name: Muhammad Haziq)
- [x] **Security & Ethics Sentinel:** FlashAttention IO, DoS and mitigation audit verified. (name: Muhammad Haziq)
