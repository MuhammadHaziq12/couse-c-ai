# Mission 05 — Dual-Path GraphRAG, Hybrid Search & The Google NotebookLM Grounding Lab (Squad Solution)

**Squad:** Muhammad Haziq  **Course:** Conversational AI — WS 2026/27  
**Waypoint:** Crab Pulsar Remnant / Messier 1 (SEC-05-M01) — AURA Subsystem 05: Dual-Path Associative Memory Core

## Deliverables

| File | Station | Content |
|---|---|---|
| `01_HNSW_Vector_Index.py` | Systems Architect | Pure Python/NumPy HNSW: cosine core, layer assignment `floor(-ln U · m_L)`, `search_layer`, diversity heuristic, benchmark vs flat search at N = 25,000 × 768 (latency, recall@10, distance evaluations, ef trade-off, isotropic stress test) |
| `02_BM25_and_RRF_Combiner.py` | Communications & Protocol Officer | Okapi BM25 (k1 = 1.5, b = 0.75, code-preserving tokeniser, inverted index), RRF (k = 60), dense path = BGE-base 768-d + our HNSW; 20-query benchmark (conceptual / exact codes / mixed) with near-miss decoy codes |
| `03_NotebookLM_RAG_Audit.py` | Data & Payload Specialist | NotebookLM protocol (5 cross-document queries, 3 negative probes), Citation Precision, refusal rate, Audio Overview scores computed from `notebooklm_observations.json` |
| `notebooklm_audit_report.md` | Data & Payload Specialist | Empirical NotebookLM analysis: per-citation audit (123 badges), refusal probe, Audio Overview transcript excerpt, claim check, scores and critique |
| `notebooklm_observations.json`, `audio_overview_transcript.txt` | Data & Payload Specialist | Raw lab record and full Whisper transcript of the 20-minute Audio Overview |
| `04_RAG_Provenance_and_Safety.py` | Security & Ethics Sentinel | Indirect prompt-injection detector (9 heuristic rule families + embedding prototypes), sanitiser, RAG Triad scorer, extractive grounded answers with epistemic refusal, JSON provenance log |
| `provenance_audit_log.json` | Security & Ethics Sentinel | Audit trail of 6 conversation turns (chunk ids, dense/BM25/RRF scores, scans, answer, triad) |
| `ps05_solution.ipynb` | All | Integrated notebook running all four parts (recorded outputs included) |
| `out_01.txt` … `out_04.txt` | All | Recorded terminal output (Colab for Parts 1, 2, 4) |
| `Document_C_USSE_Noosphere_Technical_Archive_Extract.md` | — | Course Document C (corpus for Parts 2–4 and NotebookLM source C) |
| `mission-05-doc.md` / `mission-05-doc.pdf` | All | Squadron documentation |

## Run it

```bash
cd mission-05
python 01_HNSW_Vector_Index.py              # ~2-4 min (index build), --quick for N = 5,000
python 02_BM25_and_RRF_Combiner.py          # BGE via sentence-transformers, or --dense lsa offline
python 03_NotebookLM_RAG_Audit.py           # metrics from notebooklm_observations.json (--print-protocol for the queries)
python 04_RAG_Provenance_and_Safety.py      # writes provenance_audit_log.json
```

Requirements: Python 3.10+, NumPy; scikit-learn (LSA fallback); sentence-transformers (BGE dense path). No API keys.

## Key results

- HNSW (N = 25,000, d = 768): recall@10 = 1.000 with 678 distance evaluations (2.7 % of a flat scan); 1.83 ms vs 7.89 ms flat NumPy and 53.1 ms flat Python on Colab.
- Hybrid retrieval (20 queries): dense wins conceptual queries (MRR 0.75 vs 0.49), BM25 wins exact codes (1.00 vs 0.88), RRF best overall (MRR 0.94, Hit@1 0.90).
- NotebookLM: Citation Precision 83/123 = 0.675 strict (0.829 lenient), 74/74 claims cited, 3/3 epistemic refusals; Audio Overview 4/4/4.
- Safety: IPI detector recall 13/14 with 0/14 false positives; buoy payload quarantined, telemetry kept; faithfulness 1.00 grounded vs 0.00 hallucinated.

## Squad Station Authorization

| Station Role | Officer | Sign-off |
|---|---|:-:|
| Systems Architect | Muhammad Haziq | ☒ |
| Communications & Protocol Officer | Muhammad Haziq | ☒ |
| Data & Payload Specialist | Muhammad Haziq | ☒ |
| Security & Ethics Sentinel | Muhammad Haziq | ☒ |

Commit message: `feat(ps05): restore AURA Subsystem 05 Dual-Path Associative Memory Core (SEC-05-M01)`
