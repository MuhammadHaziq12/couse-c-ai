# Mission 10 — SEC-10-VOID (Boötes Deep Void): Semantic Entropy, Dual-LLM/CaMeL Shield & gen_ai.* Observability

**Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)**

| Station | File | Run |
| :--- | :--- | :--- |
| Systems Architect | `telemetry_trace_architect.py` | `python3 telemetry_trace_architect.py` |
| Communications & Protocol Officer | `dual_defense_injection_protocol.py` | `python3 dual_defense_injection_protocol.py` |
| Data & Payload Specialist | `semantic_entropy_estimator.py` | `python3 semantic_entropy_estimator.py` |
| Security & Ethics Sentinel | `redteam_privilege_sentinel.py` | `python3 redteam_privilege_sentinel.py` |
| Integration (extra) | `void_shield_pipeline.py` | `python3 void_shield_pipeline.py` |

Pure Python 3 standard library — no GPU, no API key, no Colab needed. `opentelemetry-sdk` is optional:
if installed, finished spans are mirrored into the real OpenTelemetry SDK automatically.

* `verification_output.txt` — recorded output of the four station suites (all `[PASS]`).
* `pipeline_output.txt` — recorded output of the integrated pipeline.
* `mission-10-doc.md` / `mission-10-doc.pdf` — squadron documentation (PDF also goes to Moodle).

Headline results: circuit breaker cuts a 28 350-token runaway to 3 150 tokens; semantic entropy 0.0 nats on
paraphrases vs 1.3863 nats on confabulation (AUROC 1.000 vs 0.650 for lexical entropy on a synthetic set);
Dual-LLM + CaMeL 0/24 hijacks vs 24/24 for a naive agent; required red-team ASR 0/4 = 0 %; scanner alone still
lets 4/8 held-out attacks through, but the full pipeline fires 0/6 restricted actuators.
