# Mission 02 — FST Dialogue Systems, Lovelace's Objection & Noisy Channels (Squad Solution)

**Squad:** Muhammad Haziq  **Course:** Conversational AI — WS 2026/27  
**Waypoint:** Sirius Binary System (SEC-02-CMA) — AURA Subsystem 02

## Deliverables

| File | Station | Content |
|---|---|---|
| `01_Lovelace_Inquiry_Brief.md` | Data & Payload Specialist | Lovelace & Turing objections, 5-question Anti-Turing protocol, answer key, LLM evaluation |
| `01_anti_turing_responses.md` | Data & Payload Specialist | Verbatim LLM responses to the 5 questions (generated) |
| `02_FST_and_Noisy_Protocol.md` | Communications & Protocol Officer | `FSTDialogueManager` (5 states, slot memory, regex rules) + Noisy Channel Protocol |
| `03_Entropy_Hazard_Audit.md` | Security & Ethics Sentinel | 5 FST stress tests with documented breakage + Shannon entropy & hazard analysis |
| `03_stress_test_log.md` | Security & Ethics Sentinel | Full stress-test output (generated) |
| `website_fst_success.png`, `website_fst_sirius_b.png` | Security & Ethics Sentinel | Screenshots of the course website's FST workbench test (audit §1.3) |
| `04_fst_noisy_simulator.py` | Systems Architect | FST class, noisy channel, 10-turn simulator, probe, stress tests, entropy metrics |
| `05_Noisy_Interrogation_Transcript.md` | All | 10-turn noisy conversation transcripts, FST state traces, channel metrics (generated) |
| `05_noisy_trace.json` | All | Machine-readable trace of both runs (generated) |
| `mission-02-doc.md` / `mission-02-doc.pdf` | All | Compiled squadron documentation (all parts in one document) |

## Run it

No packages to install: the script uses only the Python standard library (Python 3.9+).

```bash
cd mission-02
python 04_fst_noisy_simulator.py --provider gemini     # key in GEMINI_API_KEY or .env
python 04_fst_noisy_simulator.py --provider mock       # offline test (scripted pilot, no probe)
python 04_fst_noisy_simulator.py --stress-only         # only the deterministic FST stress tests
```

## Squad Station Authorization

- [x] **Systems Architect:** Simulator script execution & repo layout verified. (name: Muhammad Haziq)
- [x] **Communications & Protocol Officer:** FST class implementation & noise token injection verified. (name: Muhammad Haziq)
- [x] **Data & Payload Specialist:** Anti-Turing probe & Lovelace brief verified. (name: Muhammad Haziq)
- [x] **Security & Ethics Sentinel:** FST stress tests & entropy hazard audit verified. (name: Muhammad Haziq)
