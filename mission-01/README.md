# Mission 01 — The Architecture of Argument & Dialogic Protocols (Squad Solution)

**Squad:** Muhammad Haziq  **Course:** Conversational AI — WS 2026/27

## Deliverables

| File | Station | Content |
|---|---|---|
| `01_Alignment_Brief.md` | Knowledge & Memory Archivist | *Euthyphro* vs Galileo's *Dialogue*, LLM evaluation, AURA's grounding prompts |
| `02_Socratic_Protocol_Map.md` | Protocol & Interface Specialist | Elenchus state machine (Mermaid), conditional logic, pseudocode, JSON schemas |
| `03_Galilean_Sandbox.md` | Security & Ethical Navigator | Salviati / Simplicio / Sagredo, "Ship Below Deck" thought experiment, safety audit |
| `04_dialogic_engine.py` | Core Architect | Runnable engine: Socratic state loop + Galilean 3-agent debate via Claude / ChatGPT / Gemini |
| `05_Execution_Transcript.txt` | All | Full dialogue transcript produced by the engine |
| `05_execution_trace.json` | All | Machine-readable trace of every state transition / debate turn |
| `mission-01-doc.md` / `mission-01-doc.pdf` | All | Compiled squadron documentation (all parts in one document) |

## Run it (VS Code + Antigravity)

No packages to install: the engine uses only the Python standard library (Python 3.9+).

```bash
cd mission-01
cp .env.example .env          # then paste ONE API key into .env  (never commit .env!)
python 04_dialogic_engine.py --provider gemini      # or: claude | openai | auto
```

Useful options:

```bash
python 04_dialogic_engine.py --provider mock                      # offline smoke test (scripted)
python 04_dialogic_engine.py --debate-providers claude,gemini,openai   # one model per persona
python 04_dialogic_engine.py --claim "An AI is honest if it never states a falsehood." --rounds 3
python 04_dialogic_engine.py --max-refinements 2                  # makes aporia more likely
```

Model names can be overridden with `CLAUDE_MODEL`, `OPENAI_MODEL`, `GEMINI_MODEL` in `.env`.

Exit code `0` means the run finished and the built-in trace validation passed.

## Squad Station Authorization

- [x] **Lead Architect:** Code execution & repository layout verified. (name: Muhammad Haziq)
- [x] **Protocol Specialist:** State-machine logic & schema formats verified. (name: Muhammad Haziq)
- [x] **Knowledge Archivist:** Alignment brief & prompt context verified. (name: Muhammad Haziq)
- [x] **Security Navigator:** Ethics sandbox & safety audit verified. (name: Muhammad Haziq)
