# Mission 06 — The Autonomous Warp State Machine & Deliberation Loop (Squad Solution)

**Squadron:** Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)  
**Course:** Conversational AI — WS 2026/27 · Week 6: The Agentic Shift — System 1 vs. System 2 Thinking  
**Waypoint:** Eta Carinae & Homunculus Nebula (SEC-06-CAR) — AURA Subsystem 06

**Main deliverable: [`ps06_solution.ipynb`](ps06_solution.ipynb)** — all parts + the 4 required `assert` test suites (last cell), with recorded outputs.

| File | Station | Content |
|---|---|---|
| `01_Agent_State_Machine.py` | Systems Architect | `AgentState` Enum (7 states), `@dataclass Agent`, `step()` = one edge of the graph, step budget N ≤ 20, `force_halt()` |
| `02_Tool_Protocol_Dispatcher.py` | Communications & Protocol Officer | 3 ship tools, from-scratch JSON-Schema validator, `ActionDispatcher` error boundary (`Tool Execution Error: <msg>`) |
| `03_MDP_Trajectory_Logger.py` | Data & Payload Specialist | τ logger, G₀ with γ = 0.95, empirical P̂(s′\|s,a) from 3,000 historical jumps, greedy vs value-iteration policy |
| `04_Infinite_Loop_Sentinel.py` | Security & Ethics Sentinel | SHA-256 state-action hashing (O(1) repeats), online Floyd tortoise & hare (μ, λ), emergency tripwire → HALTED + CRITICAL log |
| `05_System2_Warp_Pilot.py` | Integration | Full perceive → deliberate → act → observe → reflect loop: System 1 reflex vs System 2 deliberative pilot |
| `build_notebook.py` | — | Builds `ps06_solution.ipynb` from the part files and executes every cell |
| `out_01.txt` … `out_05.txt`, `out_tests.txt` | — | Recorded outputs |
| `mission-06-doc.md` / `mission-06-doc.pdf` | All | Squadron documentation (portal + Moodle) |

## Run

```bash
python 01_Agent_State_Machine.py      # ... each part runs on its own
python 05_System2_Warp_Pilot.py       # integrated mission
jupyter notebook ps06_solution.ipynb  # or VS Code / Colab: Run All -> "ALL TESTS PASSED"
```

Python 3.11+, standard library only — no agent framework, no API key, no pip install.

## Results

- Test 1 State machine · Test 2 Protocol dispatch · Test 3 MDP return (G₀ = 22.635) · Test 4 Sentinel (cycle μ = 0, λ = 3 caught at step 7): **ALL TESTS PASSED**
- System 2 pilot escapes the nebula in 18 transitions (G₀ = +79.08); System 1 reflex loop is cut by the tripwire (G₀ = −19.50); without the sentinel the budget stops it after 5 failed warps.
- MDP: greedy policy breaches the hull in 14.8 % of 5,000 episodes, the γ = 0.95 planner in 0 % (mean G₀ 60.7 vs 82.4).

## Squad Station Authorization

| Station Role | Officer | Sign-off |
|---|---|:-:|
| Systems Architect | Muhammad Haziq | ☒ |
| Communications & Protocol Officer | Muhammad Haziq | ☒ |
| Data & Payload Specialist | Muhammad Haziq | ☒ |
| Security & Ethics Sentinel | Muhammad Haziq | ☒ |
