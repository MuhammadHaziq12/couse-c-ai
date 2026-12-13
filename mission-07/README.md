# Mission 07: Sagittarius A* — The Gravitational Search Horizon & Process Reward Evaluator (Squad Solution)

**Squadron:** Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)  
**Course:** Conversational AI — WS 2026/27 · Week 7: Test-Time Compute & Reasoning Search Paradigms  
**Waypoint:** `SEC-07-SGR` (Sagittarius A*) — AURA Subsystem 07

| File | Station | Content |
|---|---|---|
| `tot_solver.py` | Systems Architect | `ThoughtNode`, `TreeOfThoughtsSolver`: ToT-BFS beam (width B) and ToT-DFS chronological backtracking under a strict `max_expansions` budget, optional goal test, prune/backtrack telemetry |
| `mcts_protocol.py` | Communications & Protocol Officer | `MCTSNode`, `MCTSEngine`: exact PUCT, select / expand / simulate / backpropagate, full `run()` loop, `best_path()`, c_puct sweep |
| `prm_evaluator.py` | Data & Payload Specialist | ORM vs PRM, `min` / `prod` / `geometric_mean` reductions, executable `a op b = c` step verifier, Math-Shepherd soft/hard labels |
| `horizon_pruner.py` | Security & Ethics Sentinel | `EventHorizonPruner`: filler phrases + paraphrase patterns, exact / near-duplicate / re-stated-equation step splitting, multiplicative penalty, severance at τ_horizon |
| `sgr_benchmark.py` | All (integration) | Game-of-24 benchmark (100 instances) wiring all four modules: compounding error, ToT vs greedy, MCTS c_puct sweep, ORM vs PRM traps, Math-Shepherd vs M, reward hacking inside search |
| `verification_output.txt`, `benchmark_output.txt` | — | Recorded terminal output |
| `mission-07-doc.md` / `mission-07-doc.pdf` | All | Squadron documentation (official template, filled) — PDF for Moodle and the portal |

```bash
python tot_solver.py && python mcts_protocol.py && python prm_evaluator.py && python horizon_pruner.py
python sgr_benchmark.py        # ~6 s, standard library only
```

Key results: greedy single pass 25 % → ToT-BFS (B=5) 81 % → ToT-DFS 93 % → MCTS (150 sims) 98 % with the same 15 %-error value judge;
ORM accepts 100 % of right-answer/wrong-arithmetic chains, PRM(min) 0 %; reward-hacking fillers drive ToT to 0 % success, the Event Horizon Pruner restores 47 %.

| Station Role | Officer | Sign-off |
|---|---|:-:|
| Systems Architect | Muhammad Haziq | ☒ |
| Communications & Protocol Officer | Muhammad Haziq | ☒ |
| Data & Payload Specialist | Muhammad Haziq | ☒ |
| Security & Ethics Sentinel | Muhammad Haziq | ☒ |
