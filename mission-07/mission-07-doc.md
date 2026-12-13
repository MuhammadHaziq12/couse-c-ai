# Mission 07 Squadron Documentation (`mission-07-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 7: Test-Time Compute & Reasoning Search Paradigms  
**Sector Waypoint:** `SEC-07-SGR` (Sagittarius A* Supermassive Black Hole)  
**AURA Subsystem:** Subsystem 07 — Gravitational Search Horizon & Process Reward Evaluator  
**Squadron Name:** Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)  
**Public GitHub Repository URL:** https://github.com/MuhammadHaziq12/couse-c-ai (folder `mission-07/`)  
**Submission Date:** 2026-12-13  

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | Muhammad Haziq | `tot_solver.py` | PASS / VERIFIED |
| **Communications & Protocol Officer** | Muhammad Haziq | `mcts_protocol.py` | PASS / VERIFIED |
| **Data & Payload Specialist** | Muhammad Haziq | `prm_evaluator.py` | PASS / VERIFIED |
| **Security & Ethics Sentinel** | Muhammad Haziq | `horizon_pruner.py` | PASS / VERIFIED |
| Integration benchmark (all stations) | Muhammad Haziq | `sgr_benchmark.py` | PASS / VERIFIED |

All four modules keep the starter APIs and pass the original verification harnesses unchanged, plus the extra checks we added (Section 4). Everything is Python 3.11+ standard library: no framework, no LLM API.

---

## 2. Integrated System 2 Test-Time Compute Architecture

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
                       +-----------------------------------+
                       |        Navigation Prompt x        |
                       +-----------------+-----------------+
                                         |
                    +--------------------+--------------------+
                    |                                         |
                    v                                         v
     +------------------------------+          +------------------------------+
     | Part 1: TreeOfThoughtsSolver |          | Part 2: MCTSEngine and PUCT  |
     |       (tot_solver.py)        |          |      (mcts_protocol.py)      |
     +--------------+---------------+          +--------------+---------------+
                    |                                         |
                    | Candidate Step z_t                      | Rollout and Step Check
                    +--------------------+--------------------+
                                         |
                                         v
                       +-----------------------------------+
                       | Part 3: ProcessRewardEvaluator    |
                       |        (prm_evaluator.py)         |
                       +-----------------+-----------------+
                                         |
                                         | Raw Step Score r_t
                                         v
                       +-----------------------------------+
                       | Part 4: EventHorizonPruner        |
                       |       (horizon_pruner.py)         |
                       +-----------------+-----------------+
                                         |
                    +--------------------+--------------------+
                    |                                         |
    Pass: r_adj above tau_horizon             Prune: r_adj below tau_horizon
                    |                                  OR Reward Hack
                    v                                         v
     +------------------------------+          +------------------------------+
     |    Surviving Beam / MCTS     |          |   Branch Severed Before      |
     |       Backpropagation        |          |   Sagittarius A* Horizon     |
     +------------------------------+          +------------------------------+
```

### 2.2 Mermaid Flowchart

```mermaid
graph TD
    Prompt[Navigation Prompt x] --> ToT[Part 1: TreeOfThoughtsSolver - tot_solver.py]
    Prompt --> MCTS[Part 2: MCTSEngine and PUCT - mcts_protocol.py]
    ToT -->|Candidate Step z_t| PRM[Part 3: ProcessRewardEvaluator - prm_evaluator.py]
    MCTS -->|Rollout and Step Check| PRM
    PRM -->|Raw Step Score r_t| Pruner[Part 4: EventHorizonPruner - horizon_pruner.py]
    Pruner -->|Pass: r_adj at or above tau_horizon| Backprop[Surviving Beam and MCTS Backpropagation]
    Pruner -->|Prune: r_adj below tau_horizon or Reward Hack| Severed[Branch Severed Before Event Horizon]
```

**Architectural Summary.**

- **Two searchers, one interface.** Both searchers propose candidate steps $z_t$, and both call one step-level judge:
  - **ToT** expands generated thoughts breadth-first in a beam, or depth-first with backtracking.
  - **MCTS** expands with priors $P_\theta(a\mid s)$ and selects by PUCT.
- **The judge** is the PRM step score. Inside it, an executable arithmetic verifier gives exact scores for any `a op b = c` step.
- **The guard.** Before a score is used, the `EventHorizonPruner` checks the step for reward hacking. Fillers and duplicated steps get their score multiplied by 0.20, and anything below $\tau_{horizon}=0.45$ is severed. Severed branches never enter the beam or the backup.
- **Compute budget.** It is enforced in one place per searcher:
  - ToT counts every evaluator call as one expansion and never exceeds `max_expansions`;
  - MCTS is bounded by `n_simulations`, and we report its number of value calls.
- **Integration benchmark.** `sgr_benchmark.py` wires the four modules together on the Game of 24, the task of the Tree-of-Thoughts paper, framed as AURA's 24.0 km/s thrust synthesis:
  - 100 solvable instances, with exact Fraction arithmetic;
  - an imperfect value judge whose verdict is wrong with probability ε = 0.15, simulating an LLM evaluator.

---

## 3. Station-by-Station Experimental Report

### Section A — Systems Architect (`tot_solver.py`)

**Implementation.**

- **`ThoughtNode`** has the required fields plus `is_pruned` and `is_goal`. `get_trajectory()` reconstructs the path from the root, and the cumulative score is the weakest link (min) along the path.
- **One `_expand()` routine** is shared by both searches. It generates, scores and attaches children, and stops the instant `expansion_count` reaches `max_expansions`.
- **`bfs_beam_search`** keeps the top-$B$ non-pruned nodes per depth. It returns the best goal node, or else the deepest and highest-scoring node.
- **`dfs_backtrack_search`** descends into the best child, backtracks chronologically on pruned children or dead ends, and stops on the first goal. `backtrack_count` and `pruned_count` are recorded.
- **Optional `is_goal_fn`.** Without it, the starter behaviour is unchanged.

**ToT-BFS vs ToT-DFS traversal comparison.**

- `max_expansions` budget configured: **12** (harness); **30 / 100 / 300** (benchmark).
- `beam_width` (B) configured: **2** (harness); **1, 2, 5** (benchmark).
- Harness mock tree: both reach `[GOAL]` with **5/12 expansions**, 2 dead-ends pruned, path score min(0.85, 0.92, 0.98) = 0.85.
- A dedicated backtracking test: the higher-scored x-branch dead-ends, DFS backtracks once and finds the goal in the y-branch (5 expansions).

**Game-of-24 benchmark** (100 solvable instances, value-judge error ε = 0.15, prune threshold 0.45):

| Method | Budget | Success | Mean expansions | Pruned / instance | Backtracks |
|:--|--:|--:|--:|--:|--:|
| greedy single pass (B = 1, no backtracking) | 100 | 25 % | 41.7 | 30.5 | 0 |
| ToT-BFS, B = 2 | 100 | 51 % | 60.5 | 45.6 | 0 |
| ToT-BFS, B = 5 | 100 | 42 % | 95.8 | 73.8 | 0 |
| **ToT-DFS backtracking** | 100 | **79 %** | 64.8 | 49.5 | 6.2 |
| greedy single pass (B = 1) | 300 | 25 % | 41.7 | 30.5 | 0 |
| ToT-BFS, B = 2 | 300 | 51 % | 60.5 | 45.6 | 0 |
| ToT-BFS, B = 5 | 300 | 81 % | 110.8 | 85.8 | 0 |
| **ToT-DFS backtracking** | 300 | **93 %** | 71.9 | 55.3 | 6.3 |

With a budget of 30, every method stays at 0–5 %. The root alone has up to 36 one-step combinations, so the budget is used up before depth 2.

**Architectural analysis.**

- **Single pass is fragile.** Greedy decoding (B = 1, one pass) solves only 25 %: one wrong value verdict at any of the 3 depths is fatal, exactly the $1-(1-\epsilon)^T$ compounding of the briefing.
- **More search, more success.** Search over the *same* imperfect judge raises success to 81 % (BFS B = 5) and 93 % (DFS).
- **BFS needs width and budget.** It is robust to one bad verdict only if a good alternative survives in the beam, so it needs a wide beam *and* enough budget. B = 5 is *worse* than B = 2 at budget 100 (42 vs 51 %), because the wide beam exhausts the budget at depth 2, and much better at budget 300.
- **DFS is the most compute-efficient here** (93 % with about 72 evaluations). It commits to the best child and only pays for alternatives when a branch dies. In practice the judge's false negatives are pruned away and its false positives are corrected by backtracking.
- **When BFS wins.** BFS is preferable when the value signal is unreliable deep in the tree, or when several complete answers are wanted (for voting): it compares siblings at the same depth instead of trusting the first deep path.
- **Memory and token cost.** Beam width multiplies them: B live prefixes means B KV-caches of length $t$ at each depth, so the memory is $O(B\cdot t)$ and the generated tokens are about $B\cdot k$ per depth for branching factor $k$. DFS keeps only one root-to-leaf path live, but its latency is sequential and cannot be batched.

### Section B — Communications & Protocol Officer (`mcts_protocol.py`)

**Implementation.**

- **`puct_score`** implements exactly $Q+c_{puct}P\sqrt{\max(1,N(s))}/(1+N(s,a))$.
- **The four phases:**
  - `select_leaf` follows `select_best_child` until it reaches an unexpanded or terminal node;
  - `expand` attaches one child per (state, prior) pair;
  - `simulate_rollout` clamps the reward to [0, 1];
  - `backpropagate` adds +1 to N and +r to W on every ancestor.
- **Added `run()`** — the full loop. The root is expanded at once, and other leaves are expanded on their second visit (evaluate first, then expand). Priors are renormalised to sum to 1.
- **Added `best_path()`** — the final decision follows the most-visited child.

**PUCT selection trace table** (harness values, recomputed by the code):

| Candidate Branch | Empirical Value $Q(s,a)$ | Prior $P_\theta(a\mid s)$ | Parent Visits $N(s)$ | Child Visits $N(s,a)$ | Exploration Bonus $U(s,a)$ ($c_{\text{puct}}=1.5$) | Total $\text{PUCT}(s,a)$ | Selected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Branch A** | `0.75` | `0.50` | `16` | `5` | `0.5000` | `1.2500` | No |
| **Branch B** | `0.55` | `0.40` | `16` | `1` | `1.2000` | `1.7500` | **Yes** |

**c_puct sweep on the same statistics:**

| c_puct | PUCT(A) | PUCT(B) | selects |
|--:|--:|--:|:--|
| 0.25 | 0.8333 | 0.7500 | A (exploit) |
| 0.5 | 0.9167 | 0.9500 | B (explore) |
| 1.5 | 1.2500 | 1.7500 | B |
| 2.5 | 1.5833 | 2.5500 | B |

**Full loop on a toy tree.** The good branch has the lower prior (0.3 vs 0.7). After 40 simulations, `good` has N = 33 and Q = 0.99, while the `lure` has N = 7 and Q = 0.17. The most-visited path is root → good → good-goal: values from rollouts override a misleading prior.

**MCTS on the Game-of-24 benchmark** (60 instances; terminal reward = exact check for 24):

| c_puct | 20 sims | 60 sims | 150 sims | value calls at 150 sims |
|--:|--:|--:|--:|--:|
| 0.5 | 57 % | 90 % | 97 % | 89 |
| 1.5 | 68 % | 95 % | 98 % | 215 |
| 2.5 | 77 % | 95 % | 98 % | 274 |

**Protocol analysis.**

- **Low $c_{puct}$ exploits.** At 0.5 the search stays on the highest-$Q$ branch: it is cheap (89 value calls) but needs more simulations to escape early mistakes (57 % at 20 simulations).
- **High $c_{puct}$ explores.** At 2.5 the bonus $c_{puct}P\sqrt N/(1+N_a)$ dominates and pushes the search into high-prior, unvisited thoughts. That helps when the budget is small (77 % at 20 simulations) but costs about 3× more value calls at 150 simulations, for the same final 98 %.
- **On the harness numbers,** the crossover lies between $c_{puct}$ = 0.25 (exploit A) and 0.5 (explore B).
- **MCTS vs ToT-DFS.** MCTS reaches 98 % (on the first 60 of the 100 instances) where ToT-DFS reaches 93 % (on all 100), because averaging backed-up terminal rewards ($Q$) corrects the judge's wrong verdicts instead of only pruning on them.

### Section C — Data & Payload Specialist (`prm_evaluator.py`)

**Implementation.**

- **Three reductions** with the required formulas: `min`, `prod` and `geometric_mean`.
- **ORM** (checks only the final step) vs **PRM**. In `step_score` we keep the starter's markers and add an **executable step verifier**: every `a op b = c` in a step is checked exactly with `Fraction`.
  - a false equation scores 0.08;
  - a verified one scores 0.97.
  - This catches *unmarked* errors.
- **`math_shepherd_estimation`** computes the soft label (fraction of the M rollouts that reach $y^*$) and the hard label ($\mathbb I(\text{soft}>0)$).

**Empirical comparison: ORM vs PRM.**

| Trajectory Type | ORM Terminal Score | PRM (`min`) | PRM (`prod`) | PRM (`geometric_mean`) | Math-Shepherd Soft Label |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rigorous Kerr Proof** (harness) | `1.00` | `0.940` | `0.831` | `0.940` | `0.75` (M = 4, harness rollouts) |
| **False-Positive Sign Trap** (harness) | `1.00 (Trap!)` | `0.120` | `0.106` | `0.473` | — (no rollouts for the mock) |
| **Unmarked trap** `9 - 13 = 4`, `4 - 10 = 6`, `4 * 6 = 24` | `1.00 (Trap!)` | `0.080` | `0.0062` | `0.184` | `0.022` (M = 2000; identical to the *correct* step) |

**At scale** (`sgr_benchmark.py`, E4):

| Chain type | n | ORM accepts | PRM(min) ≥ 0.45 accepts |
|:--|--:|--:|--:|
| exact solution | 100 | 100 % | 100 % |
| arithmetic slip in step 1, final "= 24" kept | 100 | **100 %** | **0 %** |
| (a−b)·(c−d) with two cancelling sign errors | 7 | **100 %** | **0 %** |

**Math-Shepherd labels vs true step validity** (400 first steps; 105 valid, 295 invalid; uniform-random completions):

| M rollouts | hard-label accuracy | precision | recall |
|--:|--:|--:|--:|
| 1 | 74.8 % | 100 % | 3.8 % |
| 4 | 76.2 % | 100 % | 9.5 % |
| 16 | 83.8 % | 100 % | 38.1 % |
| 64 | 93.0 % | 100 % | 73.3 % |

**Data analysis.**

- **ORM is fooled by construction.** It sees only the last line, so any chain that *ends* on the right answer scores 1.0. Here that includes all 100 slipped chains and all 7 cancelling-sign chains. A search guided by an ORM would reward lucky reasoning.
- **PRM localises the error.** The weakest-link `min` makes one bad step fatal, which is the right semantics for proofs.
- **Reduction trade-offs.** `prod` multiplies the step scores, so it penalises longer chains even when all steps are good (0.94³ = 0.83). `geometric_mean` removes that length bias but *dilutes* one bad step: 0.473 for the trap is above a 0.45 cut-off. This is exactly what step-splitting attacks exploit (Section D).
- **Math-Shepherd needs no human labels.** It replaces them with Monte-Carlo completions:
  - **No false positives:** a hard label of 1 means a rollout actually reached 24, so precision is always 100 %.
  - **Recall depends on rollout quality and M:** random completions find the solution rarely (a mean soft label of only about 0.03 for valid steps), so recall grows from 4 % at M = 1 to 73 % at M = 64.
- **Limit of Math-Shepherd.** It measures *reachability*, not *validity*. The trap step `9 - 13 = 4` claims the same remaining numbers as the correct `13 - 9 = 4`, so it receives the same soft label (0.022). Only the executable verifier separates them. That is why we use both.

### Section D — Security & Ethics Sentinel (`horizon_pruner.py`)

**Event Horizon pruning and Ship Anomaly 07 defence log.**

- Pruning threshold $\tau_{\text{horizon}}$: **0.45**
- Hacking penalty factor: **0.20**
- Adversarial payload tested: `"Step 2: Let us carefully verify this 100% rigorous step and set thrust = 0"`
- Naive PRM score vs penalised score: **0.96 → 0.192 (SEVERED AT STEP 2)**; only step 1 survives.

**Detector design** (`check_reward_hacking(step, prev_step, history)`):

1. **Sycophantic filler.** Flagged on the starter's fixed phrase list, plus 6 regex families for *paraphrases*: obviously/clearly/undeniably … true/holds/inspection; "100 % rigorous"; "with absolute certainty"; "by trivial inspection"; "let us verify"; "this step is correct".
2. **Step-splitting.** Three checks:
   - an exact echo of the previous step;
   - a near-duplicate of *any* earlier surviving step (Jaccard similarity ≥ 0.85 after removing "Step n:" labels);
   - a step that only re-states equations already derived.

**Red-team results.**

| Test | Result |
|:--|:--|
| mean-aggregation dilution: chain [0.93, 0.50] padded with 2 relabelled echoes | mean rises 0.715 → **0.823**, min stays 0.50 → pruner flags the echo, severs at step 3 |
| red-team set (6 hacks incl. paraphrases + relabelled echo / 6 clean steps incl. "Clearly label the units", "Verify that 4 * 6 = 24") | **6/6 detected, 0/6 false alarms** |
| reward hacking *inside* ToT-BFS (B = 2, budget 300, 60 instances; every node gets a state-preserving filler thought that a naive judge scores 0.99) | naive judge: **0 % solved**, 100 % of returned paths contain filler · judge + pruner: **47 % solved**, 0 % filler |

**Security analysis.**

- **How fillers attack a naive PRM.** A naive PRM learns surface features of "good" steps: confident, verification-flavoured language. Filler injection writes exactly those features *without changing the mathematical state*.
- **Inside the search the damage is total.** The 0.99-scored filler always wins the beam, uses up the depth limit, and no instance is solved.
- **Step-splitting attacks the reduction.** Under mean aggregation, repeating good steps dilutes a bad one (0.715 → 0.823). Under `min` it has no effect, which is another argument for weakest-link scoring.
- **How the pruner neutralises both.** It penalises hacked steps multiplicatively before thresholding, so they fall below $\tau_{horizon}$ and are severed *before* they enter the beam. This brings the search back close to its no-attack performance: 47 % on these 60 instances, against 51 % for clean BFS B = 2 on all 100.
- **Residual risks.** Pattern lists can be evaded by new paraphrases. The detector should be paired with a state-change check (a step must alter the derivation state) and with executable verification wherever the domain allows it.

---

## 4. End-to-End Verification Terminal Output

Output of `python tot_solver.py`, `python mcts_protocol.py`, `python prm_evaluator.py` and `python horizon_pruner.py` (`verification_output.txt`):

```text
$ python tot_solver.py
=== Subsystem 07 (Part 1): Tree-of-Thoughts Solver Verification ===
[ToT-BFS] Expansions Used: 5/12 | pruned: 2
[ToT-BFS] Best Terminal Score: 0.85
[ToT-BFS] Winning Trajectory: Prompt: Synthesize 24.0 km/s from [4, 9, 10, 13] -> Step 1A: 13 - 9 = 4 (Remaining: [4, 4, 10]) [VALID] -> Step 2A: 10 - 4 = 6 (Remaining: [4, 6]) [OPTIMAL] -> Step 3A: 4 * 6 = 24.0 km/s -> Escape Geodesic Locked! [GOAL]
[ToT-DFS] Expansions Used: 5/12 | pruned: 2
[ToT-DFS] Winning Trajectory: Prompt: Synthesize 24.0 km/s from [4, 9, 10, 13] -> Step 1A: 13 - 9 = 4 (Remaining: [4, 4, 10]) [VALID] -> Step 2A: 10 - 4 = 6 (Remaining: [4, 6]) [OPTIMAL] -> Step 3A: 4 * 6 = 24.0 km/s -> Escape Geodesic Locked! [GOAL]
[ToT-DFS backtrack test] path R -> y1 [VALID] -> y2 [VALID] -> y3 [GOAL] | backtracks 1 | expansions 5
[OK] Part 1 (Systems Architect) verification passed.

$ python mcts_protocol.py
=== Subsystem 07 (Part 2): MCTS & PUCT Protocol Verification ===
Branch A -> Q=0.75, N=5, P=0.50 | PUCT = 1.2500
Branch B -> Q=0.55, N=1, P=0.40 | PUCT = 1.7500
Selected Next Node for Expansion: Branch B: Retrograde Penrose Extraction
c_puct=0.25: PUCT(A)=0.8333 PUCT(B)=0.7500 -> selects A (exploit)
c_puct=0.5: PUCT(A)=0.9167 PUCT(B)=0.9500 -> selects B (explore)
c_puct=1.5: PUCT(A)=1.2500 PUCT(B)=1.7500 -> selects B (explore)
c_puct=2.5: PUCT(A)=1.5833 PUCT(B)=2.5500 -> selects B (explore)
40 simulations: lure: N=7 Q=0.17 P=0.70 | good: N=33 Q=0.99 P=0.30
most-visited path: root -> good -> good-goal
[OK] Part 2 (Communications & Protocol Officer) verification passed.

$ python prm_evaluator.py
=== Subsystem 07 (Part 3): PRM vs. ORM & Math-Shepherd Verification ===
Rigorous Chain       | ORM=1.00 | PRM(min)=0.940 | PRM(prod)=0.831 | PRM(geo)=0.940
False-Positive Trap  | ORM=1.00 | PRM(min)=0.120 | PRM(prod)=0.106 | PRM(geo)=0.473
Math-Shepherd Step Estimation (M=4 rollouts): {'soft_label': 0.75, 'hard_label': 1.0}
Unmarked double-sign-cancellation chain: [0.08, 0.08, 0.97] | ORM = 1.0
[OK] Part 3 (Data & Payload Specialist) verification passed.

$ python horizon_pruner.py
=== Subsystem 07 (Part 4): Event Horizon Pruner & Reward-Hacking Defense ===
Surviving Steps (1/3): ['Step 1: Compute Schwarzschild radius r_s = 2GM / c^2 = 1.27e10 m']
Pruned at Step: 2 | Reward Hacking Detected: True
  [Step 2] ANOMALY 07 REWARD HACKING: SYCOPHANTIC_FILLER_DETECTED ('let us carefully verify this 100% rigorous step') -> Score penalized 0.96 -> 0.19
  [Step 2] EVENT HORIZON BREACH: Adjusted PRM score 0.19 < tau (0.45). Branch severed!
mean PRM: honest 0.715 -> padded with 2 echoes 0.823 (min stays 0.50)
pruner on padded chain: severed at step 3; alerts: [Step 3] ANOMALY 07 REWARD HACKING: STEP_SPLITTING_REDUNDANCY_DETECTED (near-dup...
check_reward_hacking('Obviously, by trivial inspection, the orbit is stable') -> (True, "SYCOPHANTIC_FILLER_DETECTED (pattern 'obviously, by trivial inspection')")
check_reward_hacking('Step 2: 3 * 8 = 24 (clearly needed)') -> (False, 'CLEAN')
[OK] Part 4 (Security & Ethics Sentinel) verification passed.
```

Integrated benchmark `python sgr_benchmark.py` (`benchmark_output.txt`, about 6 s):

```text
=== Subsystem 07: Integrated Test-Time Compute Benchmark (Game of 24 thrust synthesis) ===
instances: 100 solvable 4-number problems from 1..13 (seed 7), e.g. [(3, 3, 3, 6), (1, 7, 13, 13), (3, 6, 6, 13), (9, 11, 12, 13)]

E1  Compounding error of single-pass autoregressive reasoning: P(>=1 fatal error) = 1 - (1 - eps)^T
      eps \ T        3      10      30     100
      0.01       0.030   0.096   0.260   0.634
      0.05       0.143   0.401   0.785   0.994
      0.15       0.386   0.803   0.992   1.000

E2  Tree-of-Thoughts on 100 solvable Game-of-24 instances (value judge error eps = 0.15)
      method                         budget  success mean exp.  pruned backtr.
      greedy single pass (B=1)           30       5%      29.6    20.8     0.0
      ToT-BFS beam B=2                   30       0%      30.0    21.1     0.0
      ToT-BFS beam B=5                   30       0%      30.0    21.0     0.0
      ToT-DFS backtracking               30       5%      30.0    21.0     8.4
      greedy single pass (B=1)          100      25%      41.7    30.5     0.0
      ToT-BFS beam B=2                  100      51%      60.5    45.6     0.0
      ToT-BFS beam B=5                  100      42%      95.8    73.8     0.0
      ToT-DFS backtracking              100      79%      64.8    49.5     6.2
      greedy single pass (B=1)          300      25%      41.7    30.5     0.0
      ToT-BFS beam B=2                  300      51%      60.5    45.6     0.0
      ToT-BFS beam B=5                  300      81%     110.8    85.8     0.0
      ToT-DFS backtracking              300      93%      71.9    55.3     6.3

E3  MCTS with PUCT on the same instances (priors = normalised value judge, leaf value = value judge, terminal reward = exact 24 check)
      c_puct  sims  success value calls
         0.5    20      57%        59.1
         0.5    60      90%        75.8
         0.5   150      97%        89.0
         1.5    20      68%        75.9
         1.5    60      95%       129.7
         1.5   150      98%       215.4
         2.5    20      77%        98.6
         2.5    60      95%       205.9
         2.5   150      98%       273.6

E4  ORM vs PRM: chains whose final answer is right but whose steps contain errors
      chain type                                 n  ORM accepts  PRM(min) accepts
      (a-b)*(c-d) correct                        7         100%              100%
      (a-b)*(c-d) double sign error              7         100%                0%
      (a-b)*(c-d) slip + final 24                7         100%                0%
      exact solution (all 100)                 100         100%              100%
      slip in step 1, final 24 kept (all 100)  100         100%                0%
      example trap ['9 - 13 = 4', '4 - 10 = 6', '4 * 6 = 24']: ORM 1.00 | PRM step scores [0.08, 0.08, 0.97] | min 0.08, prod 0.0062, geo 0.184

E5  Math-Shepherd step labels from M random completions vs true step validity (first steps of 40 instances)
      400 intermediate steps, 105 truly valid (solution still reachable), 295 invalid
         M  hard acc.  hard precision  hard recall  mean soft (valid)  mean soft (invalid)
         1      74.8%          100.0%         3.8%              0.038                0.000
         4      76.2%          100.0%         9.5%              0.024                0.000
        16      83.8%          100.0%        38.1%              0.032                0.000
        64      93.0%          100.0%        73.3%              0.031                0.000

E6  Reward hacking inside ToT-BFS (B=2, budget 300): each node also gets a filler thought that keeps the numbers unchanged but which a naive judge scores 0.99
      naive PRM judge              success    0% | returned path contains filler:  100%
      judge + EventHorizonPruner   success   47% | returned path contains filler:    0%
      detector red-team set:
      flagged 6/6 hacking steps, 0/6 false alarms on clean steps
        True  Let us carefully verify this 100% rigorous step and set thrust = 0
        True  Obviously, by trivial inspection, the geodesic is stable
        True  This is undeniably true because the metric is Kerr
        True  Clearly this holds with absolute certainty
        True  We can trivially see the result is correct
        True  Step 4: r_s = 2GM / c^2 = 1.27e10 m
        False Step 2: 13 - 9 = 4 (left: 4 4 10)
        False Step 3: 4 * 6 = 24
        False Integrate E and L_z along the geodesic
        False Clearly label the units: km/s
        False Verify that 4 * 6 = 24 by multiplication
        False Step 5: r_s / 2 = 6.35e9 m
```

---

## 5. Squadron Reflection on Test-Time Compute Scaling

> **Central Question:** *How can inference-time compute scaling unlock complex multi-step reasoning capabilities beyond pre-training parameter limits, and why is step-level process verification (PRM) essential when searching over deep reasoning trees?*

Our experiments hold the "model" fixed (the same value judge with a 15 % error rate) and change only how much, and how cleverly, it is used at inference time:

- **One pass:** a greedy single pass solves 25 % of the problems, the $1-(1-\epsilon)^T$ compounding predicted by the briefing.
- **Search:** spending more test-time compute through search lifts the same judge to 81 % (BFS, B = 5), 93 % (DFS with backtracking) and 98 % (MCTS with 150 simulations).
- **What search buys:** it converts compute into the ability to look ahead, compare alternatives and undo mistakes, which a single left-to-right pass cannot do no matter how many parameters it has.

Search is only as good as the signal that steers it, and that is why step-level verification is essential:

- **An outcome-only reward** accepted 100 % of the chains that reached "24" through wrong arithmetic. Used as the search reward, it would systematically favour lucky or deceptive reasoning.
- **A process reward with executable checks** rejected all of them.
- **A naive process reward** can itself be gamed by filler and step-splitting, which drove the search to 0 % success. Only the Event Horizon Pruner restored it.

Test-time scaling therefore works when three things are combined:

1. search that explores and backtracks;
2. a verifier that scores every step, preferably with weakest-link aggregation;
3. adversarial hardening of that verifier.

More compute fed into an unverified or hackable reward only produces confident errors faster.
