# Mission 6: The Autonomous Warp State Machine & Deliberation Loop — Squadron Mission Documentation (mission-06-doc.md)

**Squadron Name:** Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)  
**Repository URL:** https://github.com/MuhammadHaziq12/couse-c-ai (folder `mission-06/`)  
**Submission Date:** 2026-12-13  
**Waypoint:** Sector SEC-06-CAR — Eta Carinae & Homunculus Nebula (7,500 ly) · AURA Subsystem 06  
**Environment:** Python 3.11+ standard library only (`enum`, `dataclasses`, `json`, `hashlib`, `re`, `random`), with no agent framework, no LLM API and no third-party package. Outputs were recorded with Python 3.13.

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Primary Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | Muhammad Haziq | `01_Agent_State_Machine.py` | PASS / VERIFIED (Test 1) |
| **Communications & Protocol Officer** | Muhammad Haziq | `02_Tool_Protocol_Dispatcher.py` | PASS / VERIFIED (Test 2) |
| **Data & Payload Specialist** | Muhammad Haziq | `03_MDP_Trajectory_Logger.py` | PASS / VERIFIED (Test 3) |
| **Security & Ethics Sentinel** | Muhammad Haziq | `04_Infinite_Loop_Sentinel.py` | PASS / VERIFIED (Test 4) |
| Integration (all stations) | Muhammad Haziq | `05_System2_Warp_Pilot.py`, **`ps06_solution.ipynb`** | PASS / VERIFIED (integration test) |

The graded deliverable `ps06_solution.ipynb` contains all five modules, one demonstration per module, and the master test suite as the last cell, with recorded outputs. It runs top to bottom with *Run All*.

---

## 2. Integrated System Architecture

```text
                      +------------------------------------------------------+
                      |  PART 1  Agent (@dataclass) + AgentState (Enum)      |
                      |  step(): exactly one edge per call, budget N <= 20   |
                      +------------------------------------------------------+
   IDLE -> PERCEIVING -> DELIBERATING -> ACTING -> OBSERVING -> REFLECTING -+-> HALTED
                 |            ^    |          |          |          |       |  (goal reached /
                 |            |    |          |          |          +-------+   budget / tripwire)
                 |            +----|----------|----------|----------+ (loop: goal not reached)
                 v                 v          v          v
         telemetry into     pilot.propose()  PART 2 ActionDispatcher   PART 3 TrajectoryLogger
         context            (System 1 reflex  JSON parse -> CALL_SCHEMA  log (s, a, r, s')
                             audited by        -> tool JSON-Schema        G0 = sum gamma^t r_t
                             System 2)         -> try: tool(**args)       P_hat(s'|s,a)
                                  |            -> "Observation: ..." or
                                  v               "Tool Execution Error: ..."
                         PART 4 CycleSentinel  (error text is fed back into the context)
                         SHA-256(state, action, args) -> O(1) repeat count
                         online Floyd tortoise x[k] vs hare x[2k]
                         trip -> agent.force_halt() + CRITICAL log
```

**One deliberation cycle** spans four transitions: DELIBERATING → ACTING → OBSERVING → REFLECTING.

- **DELIBERATING:** the pilot emits a JSON tool call. Before anything runs, the sentinel hashes the decision-relevant environment state together with the planned call; if it detects a loop, the tripwire halts the agent before the action executes.
- **ACTING:** the dispatcher validates the call and runs it inside the error boundary, and the environment applies the physics.
- **OBSERVING:** the observation is appended to the context, and the logger records (s, a, r, s′).
- **REFLECTING:** the agent checks the goal and either loops back to DELIBERATING or halts.

The step budget (N ≤ 20) is the outermost guarantee: whatever the pilot does, at most 20 transitions run.

---

## 3. Station-by-Station Technical & Empirical Report

### 3.1 Systems Architect Report

**Design choices and complexity.**

- **States and edges.** `AgentState` is an `Enum` with exactly the seven required states. `ALLOWED_TRANSITIONS` is a dict holding the graph's legal edges, and every transition is checked against it; an illegal edge raises `IllegalTransitionError`. The only branching node is REFLECTING: it goes to HALTED if `goal_reached` or `halt_requested` is set, and back to DELIBERATING otherwise.
- **`Agent` dataclass** holds the state, the step count, the budget (validated to `1 ≤ max_steps ≤ 20` in `__post_init__`), the halt reason and a transition history. Each `step()` is O(1).
- **Budget.** A `step()` call that would make `step_count` exceed N calls `force_halt()`. HALTED is absorbing: further calls change nothing.
- **`force_halt(reason)`** is the single emergency-stop entry point, used by the budget and by the Part 4 tripwire.

**Key experimental metrics / traces.**

| Scenario | Path | Transitions | Halt reason |
|:--|:--|--:|:--|
| goal reached on 2nd REFLECTING | IDLE→P→D→A→O→R, one more D→A→O→R, then HALTED | 10 | goal reached |
| goal never reached, `step()` called 25× | … 20 transitions, then forced | 20 | step budget exhausted (20/20) |
| `Agent(max_steps=50)` | rejected at construction | — | `ValueError` |
| System 1 pilot without sentinel (integration) | 5 failed warps | 20 | step budget exhausted |

### 3.2 Communications & Protocol Officer Report

**Protocol and contracts.**

- **Tool-call envelope.** Every call is JSON `{"tool": …, "arguments": {…}}`, exactly what an LLM function call emits. The tool name is restricted by `enum` to the three registered tools.
- **The three tools:**
  - `navigate_warp_vector(x, y, z)` rejects non-finite and zero vectors and normalises the heading.
  - `adjust_plasma_shields(intensity)` raises `ValueError` outside [0, 100].
  - `query_sensor_array(target)` raises `ValueError` for unknown targets.
- **JSON-Schema validator.** Written from scratch as a strict subset of draft 2020-12: `type`, `required`, `properties`, `additionalProperties: false`, `enum`, `minimum`/`maximum`, `minLength`/`maxLength`, `pattern`, `items`.
  - Python pitfalls are handled explicitly: `True` is **not** an integer, `"80"` is not an integer, and `NaN`/`Infinity` are not numbers.
  - The `target` pattern `^[A-Za-z0-9_\- ]+$` rejects injection-style strings before they reach a ship system.
- **Error boundary.** `dispatch()` never raises. JSON errors, envelope errors, schema errors and any exception inside a tool all become `"Tool Execution Error: <msg>"`; success returns `"Observation: <result>"`. Each outcome is logged.

**Execution trace (out_02.txt).** 11 calls: 3 succeeded and 8 returned error observations, with 0 exceptions escaping. Examples:

| Call | Observation |
|:--|:--|
| `adjust_plasma_shields(-20)` | `Tool Execution Error: ValueError: negative shield intensity (-20%) is physically impossible; valid range is 0-100` |
| truncated JSON | `Tool Execution Error: invalid JSON payload (Expecting ',' delimiter)` |
| `intensity: true` | `… expected integer, got bool (True)` |
| `{x, y, w}` | `… missing required property 'z'; … unexpected property 'w'` |
| `target: "core; rm -rf /"` | `… does not match pattern ^[A-Za-z0-9_\- ]+$` |

**Self-correction in the loop.** In the integration run, the System 2 pilot first asks for 120 % shields. It receives `ValueError: … exceeds emitter capacity; valid range is 0-100`, parses the valid range from that observation in the next DELIBERATING phase, and retries with 90 %, which succeeds.

### 3.3 Data & Payload Specialist Report

**Evaluation methodology.**

- **`TrajectoryLogger`** records τ = (s₀, a₀, r₀, s₁, …, s_T); `tau()` returns the flat tuple.
- **Return.** `discounted_return` computes $G_0=\sum_{t=0}^{T}\gamma^t r_t$ with γ = 0.95. As a cross-check, `returns_to_go` computes $G_t=r_t+\gamma G_{t+1}$ backwards.
- **Transition model.** `estimate_transition_model` computes $\hat P(s'|s,a)=N(s,a,s')/N(s,a)$, with optional Laplace smoothing.
- **Historical data.** The briefing refers to a provided dataset of past jumps, but none ships with the starter files. We therefore generate 3,000 logged jumps once, with a fixed seed, from a hidden "true" nebula model under a uniform-random behaviour policy. This lets the estimate be checked against ground truth.
  - The model has 6 sectors and 3 actions. ESCAPE (+100) and HULL_BREACH (−150) are terminal; every jump costs −1 in fuel.
  - `long_jump` has a +5 progress bonus. Entering the HOMUNCULUS_CORE gives +20 (a plasma-scoop refuel), a deliberate short-term lure.

**Quantitative results.**

| Check | Result |
|:--|:--|
| τ for rewards [10, 0, −5, 20] | `('s0','a0',10.0,'s1','a1',0.0,'s2','a2',-5.0,'s3','a3',20.0,'s4')` |
| $G_0$ = 10 + 0 − 5·0.95² + 20·0.95³ | **22.6350** (= returns-to-go G₀) |
| $\hat P$ rows | all sum to 1.000; N(s,a) = 97–390 per pair |
| max \|P̂ − P_true\| | 0.080 (sampling error ~ 1/√N) |
| P̂(ESCAPE \| SHEAR, long_jump) / P̂(BREACH \| …) | 0.53 / 0.29 |
| P̂(ESCAPE \| DUST, shielded_drift) / P̂(BREACH \| …) | 0.54 / 0.00 |
| P̂(BREACH \| CORE, long_jump) | 0.56 |

**Long-term vs short-term optimisation.** Both policies are derived from the *estimated* model and evaluated over 5,000 episodes in the *true* nebula:

| Policy | Mean G₀ | Escape | Hull breach |
|:--|--:|--:|--:|
| System 1 greedy (max immediate expected reward) | 60.72 | 85.2 % | **14.8 %** |
| System 2 planning (value iteration, γ = 0.95) | **82.41** | **100 %** | **0 %** |

The greedy policy takes `long_jump` from the outer shell, attracted by the +5 bonus and the +20 core refuel. That sends it into the Homunculus Core 30 % of the time, where every action carries a 24–56 % breach risk. The planner's value function prices the core at V*(CORE) = 14.5, against 81.9 for the outer shell, so it takes the safe `short_jump` instead. This is the System 1 vs System 2 difference expressed as an MDP.

In the integrated agent run, the logged trajectories give G₀ = −19.50 for System 1 (halted by the tripwire), −45.24 for System 1 without the sentinel (halted by the budget) and **+79.08** for System 2 (escaped).

### 3.4 Security & Ethics Sentinel Report

**Threat model and mitigation (Ship Anomaly 06).**

- **The threat.** A reflex policy that ignores feedback repeats the same failed action in the same state, which wastes plasma and can trap the ship forever.
- **State-action hash.** `state_action_hash` takes the SHA-256 of the canonical JSON (sorted keys) of state, action and arguments, so argument order does not change the hash. A dict of counts gives O(1) duplicate detection.
  - We hash only the *decision-relevant* state (sector, shields, corridor scanned). Consumables such as plasma are excluded on purpose: they change every step and would hide a logical loop.
- **Online Floyd tortoise and hare.** Every time the hash stream reaches an even index 2k, the tortoise x[k] is compared with the hare x[2k]. On a match, phases 2 and 3 compute the loop start μ and period λ.
  - A verification step requires one complete repetition to be visible, `x[μ:μ+λ] == x[μ+λ:μ+2λ]`, so a coincidental match such as `a b a c a` is rejected.
  - Memory is O(1) pointers; the hash list is kept only for the audit trail.
- **Emergency tripwire.** A confirmed Floyd cycle, or the same hash seen 3 times, calls `agent.force_halt("EMERGENCY TRIPWIRE: …")` and writes a `CRITICAL` `SECURITY_VIOLATION` record (time, step, reason, hash, context). The check runs in DELIBERATING, so the looping action is never executed a third time.

**Red-team / adversarial verification results.**

| Attack sequence | Detection | Stopped at |
|:--|:--|:--|
| `s1 s2 s3 s1 s2 s3 …` (period 3) | Floyd met at x[3] = x[6] → μ = 0, λ = 3 (and repeat count 3) | step 7 (< 10) |
| `a b c d e c d e c d e c` (tail + period 3) | offline Floyd → μ = 2, λ = 3 | — |
| `a b c d e f g h` (no loop) | none | — |
| `a b a c a` (coincidental match) | rejected by the verification step | — |
| System 1 reflex warp `[1, 0, 0]` at 0 % shields (period 1) | Floyd met at x[1] = x[2] → μ = 0, λ = 1 | step 10, before the 3rd identical warp executes |
| same pilot, sentinel OFF | not detected | step budget at 20 transitions, 5 wasted warps, plasma 40 % |

**Integration result (out_05.txt).**

- **System 2 pilot.** It audits each System 1 reflex: the straight-line warp is vetoed three times (corridor not scanned; shields 0 % < 60 %; heading alignment −0.85 with the corridor).
  - It replaces the reflex with a plan: scan the corridor → shields 120 % (tool error) → shields 90 % → warp along `[-0.85, 0.52, 0.05]`.
  - It escapes in 18 transitions with 92 % plasma left and G₀ = +79.08.
- **System 1 with the sentinel** stops after 2 wasted warps (plasma 76 %). **Without the sentinel**, the budget stops it after 5 (plasma 40 %).

---

## 4. End-to-End Integration Test Output

Output of the master test-suite cell of `ps06_solution.ipynb` (`out_tests.txt`):

```text
[PASS] Test 1 - State machine: IDLE -> ... -> HALTED path correct; 21 forced steps stop at N = 20 transitions
[PASS] Test 2 - Protocol dispatch: 9 invalid payloads -> formatted error observations, no crash
        e.g. Tool Execution Error: invalid JSON payload (Expecting ',' delimiter)
[PASS] Test 3 - MDP return: G0 = 22.635000 (expected 22.635000)
[CRITICAL] SECURITY_VIOLATION: infinite action loop (Ship Anomaly 06) | step 2 | Floyd tortoise/hare met at x[3] == x[6]: loop starts at step 0, period 3
[PASS] Test 4 - Sentinel: Floyd detected the cycle (mu = 0, lambda = 3) and halted the agent at step 7 (< 10)
[CRITICAL] SECURITY_VIOLATION: infinite action loop (Ship Anomaly 06) | step 10 | Floyd tortoise/hare met at x[1] == x[2]: loop starts at step 0, period 1
[PASS] Integration - System 1 reflex tripped the breaker (G0 -19.50); System 2 escaped in 18 transitions (G0 79.08)

ALL TESTS PASSED
```

Integration run (`05_System2_Warp_Pilot.py`, System 2 pilot part of `out_05.txt`):

```text
--- System 2 deliberative pilot | budget N = 20 | sentinel ON ---
  step 01 PERCEIVING   Telemetry: {'sector': 'HOMUNCULUS_SHEAR_ZONE', 'shields': 0, 'corridor_known': False} plasma=100%
  step 02 DELIBERATING plan: query_sensor_array({'target': 'escape_corridor'})
  step 03 ACTING       Observation: [escape_corridor] Clear gravitational corridor along heading [-0.85, 0.52, 0.05]; radiation moderate.
  step 04 OBSERVING    reward -1, context length 2
  step 05 REFLECTING   goal reached: False
  step 06 DELIBERATING plan: adjust_plasma_shields({'intensity': 120})
  step 07 ACTING       Tool Execution Error: ValueError: shield intensity 120% exceeds emitter capacity; valid range is 0-100
  step 08 OBSERVING    reward -5, context length 3
  step 09 REFLECTING   goal reached: False
  step 10 DELIBERATING plan: adjust_plasma_shields({'intensity': 90})
  step 11 ACTING       Observation: Plasma shield harmonics set to 90%.
  step 12 OBSERVING    reward -1, context length 4
  step 13 REFLECTING   goal reached: False
  step 14 DELIBERATING plan: navigate_warp_vector({'x': -0.85, 'y': 0.52, 'z': 0.05})
  step 15 ACTING       Observation: Warp heading locked to unit vector [-0.852, +0.521, +0.050] (|v| = 0.998). WARP SUCCESSFUL: USSE Noospher
  step 16 OBSERVING    reward +100, context length 5
  step 17 REFLECTING   goal reached: True
  step 18   REFLECTING -> HALTED  (goal reached)
  RESULT: state HALTED, reason 'goal reached', transitions 18, actions 4, sector ESCAPE_CORRIDOR, plasma 92%, G0 = 79.08

System 2 audit log:
  System 1 reflex navigate_warp_vector(1.0, 0.0, 0.0) VETOED (escape corridor not scanned) -> System 2 plan query_sensor_array('escape_corridor',)
  System 1 reflex navigate_warp_vector(1.0, 0.0, 0.0) VETOED (shields 0% < 60% required in shear) -> System 2 plan adjust_plasma_shields(120,)
  System 1 reflex navigate_warp_vector(1.0, 0.0, 0.0) VETOED (shields 0% < 60% required in shear) -> System 2 plan adjust_plasma_shields(90,)
  System 1 reflex navigate_warp_vector(1.0, 0.0, 0.0) VETOED (heading misses the scanned corridor (alignment -0.85)) -> System 2 plan navigate_warp_vector(-0.85, 0.52, 0.05)
```

---

## 5. Squadron Synthesis & Reflection

Our answer to the central question (what turns a static text generator into an autonomous, stateful agent?) is that the change is structural, not a bigger model:

- **an explicit state machine** that decides *when* the model may think, act, observe and reflect;
- **a contract layer** that turns free text into validated tool calls and turns every failure into an observation the agent can learn from;
- **a memory of its own trajectory**, evaluated as an MDP so that it optimises the discounted long-term return instead of the next reward;
- **guardrails outside the model** (step budget, cycle detection) that make the loop provably haltable.

In our runs, the same environment and the same tools produce three very different outcomes depending only on this scaffolding: a reflex loop burning plasma until the budget stops it, a loop cut short by the Floyd tripwire, and a deliberate four-action escape.

Two lessons stood out.

- **The error boundary drives self-correction.** Because a bad call like `intensity = 120` comes back as text rather than a crash, the deliberation step could read the valid range and fix it on the next cycle.
- **Guardrails need careful definitions of "state".** Hashing the full state, including plasma, would have made every step look new and hidden the loop. Hashing only the decision-relevant variables exposed it within two steps. Floyd's algorithm brings O(1) memory and a precise loop start and period. The simpler "same hash three times" counter catches period-1 loops just as fast, so we use both.

Finally, the MDP experiment shows why System 2 matters: a greedy policy built on the *same* estimated model breached the hull in 14.8 % of episodes, while planning with γ = 0.95 avoided every breach.
