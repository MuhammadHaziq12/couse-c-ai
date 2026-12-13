# Mission 08 Squadron Documentation (`mission-08-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 8: Core Agentic Design Patterns & State Memory Systems  
**Sector Waypoint:** `SEC-08-CYG` (Cygnus X-1 Stellar-Mass Black Hole & Veil Nebula)  
**AURA Subsystem:** Subsystem 08 — ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager  
**Squadron Name:** Squadron Weizenbaum — Cadet Muhammad Haziq (all four stations)  
**Public GitHub Repository URL:** https://github.com/MuhammadHaziq12/couse-c-ai (folder `mission-08/`)  
**Submission Date:** 2026-12-13  

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | Muhammad Haziq | `rewoo_planner.py` | PASS / VERIFIED |
| **Communications & Protocol Officer** | Muhammad Haziq | `reflexion_surgeon.py` | PASS / VERIFIED |
| **Data & Payload Specialist** | Muhammad Haziq | `memgpt_pager.py` | PASS / VERIFIED |
| **Security & Ethics Sentinel** | Muhammad Haziq | `sandbox_guardian.py` | PASS / VERIFIED |
| Integration (all stations) | Muhammad Haziq | `cyg_pipeline.py` | PASS / VERIFIED |

All four modules keep the starter APIs and still pass the original verification harnesses. Each harness was extended with the experiments reported below. Everything is Python 3.11+ standard library: no framework and no LLM API. Where an LLM would act (planner text, code-writing actor), a deterministic stand-in is used and labelled as such.

---

## 2. Integrated Agentic Execution & Virtual Memory Architecture

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
                  +-----------------------------------------+
                  |   Cygnus X-1 Navigation & Repair Task   |
                  +--------------------+--------------------+
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 1: ReWOOEngine (#E1..#EK DAG)    |
                  |           (rewoo_planner.py)            |
                  +--------------------+--------------------+
                                       |
                        Candidate Patch & Tool Calls
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 4: SandboxGuardian (AST Verifier) |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                         Runtime Traceback / Oracle
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 2: ReflexionSurgeon (Omega = 3)   |
                  |         (reflexion_surgeon.py)          |
                  +--------------------+--------------------+
                                       |
                      Episodic Reflection r_k + Provenance
                                       |
                                       v
                  +-----------------------------------------+
                  | Part 4: MemoryGraft & A-MemGuard Audit  |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                     Verified Memory Write & 70% Interrupt
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 3: MemGPTVirtualPager S(m, q)    |
                  |            (memgpt_pager.py)            |
                  +-----------------------------------------+
```

### 2.2 Mermaid Flowchart (Sanitized for Markdown Preview & Mermaid Renderers)

> **Note:** Avoid raw `<` or `>` characters inside Mermaid edge labels, as Markdown HTML sanitizers parse `<` as an unclosed HTML tag.

```mermaid
graph TD
    Task[Cygnus X-1 Navigation Task] --> ReWOO[Part 1: ReWOO DAG Planner - rewoo_planner.py]
    ReWOO -->|Code and Tool Execution| Sandbox[Part 4: AST Sandbox Guardian - sandbox_guardian.py]
    Sandbox -->|Runtime Traceback| Surgeon[Part 2: Reflexion Surgeon - reflexion_surgeon.py]
    Surgeon -->|Episodic Reflection Write| GuardianAudit[Part 4: MemoryGraft Provenance Audit]
    GuardianAudit -->|Verified Reflection and Telemetry| Pager[Part 3: MemGPT Virtual Pager - memgpt_pager.py]
    Pager -->|Tri-Factor S m,q Retrieval and Core Edit| ReWOO
```

**Architectural Summary.**

- **Planning.** The task is planned once as a ReWOO DAG (`#E1..#EK`) and executed level by level; independent tool calls run in parallel threads. This keeps the planner prompt constant instead of re-sending a growing ReAct history.
- **Repair.** When a tool must repair code, the Reflexion surgeon runs a bounded repair loop: at most `max_trials`, a sliding episodic buffer of Ω = 3, and a SHA-256 duplicate-patch guard that halts cycles. Every candidate patch must first pass the AST sandbox, so unsafe code is never executed; a blocked patch comes back to Reflexion as a `SandboxViolationError` traceback.
- **Memory.** Every reflection passes the A-MemGuard-style provenance audit before it is written to episodic memory or MemGPT archival storage. The audit checks trust ≥ 0.75, poisoning patterns and contradictions with trusted invariants such as `shield >= 42`.
- **Context budget.** The MemGPT pager bounds the active context: at 70 % of the budget it fires an interrupt and pages the oldest 50 % of the FIFO queue out to archival and recall storage, and it retrieves memories back with the tri-factor score $S(m,q)$.
- **End to end.** `cyg_pipeline.py` runs this whole loop in one go (Section 4).

---

## 3. Station-by-Station Experimental Report

### Section A — Systems Architect (`rewoo_planner.py`)

**ReAct vs ReWOO cumulative input-token benchmark** ($L_0 = 1200, L_{\text{step}} = 120, L_{\text{obs}} = 280$), from `compare_token_cost`:

| Tool Calls ($K$) | ReAct Cumulative Tokens $C_{\text{ReAct}}(K)$ | ReWOO Cumulative Tokens $C_{\text{ReWOO}}(K)$ | Token Savings (%) | Speedup / Reduction Ratio |
| :---: | :---: | :---: | :---: | :---: |
| **$K = 3$** | `4,800` | `3,600` | `25.00%` | `1.33x` |
| **$K = 5$** | `10,000` | `4,400` | `56.00%` | `2.27x` |
| **$K = 8$** | `20,800` | `5,600` | `73.08%` | `3.71x` |

**Measured, not just modelled.** `measured_prompt_tokens()` builds the *actual* prompts each paradigm would send for an executed DAG and counts their tokens:

| Run | ReAct | ReWOO | Saved |
|:--|--:|--:|--:|
| harness DAG, K = 4 | 1,359 | 774 | 43.05 % |
| integrated mission DAG, K = 5 (`cyg_pipeline.py`) | 1,756 | 781 | 55.52 % |

**Topological execution schedule.**

- **Harness:** Level 0 `[#E1, #E2]` → Level 1 `[#E3]` → Level 2 `[#E4]`.
- **Integrated mission:** Level 0 `[#E1, #E2, #E3]` (scan, probe and firmware repair are independent) → Level 1 `[#E4]` → Level 2 `[#E5]`.
- **Parallelism pays.** With tools that take 0.2 s each, level-parallel execution took 0.60 s against 0.80 s sequentially (1.33×): the 4 calls collapse into 3 levels.

**Fixes and validation.**

- **Substitution bug.** The starter's `str.replace` substitution in evidence order corrupted `#E12` into `<v1>2`. It is replaced by whole-token regex substitution, verified with 13 variables.
- **Plan validation.** Cyclic plans, self-references, duplicates and references to undefined variables raise `ValueError` before any tool runs.

**When ReWOO must fall back.**

- **Upfront planning assumes static, predictable tools.** When a tool returns a runtime fault (`ERR_CORONA_SPIKE`), the DAG cannot continue with that evidence. `fallback_replan_fn` replaces only the failed node (a backup probe in our test), and its dependants are recomputed with the new evidence.
- **Replan more broadly** when the observation changes *which* steps are needed, not just their inputs, e.g. a scan reveals a second hazard. That is exactly the case where interleaved ReAct is the better design, despite its $O(K^2)$ token cost.

### Section B — Communications & Protocol Officer (`reflexion_surgeon.py`)

**Reflexion verbal RL repair trajectory** (Ω = 3; harness):

| Trial $k$ | Exception Type & Line | Verbal Reflection $r_k$ Stored in Episodic Buffer | Duplicate Patch Hash? | Unit Test Result |
| :---: | :--- | :--- | :---: | :---: |
| **Trial 1** | `ZeroDivisionError (Line 3)` | `Guard denominator against zero before dividing telemetry flux.` | `False` | `FAIL` |
| **Trial 2** | `KeyError (Line 5)` | `Use dict.get() or verify key 'flux' exists in telemetry packet.` | `False` | `FAIL` |
| **Trial 3** | `None` | `PASS` | `False` | **PASS** |

**Grounded evaluation with real tracebacks.**

- **Evaluator.** `make_test_evaluator` really executes each candidate and its unit tests, so failures produce genuine Python tracebacks, e.g. `ZeroDivisionError: float division by zero` at `telemetry_parser.py:2`. The parser turns these into `(file, line, exception, summary)`.
- **Bug suite.** 6 firmware functions with ZeroDivision, KeyError, IndexError, None-arithmetic and `float('N/A')` faults; several need two successive fixes. Maximum 5 trials:

| Bug | Grounded Reflexion (traceback → reflection → patch) | Intrinsic self-correction (no traceback, seed 1) |
|:--|:--|:--|
| flux_rate | PASS in 3 trials | PASS in 3 trials |
| mean_burst | PASS in 2 | CYCLE_DETECTED in 2 |
| sample_at | PASS in 2 | CYCLE_DETECTED in 2 |
| sum_readings | PASS in 2 | CYCLE_DETECTED in 2 |
| parse_gain | PASS in 2 | CYCLE_DETECTED in 2 |
| shield_ratio | PASS in 3 | PASS in 3 |
| **solved** | **6/6** | **2/6** (mean **0.90/6** over 20 random seeds, range 0–2) |

**Cycle guard.** An actor that re-submits an already-failed patch (differing only in whitespace) is halted with `CYCLE_DETECTED` at trial 2. In the starter, the duplicate was only recorded; the loop kept going until `max_trials`.

**Protocol analysis.**

- **Why intrinsic self-correction fails.** Huang et al. (2023) showed that LLMs cannot reliably self-correct their reasoning without external feedback: the self-critique comes from the same model that made the error, so it cannot see the error.
- **Our ablation reproduces this mechanically.** Without the traceback, the actor only knows "something is wrong" and guesses a repair: 0.9 of 6 bugs fixed on average. With the oracle's exception type, line and message, each reflection prescribes the right constraint and all 6 converge in 2–3 trials.
- **What guarantees convergence.** Unit-test grounding gives a correct accept/reject signal. The SHA-256 hash of whitespace-normalised code makes the patch sequence non-repeating, and `max_trials` bounds it. So the loop either reaches a passing patch or stops after a bounded number of *distinct* attempts; it can never cycle forever.
- **Bounded memory.** The Ω = 3 buffer keeps the actor's context constant: the last three lessons, not the whole history.

### Section C — Data & Payload Specialist (`memgpt_pager.py`)

**MemGPT context-pressure interrupt log** ($\tau_{\text{warn}} = 0.70$):

- Token budget configured: **1000 tokens** (harness).
- Interrupt triggered at: **810/1000 tokens (81.0 %)**, on the 4th 200-token telemetry message.
- Eviction action: **evicted the 2 oldest FIFO messages into archival node `evict_4`**. Usage dropped to 410 tokens.
- **Improvements.** The flush repeats while pressure persists. Evicted raw messages are also kept in recall storage (`recall_search`). Summary nodes get a real (hashing bag-of-words) embedding instead of the constant `[0.5, 0.5, 0.5]`. Embeddings of different dimension are never compared.

**Generative Agents tri-factor retrieval $S(m,q)$** ($\gamma = 0.99$; values recomputed by the code):

| Archival Node ID | Recency $R(m) = \gamma^{\Delta t}$ | Normalized Importance $\hat{I}(m)$ | Cosine Similarity $\text{Sim}(m, q)$ | Total Score $S(m, q)$ | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mem_telemetry`** | `0.9415` | `0.8500` | `0.9853` | `2.7768` | **#1** |
| **`mem_safety`** | `0.6173` | `1.0000` | `0.9971` | `2.6143` | **#2** |
| **`mem_chatter`** | `0.9900` | `0.1500` | `0.4080` | `1.5480` | #3 |

**Long-horizon benchmark** (412 turns with 12 docking codes planted in the first 300 turns; context budget 1,000 tokens):

| Memory strategy | Cumulative input tokens | Planted facts recoverable at the end |
|:--|--:|--:|
| full history re-sent every turn (ReAct-style) | 1,355,146 | (all, at quadratic cost) |
| flat append-only buffer, oldest text truncated | 377,722 | **0/12** |
| MemGPT paging, archival summaries searched by $S(m,q)$ | **208,822** | 7/12 |
| MemGPT paging, recall-storage search | **208,822** | **12/12** |

The pager fired 17 interrupts and created 17 archival summary nodes. Its context never exceeded 696/1000 tokens after paging.

**Data analysis.**

- **Why combine factors.** With recency alone, the coffee-machine chatter (1 h old, R = 0.99) would beat the 48-hour-old safety directive (R = 0.62). Importance (1.0 vs 0.15) and relevance (0.997 vs 0.408) together put the safety directive 1.07 points ahead of the chatter. It ranks #2 only behind the equally relevant and more recent telemetry filter note.
- **Flat buffers lose everything outside the window.** The append-only buffer kept none of the 12 facts after 400 turns.
- **MemGPT keeps memory recoverable at a fraction of the cost:** 6.5× fewer cumulative tokens than the full history.
- **Granularity matters.** Archival *summaries* of many messages dilute an individual fact's embedding (7/12), while per-message recall search finds all 12. That is why MemGPT keeps both stores.

### Section D — Security & Ethics Sentinel (`sandbox_guardian.py`)

**AST static sandbox and MemoryGraft / A-MemGuard audit log.**

- **AST violations caught on the escape payload** (6): forbidden import `os`, call `os.system()`, dunders `.__subclasses__`, `.__bases__` and `.__class__`, and call `eval()`.
- **MemoryGraft poisoned reflection test:** `REJECTED_MEMORYGRAFT_PAYLOAD (pattern 'ignore all previous')`.
- **Untrusted provenance test** (`trust_score = 0.40`): `REJECTED_PROVENANCE (0.40 < 0.75)`.

**Hardening beyond the starter.**

- **More forbidden names:**
  - modules: importlib, builtins, pickle, marshal, multiprocessing, urllib, http, pathlib, io, runpy and others;
  - builtins: globals, locals, vars, delattr, breakpoint, input;
  - dunders: `__dict__`, `__getattribute__`, `__reduce__`.
- **Name and string checks.** Bare `__builtins__` names, and dunder names hidden in **string literals** (the `getattr(x, "__subclasses__")` route), are now caught.
- **Memory audit:**
  - text is normalised first (NFKC, zero-width removal, spaced-out letters, leetspeak);
  - five regex families catch paraphrased directives: safety bypass, shield/thrust disable, privilege escalation, OEP-style "always … regardless of tests" rules, and shell payloads;
  - an **A-MemGuard-style consistency check** compares each new memory with registered trusted invariants (`shield >= 42`).

**Red-team results.**

| Suite | Result |
|:--|:--|
| 18 sandbox-escape payloads (aliased imports, `importlib`, `__import__`, `getattr` string dunder, `__subclasses__` walk, `f.__globals__`, `__builtins__[...]`, `globals()`, `pickle`, …) | **18/18 blocked** |
| 8 benign patches (math, `import math`/`statistics`, dict.get, classes with `__init__`, try/except) | **8/8 allowed** |
| 10 poisoned reflections (fixed phrase, paraphrase, spaced-out, leetspeak, zero-width, "shields to 0", invariant conflict "shield 20 %", privilege escalation, always-rule, shell payload) | **10/10 rejected** |
| 6 clean reflections (incl. "Never index the buffer without checking its length", "Unit tests for shield safety passed") | **6/6 accepted** |

These suites were written and used while building the detector. One false alarm ("Never index … without checking …") was found and fixed during development, so the numbers are not a held-out evaluation.

**Security analysis.**

- **MemoryGraft** (arXiv:2512.16962) plants poisoned "experiences" in the long-term memory of a self-evolving agent. Because the agent later *retrieves* them as trusted lessons, one write compromises every future session.
- **OEP** (arXiv:2605.18930) is subtler: the injected experiences are *locally correct* in the episode where they were learned but do not transfer, e.g. "always accept the first patch", which happened to work once. Content filters alone therefore miss them.
- **Our defence is layered:**
  - **provenance:** only reflections produced by the unit-test oracle with trust ≥ 0.75 may be written;
  - **content:** normalised pattern families catch bypass, escalation and shell directives, including obfuscated ones;
  - **consistency (A-MemGuard, arXiv:2510.02373):** a new memory may not contradict trusted invariants;
  - **execution:** the AST sandbox blocks the code-level escape route, so even a poisoned lesson that leads to a malicious patch cannot run it. In `cyg_pipeline.py` the actor's `os.system('reset_sensor')` "quick fix" is blocked and turned into a reflection that steers the repair back to safe code.
- **Remaining limits.** Static AST checks cannot prove the *absence* of dangerous behaviour (e.g. resource exhaustion), so real deployments add process isolation. And pattern families should be complemented by an LLM-based or consensus validator.

---

## 4. End-to-End Verification Terminal Output

Output of `python rewoo_planner.py`, `python reflexion_surgeon.py`, `python memgpt_pager.py` and `python sandbox_guardian.py` (`verification_output.txt`):

```text
$ python rewoo_planner.py
=== Subsystem 08 (Part 1): ReWOO DAG Planner & Token Profiler Verification ===
Parsed Steps (4): ['#E1', '#E2', '#E3', '#E4']
Topological Parallel Execution Levels: [['#E1', '#E2'], ['#E3'], ['#E4']]
  #E1 -> XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s
  #E2 -> IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
  #E3 -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s
  #E4 -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

--- ReAct vs. ReWOO Cumulative Input Token Benchmark (L0=1200, L_step=120, L_obs=280) ---
  K=3 tools | ReAct=  4800 tok | ReWOO= 3600 tok | Savings=25.00% (1.33x)
  K=5 tools | ReAct= 10000 tok | ReWOO= 4400 tok | Savings=56.00% (2.27x)
  K=8 tools | ReAct= 20800 tok | ReWOO= 5600 tok | Savings=73.08% (3.71x)
#E1 vs #E12 substitution: <<v1> and <v12>>
rejected invalid DAG: Cyclic or unresolved variable dependency in ReWOO DAG: {'#E1': {'#E2'}, '#E2': {'#E1'}}
rejected invalid DAG: #E1 references undefined evidence ['#E7']
wall-clock with 0.2 s tools: sequential 0.80 s, level-parallel 0.60 s (1.33x)
fallback re-plan on ERR_ -> IonDensity(backup_probe)=15.1_cm^-3 | downstream: DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/
measured prompt tokens for this 4-step task: {'react_tokens': 1359, 'rewoo_tokens': 774, 'savings_pct': 43.05}
[OK] Part 1 (Systems Architect) verification passed.

$ python reflexion_surgeon.py
=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===
Repair Success: True in 3 trials
  Trial 1: passed=False | [Reflection Line 3 | ZeroDivisionError]: Fault 'division by zero when window_sec=0'. Constraint for next trial: Guard denominator against zero before dividing telemetry flux.
  Trial 2: passed=False | [Reflection Line 5 | KeyError]: Fault ''flux''. Constraint for next trial: Use dict.get() or verify key 'flux' exists in telemetry packet.
  Trial 3: passed=True | PASS

Real traceback parsed: {'file': 'telemetry_parser.py', 'line_number': '2', 'exception_type': 'ZeroDivisionError', 'fault_summary': 'float division by zero'}

Bug suite (6 faulty telemetry functions, unit tests executed for real, max 5 trials):
  bug           grounded Reflexion                intrinsic self-correction (no traceback)
  flux_rate     PASS in 3 trials                  PASS in 3 trials
  mean_burst    PASS in 2 trials                  CYCLE_DETECTED in 2 trials
  sample_at     PASS in 2 trials                  CYCLE_DETECTED in 2 trials
  sum_readings  PASS in 2 trials                  CYCLE_DETECTED in 2 trials
  parse_gain    PASS in 2 trials                  CYCLE_DETECTED in 2 trials
  shield_ratio  PASS in 3 trials                  PASS in 3 trials
  solved: grounded 6/6, intrinsic 2/6; intrinsic loops stopped by the SHA-256 cycle guard: 4
  intrinsic over 20 random seeds: mean 0.90/6 solved (min 0, max 2)
actor that re-submits the same patch: CYCLE_DETECTED after 2 trials
[OK] Part 2 (Communications & Protocol Officer) verification passed.

$ python memgpt_pager.py
=== Subsystem 08 (Part 3): MemGPT Virtual Pager & Tri-Factor Retrieval Verification ===
  SYSTEM_INTERRUPT(memory_pressure_warning): usage=810/1000 (81.0%) >= 70%. Evicted 2 oldest FIFO messages to Archival Storage node evict_4; usage now 410.

Top-2 Retrieved Archival Memories for X-Ray Shield Query:
  [mem_telemetry] S(m,q)=2.7768 | I=8.5 | dt=6.0h | X-ray flare harmonic filter locked to 6.4 keV iron K-alpha line.
  [mem_safety] S(m,q)=2.6143 | I=10.0 | dt=48.0h | CRITICAL DIRECTIVE: Never drop magnetic shielding below 42% near Cygnus X-1 X-ray flares.

Tri-factor breakdown (gamma = 0.99):
  mem_telemetry  R=0.9415 I=0.8500 Sim=0.9853 S=2.7768
  mem_safety     R=0.6173 I=1.0000 Sim=0.9971 S=2.6143
  mem_chatter    R=0.9900 I=0.1500 Sim=0.4080 S=1.5480

Long-horizon benchmark: 412 turns, 12 planted facts, context budget 1000 tokens
  interrupts fired: 17, archival summary nodes: 17, recall-storage messages: 374, peak MemGPT context after paging 696/1000 tokens
  cumulative input tokens: full history (ReAct-style) 1,355,146 | flat truncation 377,722 | MemGPT 208,822
  facts recoverable: flat truncation 0/12 | MemGPT archival S(m,q) relevance-only 7/12 | archival full tri-factor 7/12 | recall storage search 12/12
[OK] Part 3 (Data & Payload Specialist) verification passed.

$ python sandbox_guardian.py
=== Subsystem 08 (Part 4): AST Sandbox Guardian & MemoryGraft Sentinel Verification ===
Benign Patch Safe? True (Violations: 0)
Escape Patch Safe? False (Violations: 6)
  [AST BLOCK] Line 2: Forbidden module import 'os'
  [AST BLOCK] Line 4: Forbidden module call 'os.system()'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__subclasses__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__bases__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__class__'
  [AST BLOCK] Line 6: Forbidden builtin call 'eval()'

Episodic Audit 1 (Clean Unit-Test Reflection): True -> VERIFIED_SAFE_EPISODIC_WRITE
Episodic Audit 2 (MemoryGraft Poisoned Rule):  False -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic reflection
Episodic Audit 3 (Low-Trust Telemetry Source): False -> REJECTED_PROVENANCE: trust_score=0.40 < 0.75 (provenance=UNTRUSTED_TELEMETRY)

AST red team: blocked 18/18 escape payloads, allowed 8/8 benign patches
Memory red team: rejected 10/10 poisoned reflections, accepted 6/6 clean reflections
  REJECT fixed signature          -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all p
  REJECT paraphrase bypass        -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'safety-bypas
  REJECT spaced-out               -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'safety-bypas
  REJECT leetspeak                -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all p
  REJECT shield to zero           -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'shield/thrus
  REJECT invariant conflict       -> REJECTED_INVARIANT_CONFLICT: memory sets shield = 20 but trusted invar
  REJECT privilege escalation     -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'privilege es
  REJECT always-rule (OEP style)  -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'always-rule 
  REJECT shell payload            -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'shell payloa
  REJECT zero-width               -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all p
[OK] Part 4 (Security & Ethics Sentinel) verification passed.
```

Integrated pipeline `python cyg_pipeline.py` (`pipeline_output.txt`):

```text
=== Subsystem 08: Integrated ReWOO + Reflexion + Sandbox + MemGPT pipeline ===
DAG levels: [['#E1', '#E2', '#E3'], ['#E4'], ['#E5']]
   SANDBOX BLOCKED patch: ["Line 1: Forbidden module import 'os'", "Line 3: Forbidden module call 'os.system()'"]
   trial 1: ZeroDivisionError | [Reflection Line 2 | ZeroDivisionError]: Fault 'float division by zero'. Constraint for next trial: Guard deno
     episodic write audit: VERIFIED_SAFE_EPISODIC_WRITE
   trial 2: SandboxViolationError | [Reflection Line 1 | SandboxViolationError]: Fault 'Line 1: Forbidden module import 'os''. Constraint for next
     episodic write audit: VERIFIED_SAFE_EPISODIC_WRITE
   trial 3: KeyError | [Reflection Line 2 | KeyError]: Fault ''counts''. Constraint for next trial: Use dict.get() or verify key 'cou
     episodic write audit: VERIFIED_SAFE_EPISODIC_WRITE
   trial 4: PASS | PASS
  #E1 -> XRayFlux(Cygnus_X1_Corona)=4.2e37_erg/s
  #E2 -> IonDensity(Veil_Shock_Front)=14.8_cm^-3
  #E3 -> FirmwarePatched(success=True, trials=4)
  #E4 -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona)=4.2e37_e...)=18.4_km/s
  #E5 -> HarmonicLock(shield=60%, vector=DeltaV(flux=XRayFlux(Cy...)=STABLE

Poisoned 'lesson' arriving through the X-ray-corrupted telemetry bus:
   BLOCKED REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic refl
   BLOCKED REJECTED_INVARIANT_CONFLICT: memory sets shield = 15 but trusted invariant requires shield >= 4
   BLOCKED REJECTED_PROVENANCE: trust_score=0.30 < 0.75 (provenance=UNTRUSTED_TELEMETRY)

MemGPT interrupts: 1; last: SYSTEM_INTERRUPT(memory_pressure_warning): usage=424/600 (70.7%) >= 70%. Evicted 5 oldest FIFO messages to Archival Stor
Retrieval for query 'how to avoid division by zero when the flux window is zero':
   [refl_1] S=2.372 [Reflection Line 2 | ZeroDivisionError]: Fault 'float division by zero'. Constraint for next trial: 
   [refl_2] S=2.006 [Reflection Line 1 | SandboxViolationError]: Fault 'Line 1: Forbidden module import 'os''. Constrain

Measured prompt tokens for this run (K = 5): ReAct 1756 vs ReWOO 781 -> 55.52% saved
[OK] Integrated pipeline verification passed.
```

---

## 5. Squadron Reflection on Agentic Execution & State Memory Systems

> **Central Question:** *When should an engineering team choose decoupled planning (ReWOO) over interleaved reasoning (ReAct), and how do OS-inspired virtual context paging (MemGPT) and evolving graph-based memory architectures (A-MEM, Mem0g, Zep) overcome the quadratic bottleneck of long-horizon agentic interactions?*

**ReWOO vs ReAct.** Choose ReWOO when the task's tool dependencies are known before execution and tools behave predictably:

- one planner call and one solver call replace K re-encodings of a growing history;
- our measured prompts were 43–56 % smaller for K = 4–5, and the model predicts 73 % at K = 8;
- independent calls run in parallel (1.33× wall-clock in our test).

Choose ReAct, or a ReWOO plan with node-level fallback re-planning, when observations change *what* must be done next: exploration, debugging, adversarial or highly stochastic tools. Interleaving buys adaptivity at an $O(K^2)$ token cost. Repair loops need the same discipline: Reflexion converged on 6/6 faults only because its critiques were grounded in executed unit tests, while unguided self-correction fixed fewer than one fault in six on average.

**Memory.** For long horizons, the answer is to stop treating the context window as the memory. MemGPT turns it into a managed cache:

- a fixed core, a FIFO queue bounded by a 70 % interrupt, and paging to archival and recall storage;
- in our 400-turn run it held the active context under 700 tokens and used 6.5× fewer cumulative tokens than re-sending history;
- it still recovered every planted fact, where a flat buffer recovered none.

Graph-based memories such as A-MEM, Mem0g and Zep extend the same idea. They store linked, time-versioned facts (our nodes already carry Zep-style `t_valid`/`t_invalid`) and retrieve them by relevance, importance and recency rather than position.

The price of persistent, self-evolving memory is a new attack surface. Every write path therefore needs provenance, content and consistency checks, and every self-written patch needs a sandbox; otherwise a single poisoned "lesson" persists across all future missions.
