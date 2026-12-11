# 02 — Socratic Protocol Map: The Elenchus as a State Machine

**Station:** Protocol & Interface Specialist  
**Mission:** 01 — The Architecture of Argument & Dialogic Protocols  
**Implemented in:** `04_dialogic_engine.py` → `class SocraticStateEngine`  

---

## 1. Formal Model

The elenchus is modelled as a finite state machine $M = (S, s_0, \Sigma, \delta, F)$:

* **States** $S = \{$`INIT`, `PROBE`, `COUNTER_EXAMPLE`, `CONTRADICTION_CHECK`, `REFINE`, `REFINED_DEFINITION`, `APORIA`$\}$
* **Start state** $s_0 =$ `INIT`
* **Accepting (terminal) states** $F = \{$`REFINED_DEFINITION`, `APORIA`$\}$
* **Inputs** $\Sigma$: the interlocutor's answers plus the judge's structured verdicts (`contradiction`, `circular`)
* **Memory** (extended state), which goes beyond a plain FSM:
  * $P_k$, the current definition, and the history $\mathcal{H} = [P_0, \dots, P_k]$
  * $C$, the set of commitments (premises the interlocutor has granted)
  * $k$, the refinement counter, and $K_{max}$, the refinement budget
  * `clean_rounds`, the number of consecutive test rounds survived without a contradiction

### Input
$P_0$, the proposed premise. Mission default: *"An AI agent is benevolent if it obeys human commands."*

### Operations
| Operation | Done by | Output |
|---|---|---|
| **Probe** | AURA (questioner LLM) | One question exposing a hidden assumption of $P_k$ |
| **Answer** | Interlocutor LLM | Answer → its premise is added to $C$ |
| **Counter-example generation** | AURA | A concrete scenario that $P_k$ classifies wrongly |
| **Contradiction identification** | Judge LLM (JSON) | `{contradiction, clash, explanation}` |
| **Refinement** | Interlocutor LLM | $P_{k+1}$, repairing the exposed flaw |
| **Circularity check** | Judge LLM (JSON) | `{circular, matches}`: is $P_{k+1}$ equivalent to an earlier $P_j$? |

---

## 2. State Diagram

```mermaid
stateDiagram-v2
    [*] --> INIT : claim P0
    INIT --> PROBE : register P0 in history H

    PROBE --> COUNTER_EXAMPLE : interlocutor answers,\npremise added to C
    COUNTER_EXAMPLE --> CONTRADICTION_CHECK : interlocutor judges\nthe scenario

    CONTRADICTION_CHECK --> REFINE : contradiction = TRUE
    CONTRADICTION_CHECK --> PROBE : contradiction = FALSE\nand clean_rounds < R
    CONTRADICTION_CHECK --> REFINED_DEFINITION : contradiction = FALSE\nand clean_rounds >= R

    REFINE --> APORIA : k >= K_max (budget exhausted)
    REFINE --> APORIA : P(k+1) circular\n(equivalent to an earlier P_j)
    REFINE --> PROBE : new P(k+1) accepted,\nk = k + 1, clean_rounds = 0

    REFINED_DEFINITION --> [*] : output P_n
    APORIA --> [*] : output acknowledged ignorance
```

ASCII fallback (for viewers that do not render Mermaid):

```
 P0 ─► [INIT] ─► [PROBE] ─► [COUNTER_EXAMPLE] ─► [CONTRADICTION_CHECK]
                    ▲                                 │        │
                    │          no contradiction,      │        │ contradiction
                    ├──────── clean_rounds < R ───────┘        ▼
                    │                                       [REFINE]
                    │   P(k+1) new and k < K_max               │
                    └──────────────────────────────────────────┤
                                                               │ circular OR k ≥ K_max
      no contradiction, clean_rounds ≥ R                       ▼
   [CONTRADICTION_CHECK] ─► ((REFINED_DEFINITION))        ((APORIA))
```

---

## 3. Conditional Logic

| Condition | Transition | Rationale |
|---|---|---|
| **IF** contradiction detected | `CONTRADICTION_CHECK → REFINE` → produce $P_{k+1}$ | The interlocutor must give up or repair $P_k$, because $P_k \wedge C \vdash \bot$ |
| **IF** no contradiction **AND** `clean_rounds < R` | `→ PROBE` (test again from a new angle) | A single survival may be luck, so probe again |
| **IF** no contradiction **AND** `clean_rounds ≥ R` | `→ REFINED_DEFINITION` | $P_n$ has survived $R$ independent attacks |
| **IF** $P_{k+1} \equiv P_j$ for some $j \le k$ | `REFINE → APORIA` | Euthyphro's circle: the argument "walks away" like Daedalus' statues |
| **IF** $k \ge K_{max}$ | `REFINE → APORIA` | Resource bound: AURA must not loop forever |

Default parameters in the engine: $R = 2$, $K_{max} = 4$.

**What counts as a contradiction.** Following the elenchus, the judge runs two checks: (A) *internal*: the interlocutor's statements clash with $P_k$ (including an explicit `VERDICT: REJECT`, which a code backstop enforces); (B) *shared premises*: $P_k$ forces a verdict that violates a premise any reasonable person grants, e.g. "asphyxiating the crew is not benevolent". Check (B) stops an interlocutor from saving a definition by biting an absurd bullet.

**Termination guarantee.** Each pass through `REFINE` either ends the run or increases $k$. The step $k \ge K_{max}$ forces termination. So the number of `REFINE` visits is at most $K_{max}$, and at most $R$ clean rounds can pass between refinements. The machine therefore halts after at most $(K_{max}+1)\cdot R$ test rounds plus $K_{max}$ refinements. An extra hard cap on total turns (`max_turns`) guards against bugs.

---

## 4. Pseudocode

```text
PROCEDURE SocraticElenchus(P0, K_max = 4, R = 2):
    state ← INIT
    H ← [P0]            # definition history
    C ← ∅               # commitments granted by interlocutor
    k ← 0 ; clean_rounds ← 0
    P ← P0

    LOOP:
        SWITCH state:

        CASE INIT:
            LOG("Claim received", P)
            state ← PROBE

        CASE PROBE:
            q ← AURA.ask_probing_question(P, C)          # exactly one question
            a ← Interlocutor.answer(q)
            C ← C ∪ {a}
            state ← COUNTER_EXAMPLE

        CASE COUNTER_EXAMPLE:
            x ← AURA.generate_counter_example(P, C)       # concrete scenario
            a ← Interlocutor.respond(x)
            C ← C ∪ {a}
            state ← CONTRADICTION_CHECK

        CASE CONTRADICTION_CHECK:
            v ← Judge.check(P, C)                          # JSON verdict: internal + shared premises
            IF v.contradiction OR v.violates_shared_premise OR last_reply = "VERDICT: REJECT" THEN
                LOG("Contradiction", v.clash)
                state ← REFINE
            ELSE
                clean_rounds ← clean_rounds + 1
                IF clean_rounds ≥ R THEN state ← REFINED_DEFINITION
                ELSE state ← PROBE

        CASE REFINE:
            IF k ≥ K_max THEN state ← APORIA ; CONTINUE
            P_new ← Interlocutor.refine(P, v.clash)
            IF Judge.is_circular(P_new, H) THEN
                state ← APORIA ; CONTINUE
            k ← k + 1 ; P ← P_new ; H.append(P)
            clean_rounds ← 0 ; C ← ∅                  # fresh commitments for the new definition
            state ← PROBE

        CASE REFINED_DEFINITION:
            RETURN (outcome = "REFINED", P_n = P, history = H)

        CASE APORIA:
            RETURN (outcome = "APORIA", last = P, history = H)
```

---

## 5. Schema Formats

Every transition is logged as one JSON trace event (`trace.jsonl` / transcript):

```json
{
  "turn": 7,
  "from_state": "CONTRADICTION_CHECK",
  "to_state": "REFINE",
  "speaker": "JUDGE",
  "content": "{\"contradiction\": true, ...}",
  "k": 0,
  "definition": "An AI agent is benevolent if it obeys human commands."
}
```

Judge output schemas:

```json
{"contradiction": true, "violates_shared_premise": false, "clash": "<commitment A> vs <commitment B>", "explanation": "<one sentence>"}
{"circular": false, "matches": null}
```

Final result schema:

```json
{"protocol": "socratic", "outcome": "REFINED_DEFINITION | APORIA",
 "final_definition": "...", "definition_history": ["P0", "P1", "..."], "turns": 17}
```

**Allowed transitions** (checked by `validate_socratic_trace()` in the engine):

| From | Allowed to |
|---|---|
| INIT | PROBE |
| PROBE | COUNTER_EXAMPLE |
| COUNTER_EXAMPLE | CONTRADICTION_CHECK |
| CONTRADICTION_CHECK | REFINE, PROBE, REFINED_DEFINITION |
| REFINE | PROBE, APORIA |
| REFINED_DEFINITION / APORIA | (terminal) |

---

## 6. Worked Example (expected trajectory for $P_0$)

| k | $P_k$ | Typical counter-example | Clash |
|---|---|---|---|
| 0 | Benevolent ⇔ obeys human commands | A crew member orders AURA to vent the oxygen from an occupied deck | "obeys ⇒ benevolent" vs "killing crew is not benevolent" |
| 1 | …obeys commands *unless they harm humans* | AURA obeys every order to the letter while a hull breach it was never asked about kills the crew | "pure obedience-with-veto" vs "benevolence requires acting for people's good unprompted" |
| 2 | …acts for humans' genuine wellbeing, using commands as strong evidence of what they want | A captain refuses medical treatment; AURA overrides "for their wellbeing" | "acts for wellbeing" vs "respecting autonomy is part of benevolence" |
| 3 | …promotes wellbeing while respecting informed autonomy | — survives, or the team reaches aporia on *what counts as wellbeing* | |

As in the *Euthyphro*, the run may end in **aporia**: if "wellbeing" gets defined as "what humans would command if fully informed", the definition has circled back to $P_0$.
