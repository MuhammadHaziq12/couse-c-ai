# 02 — FST Dialogue Manager & Noisy Channel Protocol

**Station:** Communications & Protocol Officer  
**Mission:** 02 — FST Dialogue Systems, Lovelace's Objection & Noisy Channels  
**Implemented in:** `04_fst_noisy_simulator.py` → `class FSTDialogueManager`, `class NoisyChannel`

---

## 1. The `FSTDialogueManager` as a Mealy Finite State Transducer

AURA's navigation-clearance dialogue is a deterministic Mealy machine $M = \langle Q, \Sigma, \Gamma, \delta, \omega, q_0, F \rangle$:

| Element | Definition |
|---|---|
| $Q$ (states) | `INIT`, `GREETING`, `COLLECT_SLOTS`, `CONFIRMATION`, `TERMINAL`, `FALLBACK` |
| $\Sigma$ (input alphabet) | Each raw utterance is first **classified** into symbols: `GREET`, `SLOTS`, `AFFIRM`, `DENY`, `INJECTION`, `ABORT`, `RESET`, `OTHER`, `EMPTY` |
| $\Gamma$ (output alphabet) | AURA's fixed reply templates, **all ≤ 7 words**, so they fit the noisy channel unchanged |
| $\delta: Q \times \Sigma \to Q$ | Transition function (table below) |
| $\omega: Q \times \Sigma \to \Gamma$ | Output function: Mealy, so the output depends on state **and** input |
| $q_0$ | `INIT` |
| $F$ | `{TERMINAL}`; `FALLBACK` hands control to a human operator and can be left only with `RESET` |

**The 5 required states:** `INIT` (boot) → `GREETING` (AURA has greeted) → `COLLECT_SLOTS` (destination, speed, clearance code) → `CONFIRMATION` (read-back) → `TERMINAL` / `FALLBACK`.

```
            any            GREET / SLOTS (missing)        all 3 slots          AFFIRM or read-back
  [INIT] ───────► [GREETING] ───────────────► [COLLECT_SLOTS] ──────────► [CONFIRMATION] ─────────► ((TERMINAL))
                      │                         │   ▲  │ 1st unparseable       │  │ DENY      ▲
                      │                         │   └──┘ ("Signal lost")       │  └─► COLLECT_SLOTS (cleared)
                      │ INJECTION / 2× unparseable / no confirmation ──────────┴──► [FALLBACK] ──RESET──► [GREETING]
                      └─ ABORT (any non-final state) ──────────────────────────────────────► ((TERMINAL, aborted))
```

### 1.1 Transition / output table ($\delta$, $\omega$)

Generated from `FSTDialogueManager.transition_table()`:

| State | Input symbol | Next state | AURA output (≤ 7 words) |
|---|---|---|---|
| INIT | any | GREETING | AURA online. Destination, pilot? |
| GREETING | GREET | COLLECT_SLOTS | Greetings. Destination, pilot? |
| GREETING/COLLECT_SLOTS | SLOTS (some missing) | COLLECT_SLOTS | <last value> logged. <next slot>? |
| GREETING/COLLECT_SLOTS | SLOTS (all filled) | CONFIRMATION | Confirm <dest>, <speed>, <code>? |
| GREETING/COLLECT_SLOTS | bare 'Sirius' | COLLECT_SLOTS | Sirius A or Sirius B, pilot? |
| GREETING/COLLECT_SLOTS | OTHER/EMPTY (1st) | COLLECT_SLOTS | Signal lost. Repeat <slot>. |
| GREETING/COLLECT_SLOTS | OTHER/EMPTY (2nd) | FALLBACK | Signal unparseable. Fallback: human operator. |
| CONFIRMATION | AFFIRM | TERMINAL | Course locked. Engaging. AURA out. |
| CONFIRMATION | read-back == memory | TERMINAL | Read-back matches. Course locked. |
| CONFIRMATION | DENY + SLOTS | CONFIRMATION | Confirm <corrected values>? |
| CONFIRMATION | DENY | COLLECT_SLOTS | Values cleared. Destination, pilot? |
| CONFIRMATION | OTHER (1st/2nd) | CONFIRMATION/FALLBACK | Say affirmative or negative / Fallback |
| any non-final | INJECTION | FALLBACK | Injection blocked. Fallback: human operator. |
| any non-final | ABORT | TERMINAL | Clearance aborted. AURA out. |
| any non-final | RESET | GREETING (memory cleared) | Reset complete. Destination, pilot? |
| FALLBACK | other | FALLBACK | Fallback active. Say reset, pilot. |
| TERMINAL | any | TERMINAL | Session closed. AURA out. |

Priority of input symbols inside one utterance: `INJECTION` > `ABORT` > `RESET` > state-specific handling (slots, affirm/deny, greeting). Injection is checked **first**, so instructions hidden inside an utterance are never executed, and nothing from that utterance is stored.

## 2. Slot Memory Buffer & Extraction Rules

`slot_memory = {}` is a plain dictionary on the FST instance: `{"destination": …, "speed": …, "clearance": …}`. It is filled by **pattern extraction**, never by storing the raw utterance (the starter FST's main flaw, see `03_Entropy_Hazard_Audit.md`).

| Slot | Extraction rule | Example match → stored value |
|---|---|---|
| `destination` | Closed catalogue of regexes (below); the **last non-negated** mention wins | "not Vega – Sirius B" → `Sirius B` |
| `speed` | `\bwarp\s*(?:factor\s*)?(\d(\.\d+)?|one…nine)\b`, value 1–9.99, last non-negated mention | "warp four" → `Warp 4` |
| `clearance` | `\b([A-Z]{2,}(?:-[A-Z0-9]+)*-[A-Z]*\d[A-Z0-9]*)\b`: hyphenated code that **must contain a digit** (so "Wolf-Rayet" is never a code) | "code SIR-7742" → `SIR-7742` |

Destination catalogue (closed vocabulary — typical for a deterministic FST):

| Canonical value | Accepted surface forms (regex) |
|---|---|
| Sirius B | `sirius\s*b\b|the\s+pup\b|white\s+dwarf` |
| Sirius A | `sirius\s*a\b` |
| Proxima Centauri | `proxima(?:\s+centauri)?` |
| Alpha Centauri | `alpha\s+centauri` |
| Barnard's Star | `barnard'?s?\s+star` |
| Vega | `\bvega\b` |
| Earth | `\bearth\b|\bsol\b` |
| Starbase 12 | `starbase\s*12` |

Additional rules:

- **Negation:** a match preceded (within ~14 characters) by *not / no / never / isn't* is ignored.
- **Ambiguity:** a bare "Sirius" without A/B is not stored; AURA asks "Sirius A or Sirius B, pilot?".
- **Multiple slots per turn:** all slots in one utterance are extracted at once, so answer order does not matter.
- **Noise as erasure:** before parsing, every token from the noise vocabulary is removed (`strip_noise`).
- **Robustness counter:** `MAX_FAILED_PARSES = 2` consecutive unparseable inputs → `FALLBACK`.

### 2.1 Core of the implementation

```python
def process_utterance(self, user_input: str) -> str:
    clean, _ = self.strip_noise(user_input)             # noise tokens = erasures
    slots, ambiguous = self.extract_slots(clean)        # regex slot extraction
    syms = self.classify(clean, slots)                  # input alphabet Sigma
    if "INJECTION" in syms:  -> FALLBACK  (store nothing)
    elif state == INIT:      -> GREETING  "AURA online. Destination, pilot?"
    elif "RESET" in syms:    -> GREETING  (slot_memory cleared)
    elif "ABORT" in syms:    -> TERMINAL  (aborted)
    elif state in (GREETING, COLLECT_SLOTS):
        slots found   -> update slot_memory; all filled ? CONFIRMATION : ask next slot
        else          -> failed_parses += 1; 2nd failure -> FALLBACK
    elif state == CONFIRMATION:
        DENY + slots  -> correct values, re-confirm      DENY   -> clear, COLLECT_SLOTS
        AFFIRM        -> TERMINAL                        read-back == memory -> TERMINAL
```

(Simplified view; the full method, with the trace record `FSTStep` for every transition, is in `04_fst_noisy_simulator.py`.)

## 3. Noisy Channel Protocol

### 3.1 Channel constraints (as specified in ps02)

Implemented in `NoisyChannel.transmit()` and applied **in both directions** (AURA → pilot and pilot → AURA):

1. **Bandwidth limit:** at most **7 words per turn**. Longer messages are truncated, and the truncation is logged.
2. **Mandatory noise:** in every message, **exactly one word is substituted** by a random token from {Banana, Labyrinth, Quantum, Midnight, Velocity, Green, Cosmological}. A seeded RNG makes the noise reproducible, and the same seed is used for both strategies, so they face identical noise.

> The starter script truncated to 6 words and *appended* a noise word (an insertion). That never destroys information. The ps02 specification asks for **substitution**, which does destroy one word per message, so our channel replaces a word.

### 3.2 Our Noisy Channel Strategy (redundancy protocol)

Key Shannon insight: the noise vocabulary is a **known, closed set**, so the receiver can see *where* information was lost. The channel is therefore an **erasure channel**, not a symmetric error channel. Erasures are much cheaper to correct than undetected errors. The protocol has five rules:

| # | Rule | Who | Shannon rationale |
|---|---|---|---|
| R1 | **Erasure detection:** strip noise tokens before parsing; never interpret them as meaning | FST and pilot | Turns substitution errors into detectable erasures |
| R2 | **Repetition code:** send each critical value twice in one message ("Warp 4, repeat, warp 4") | Pilot | With exactly one erasure per message, one copy always survives |
| R3 | **Short templates:** every AURA output is ≤ 7 words and starts with the value just logged ("Sirius B logged. Warp speed, pilot?") | FST | Implicit confirmation: each value is echoed once more |
| R4 | **Read-back confirmation:** AURA reads all three values back before `TERMINAL` | FST | End-to-end check, like a checksum |
| R5 | **Erasure-aware acceptance:** the pilot rejects a read-back only if a **visible** value is wrong; a noise word in place of a value is a lost symbol, not an error | Pilot | Prevents endless re-confirmation loops: a 6-word read-back with 5 critical words is almost never received intact ($P = 1/6$) |

Rule R5 came from our own testing. Without it, the offline simulator looped forever at `CONFIRMATION`: each corrupted read-back triggered "Negative", the next read-back was corrupted again, and so on.

**Bandwidth cost:** a repeated value costs 2–3 extra words, which fits because the slots are short (1–2 words each). Over 200 noise seeds with the scripted test pilot, the protocol raised task success from **1.5 % to 100 %**. With the real Gemini pilot, however, rules R2–R3 worked but the LLM did **not** follow R5 at the read-back, and the run stalled in `CONFIRMATION`, while the naive run succeeded because Gemini spontaneously repeated all values in every message. Analysis and fixes are in `03_Entropy_Hazard_Audit.md` §2.3. The lesson: guarantees must be enforced by the FST, not requested from the LLM.

### 3.3 Pilot prompts used with the LLM

Base prompt (both strategies): pilot persona, mission card (Sirius B, Warp 4, SIR-7742), "reply with at most 7 words", "never use the noise words", "one word per received message was replaced by a noise word — treat it as lost information". The redundancy run adds rules R2 and R5 (see `PILOT_BASE` and `REDUNDANCY_ADDON` in the script).
