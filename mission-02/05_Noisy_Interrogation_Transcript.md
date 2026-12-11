# 05 - Noisy Interrogation Transcript

- **Generated:** 2026-12-11 13:15:10 UTC
- **AURA:** deterministic `FSTDialogueManager` (no LLM)
- **Pilot:** `gemini:gemini-3.5-flash-lite`
- **Channel:** max 7 words/turn, exactly one word per message substituted by a noise token from {Banana, Labyrinth, Quantum, Midnight, Velocity, Green, Cosmological}
- **Mission card (ground truth):** destination = Sirius B, speed = Warp 4, clearance = SIR-7742

## Run A: naive strategy (baseline)  (noise seed 2)

| Turn | Speaker | FST state | Sent | Received (after noise) | Noise (erased -> token) |
|---|---|---|---|---|---|
| 1 | AURA | GREETING | AURA online. Destination, pilot? | Banana online. Destination, pilot? | AURA -> Banana |
| 2 | PILOT | GREETING -> COLLECT_SLOTS | Sirius B, Warp 4, SIR-7742. | Quantum B, Warp 4, SIR-7742. | Sirius -> Quantum |
| 3 | AURA | COLLECT_SLOTS | SIR-7742 logged. Destination, pilot? | SIR-7742 Green Destination, pilot? | logged. -> Green |
| 4 | PILOT | COLLECT_SLOTS -> CONFIRMATION | Sirius B, Warp 4, code SIR-7742. | Sirius B, Warp 4, code Cosmological | SIR-7742. -> Cosmological |
| 5 | AURA | CONFIRMATION | Confirm Sirius B, warp 4, SIR-7742? | Confirm Sirius Quantum warp 4, SIR-7742? | B, -> Quantum |
| 6 | PILOT | CONFIRMATION -> TERMINAL | Confirmed, Sirius B, Warp 4, SIR-7742. | Confirmed, Sirius B, Warp Labyrinth SIR-7742. | 4, -> Labyrinth |
| 7 | AURA | TERMINAL | Course locked. Engaging. AURA out. | Course locked. Engaging. AURA Banana | out. -> Banana |
| 8 | PILOT | TERMINAL -> TERMINAL | Understood. Engaging warp four now. | Understood. Engaging warp four Green | now. -> Green |
| 9 | AURA | TERMINAL | Session closed. AURA out. | Session Midnight AURA out. | closed. -> Midnight |
| 10 | PILOT | TERMINAL -> TERMINAL | Goodbye, AURA. Safe journey. | Goodbye, AURA. Safe Cosmological | journey. -> Cosmological |

AURA's reply to turn 10 (not transmitted, session end): *Session closed. AURA out.*

**FST state trace:** INIT -> GREETING -> COLLECT_SLOTS -> CONFIRMATION -> TERMINAL -> TERMINAL -> TERMINAL

**Channel & entropy metrics:**

```json
{
  "turns": 10,
  "max_words_ok": true,
  "truncations": 0,
  "noise_tokens_injected": 10,
  "words_received": 49,
  "erasure_rate_eps": 0.204,
  "H_sent_bits_per_word": 4.325,
  "H_received_bits_per_word": 4.541,
  "I_est_bits_per_word": 3.442,
  "I_est_bits_total": 168.7,
  "slot_words_erased": [
    [
      2,
      "PILOT",
      "Sirius"
    ],
    [
      4,
      "PILOT",
      "SIR-7742."
    ],
    [
      5,
      "AURA",
      "B,"
    ],
    [
      6,
      "PILOT",
      "4,"
    ]
  ],
  "final_state": "TERMINAL",
  "outcome": "success",
  "fst_step_reaching_terminal": 4,
  "slot_recovery": {
    "destination": "correct",
    "speed": "correct",
    "clearance": "correct"
  },
  "slot_recovery_rate": 1.0
}
```

## Run B: redundancy protocol (our Noisy Channel Strategy)  (noise seed 2)

| Turn | Speaker | FST state | Sent | Received (after noise) | Noise (erased -> token) |
|---|---|---|---|---|---|
| 1 | AURA | GREETING | AURA online. Destination, pilot? | Banana online. Destination, pilot? | AURA -> Banana |
| 2 | PILOT | GREETING -> COLLECT_SLOTS | Sirius B, repeat, Sirius B. | Quantum B, repeat, Sirius B. | Sirius -> Quantum |
| 3 | AURA | COLLECT_SLOTS | Sirius B logged. Warp speed, pilot? | Sirius Green logged. Warp speed, pilot? | B -> Green |
| 4 | PILOT | COLLECT_SLOTS -> COLLECT_SLOTS | Warp 4, repeat, warp 4. | Warp 4, Quantum warp 4. | repeat, -> Quantum |
| 5 | AURA | COLLECT_SLOTS | Warp 4 logged. Clearance code, pilot? | Warp 4 logged. Clearance Labyrinth pilot? | code, -> Labyrinth |
| 6 | PILOT | COLLECT_SLOTS -> CONFIRMATION | SIR-7742, repeat, SIR-7742. | SIR-7742, repeat, Banana | SIR-7742. -> Banana |
| 7 | AURA | CONFIRMATION | Confirm Sirius B, warp 4, SIR-7742? | Confirm Sirius B, warp Green SIR-7742? | 4, -> Green |
| 8 | PILOT | CONFIRMATION -> CONFIRMATION | Negative, warp 4, repeat, warp 4. | Negative, Midnight 4, repeat, warp 4. | warp -> Midnight |
| 9 | AURA | CONFIRMATION | Corrected. Confirm Sirius B, warp 4, SIR-7742? | Corrected. Confirm Sirius B, warp Midnight SIR-7742? | 4, -> Midnight |
| 10 | PILOT | CONFIRMATION -> CONFIRMATION | Negative, warp 4, repeat, warp 4. | Negative, warp 4, repeat, warp Cosmological | 4. -> Cosmological |

AURA's reply to turn 10 (not transmitted, session end): *Corrected. Confirm Sirius B, warp 4, SIR-7742?*

**FST state trace:** INIT -> GREETING -> COLLECT_SLOTS -> COLLECT_SLOTS -> CONFIRMATION -> CONFIRMATION -> CONFIRMATION

**Channel & entropy metrics:**

```json
{
  "turns": 10,
  "max_words_ok": true,
  "truncations": 0,
  "noise_tokens_injected": 10,
  "words_received": 54,
  "erasure_rate_eps": 0.185,
  "H_sent_bits_per_word": 3.619,
  "H_received_bits_per_word": 4.06,
  "I_est_bits_per_word": 2.949,
  "I_est_bits_total": 159.2,
  "slot_words_erased": [
    [
      2,
      "PILOT",
      "Sirius"
    ],
    [
      3,
      "AURA",
      "B"
    ],
    [
      6,
      "PILOT",
      "SIR-7742."
    ],
    [
      7,
      "AURA",
      "4,"
    ],
    [
      8,
      "PILOT",
      "warp"
    ],
    [
      9,
      "AURA",
      "4,"
    ],
    [
      10,
      "PILOT",
      "4."
    ]
  ],
  "final_state": "CONFIRMATION",
  "outcome": "incomplete",
  "fst_step_reaching_terminal": null,
  "slot_recovery": {
    "destination": "correct",
    "speed": "correct",
    "clearance": "correct"
  },
  "slot_recovery_rate": 1.0
}
```

## Comparison

| Metric | Run A (naive) | Run B (redundancy) |
|---|---|---|
| outcome | success | incomplete |
| final_state | TERMINAL | CONFIRMATION |
| fst_step_reaching_terminal | 4 | None |
| slot_recovery_rate | 1.0 | 1.0 |
| erasure_rate_eps | 0.204 | 0.185 |
| H_sent_bits_per_word | 4.325 | 3.619 |
| I_est_bits_per_word | 3.442 | 2.949 |
| I_est_bits_total | 168.7 | 159.2 |
| truncations | 0 | 0 |
| slot words erased by noise | 4 | 7 |
