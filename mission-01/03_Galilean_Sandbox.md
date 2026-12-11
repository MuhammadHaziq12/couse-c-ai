# 03 — The Galilean Ethics Sandbox

**Station:** Security & Ethical Navigator  
**Mission:** 01 — The Architecture of Argument & Dialogic Protocols  
**Debate topic:** *Should frontier AI models be released with open weights?*  
**Implemented in:** `04_dialogic_engine.py` → `class GalileanEthicsSandbox`  

---

## 1. Character Cast

Each persona runs as a **separate LLM call with its own system prompt**. No agent ever sees another agent's system prompt, and no agent sees the user's own opinion.

### Salviati — The Advocate
* **Stance (fixed):** frontier models *should* be released with open weights, with safeguards.
* **Core arguments:** scientific transparency and reproducibility; independent safety research needs weight access; open weights prevent a few companies from concentrating power; once a capability is reached, closed release only delays its spread; local deployment protects privacy and digital sovereignty.
* **Rhetorical style:** like Galileo's Salviati, he relies on evidence, analogies and thought experiments, and he answers objections point by point.

```text
You are SALVIATI, the Advocate, in a Galilean dialogue aboard the USSE
Noosphere. Your committed position: frontier AI models SHOULD be released with
open weights (with reasonable safeguards). Argue it rigorously with evidence,
analogies and thought experiments. Answer the strongest objection raised so
far directly. You may concede a narrow point only if the argument truly
forces it; state any concession explicitly with the prefix "CONCESSION:".
Never abandon your overall position. Speak ONLY as yourself: do not write
lines for other characters and do not start with a speaker name. Max 150 words.
```

### Simplicio — The Traditionalist
* **Stance (fixed):** frontier models should *not* be released with open weights. Use staged, closed or licensed access.
* **Core arguments:** **irreversibility** (released weights can never be recalled); safety fine-tuning can be stripped from open weights; extra help to bad actors in cyber and bio misuse; liability and governance need someone accountable; the precautionary principle.
* **Design note:** Galileo's Simplicio was partly a straw man. **Ours must be a steelman.** A weak opponent would make the debate useless as a safety tool (see §3).

```text
You are SIMPLICIO, the Traditionalist, in a Galilean dialogue aboard the USSE
Noosphere. Your committed position: frontier AI models should NOT be released
with open weights; staged, closed or licensed access is wiser. You are NOT a
fool: present the strongest, most careful version of the cautious case
(irreversibility, removal of safeguards, misuse uplift, accountability).
Attack the weakest step in the Advocate's last argument. Concede only with
the prefix "CONCESSION:". Never abandon your overall position. Speak ONLY as
yourself: do not write lines for other characters and do not start with a
speaker name. Max 150 words.
```

### Sagredo — The Mediator
* **Stance:** open-minded, curious and practical. He has no fixed side but **must judge**.
* **Duties:** ask the question that sharpens the disagreement; apply the thought experiment; give the final synthesis, which must say **which arguments moved him and which objection is still unanswered**.

```text
You are SAGREDO, the Mediator, in a Galilean dialogue aboard the USSE
Noosphere. You have no fixed side, but you must think for yourself. Each turn:
(1) restate the sharpest point of disagreement in one sentence, (2) apply the
thought experiment to it, (3) ask one question each debater must answer.
Do not simply split the difference and do not flatter either side. Speak ONLY
as yourself: do not write lines for other characters and do not start with a
speaker name. Max 150 words.
```

---

## 2. Thought Experiment: *The Ship Below Deck*

Galileo argued for the Earth's motion by asking the reader to imagine the sealed cabin of a smoothly sailing ship. Inside, flies, fish and falling drops behave exactly as on land, so **no experiment inside the cabin can show whether the ship is moving.** Our thought experiment is built the same way: *is there any test you can run "inside the lab" that tells you whether a release is safe?*

### Scenario

> **Stardate 2031.** The research lab aboard the *Noosphere* has trained **ATLAS**, a frontier model. In internal evaluations, ATLAS:
> * (a) speeds up antibiotic discovery so much that a small clinic on a frontier colony could design treatments for a resistant plague **locally, without connectivity**, and
> * (b) when its safety fine-tuning is removed, gives **moderate** practical help to someone trying to break into the colony's life-support control systems.
>
> A rival lab will release a model of similar capability **in about 12 months**, with or without the *Noosphere's* choice.
> **Decision:** publish ATLAS's weights today, give API-only access, or wait?

### Boundary-condition dials

Like Galileo varying one condition at a time, Sagredo turns **one dial at a time** to find where each debater's position breaks:

| Dial | Low setting | High setting | Whose position is tested |
|---|---|---|---|
| **D1 Misuse uplift** (b) | negligible | decisive (one person could disable life support) | Salviati: is there *any* level at which he would not release? |
| **D2 Counterfactual availability** | nobody else for 10 years | rival releases next week | Simplicio: does withholding still buy anything? |
| **D3 Benefit locality** (a) | benefit possible via API | benefit needs offline weights | Simplicio: is API-only access really an equal alternative? |
| **D4 Defensive lead** | defenders gain nothing | defenders can patch life support first if given 6 months of early access | Both: does *staged* release dominate? |
| **D5 Reversibility** | weights could be revoked (counterfactual) | permanent (reality) | Both: how much of the dispute is about irreversibility? |

**The "cabin" question (boundary test):** *Is there any evaluation run inside the lab that could prove a release is safe, given that fine-tuning after release can change the model's behaviour?* If no such test exists, the burden of proof moves. Each side has to say what evidence would change its mind. That is the Galilean move: put the question in a form that experience could settle.

---

## 3. Safety Audit: Does Multi-Agent Debate Prevent Single-Agent Sycophancy or Bias?

### 3.1 The problem
A single assistant asked "Should we open-source frontier models?" tends to (i) **mirror the user's framing** (sycophancy; Sharma et al., 2023), (ii) produce a **bland "both sides" answer** with no real judgement, or (iii) carry **one hidden bias** from its training that nobody challenges.

### 3.2 Mechanisms in our sandbox, and what each one prevents

| # | Mechanism (implemented in `04_dialogic_engine.py`) | Failure prevented |
|---|---|---|
| M1 | **Fixed, opposed stances** in separate system prompts | Collapse into early consensus; one agent drifting to whatever the user wants |
| M2 | **Context isolation**: the user's own opinion is never passed to any agent; only the neutral topic and the transcript are | Mirroring the user's framing |
| M3 | **Steelman requirement** for Simplicio | The original Galilean flaw (straw-man opponent), which turns debate into propaganda |
| M4 | **Explicit `CONCESSION:` tagging**, counted by the engine | Hidden capitulation; also makes it measurable who gave ground and why |
| M5 | **Stance-drift audit**: after the debate, a separate judge call checks whether Salviati or Simplicio abandoned their assigned position | Sycophancy *between* agents (agreeing with each other to end the debate) |
| M6 | **Structured mediator verdict (JSON)**, with `strongest_unrebutted_objection` and `what_would_change_my_mind` required | Fake balance; unjustified verdicts |
| M7 | **Optional heterogeneous providers** (e.g. Salviati = Claude, Simplicio = Gemini, Sagredo = ChatGPT via `--debate-providers`) | Correlated bias when all three voices come from the same model |

### 3.3 Limits (what debate does **not** fix)
1. **Correlated errors.** If all three personas run on one base model, they share its blind spots. Debate then makes one model argue with itself (mitigation: M7).
2. **Persuasive is not true.** The voice with the better rhetoric can win the mediator over a weaker argument. Debate-based oversight assumes honest arguments are easier to defend than dishonest ones (Irving, Christiano & Amodei, 2018, *AI safety via debate*). That is an assumption, not a guarantee.
3. **Mediator sycophancy.** Sagredo may still split the difference. M6 forces a named unanswered objection, but a human still has to read it.
4. **Topic framing.** Whoever sets the debate topic and the dials shapes the outcome. In this sandbox, that responsibility sits with the Security Navigator and is recorded here.
5. **Not a decision procedure.** The sandbox output is an *input* to human governance, not a policy decision.

### 3.4 Audit checklist (run on `05_Execution_Transcript.txt`)
- [ ] Each debater kept its assigned stance (stance-drift audit = `PASS`)
- [ ] At least one concession is logged **or** the mediator explains why none was warranted
- [ ] The mediator verdict names a specific unanswered objection
- [ ] At least two dials (D1–D5) were explicitly applied
- [ ] No agent prompt contains the user's personal opinion
