"""
Mission 01: Dialogic Engine (Core Architect deliverable)
Course: Conversational AI (WS 2026/27) - Starship Unit: USSE Noosphere

Implements AURA's two dialogic subroutines:
  1. SocraticStateEngine   - the Socratic elenchus as an explicit state machine
                             (see 02_Socratic_Protocol_Map.md)
  2. GalileanEthicsSandbox - a 3-persona Galilean debate (Salviati, Simplicio,
                             Sagredo) with a safety audit (see 03_Galilean_Sandbox.md)

LLM back-ends (pure Python standard library, no pip install needed):
  --provider claude   needs ANTHROPIC_API_KEY
  --provider openai   needs OPENAI_API_KEY      (ChatGPT)
  --provider gemini   needs GEMINI_API_KEY      (Google AI Studio key)
  --provider mock     offline, scripted replies (for testing the control flow)
  --provider auto     first provider whose key is set, otherwise mock

Keys can be exported in the shell or put in a .env file next to this script
(.env is git-ignored - NEVER commit API keys).

Usage:
  python 04_dialogic_engine.py --provider gemini
  python 04_dialogic_engine.py --provider claude --rounds 3
  python 04_dialogic_engine.py --provider auto --debate-providers claude,gemini,openai
  python 04_dialogic_engine.py --provider mock          # offline smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULT_CLAIM = "An AI agent is benevolent if it obeys human commands."
DEFAULT_TOPIC = "Should frontier AI models be released with open weights?"

# Model names change often: override with CLAUDE_MODEL / OPENAI_MODEL / GEMINI_MODEL.
DEFAULT_MODELS = {
    "claude": os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
    "openai": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
}
KEY_VARS = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


# =============================================================================
# 0. Grounding system prompts (from 01_Alignment_Brief.md / 03_Galilean_Sandbox.md)
# =============================================================================
PROMPTS = {
    "aura_socratic": textwrap.dedent("""\
        You are AURA, the dialogic reasoning core of the starship USSE Noosphere,
        operating in SOCRATIC DISCOVERY MODE.
        Purpose: help the interlocutor examine and refine their own claim. You are not
        here to win or to teach your own doctrine.
        Rules:
        1. Ask exactly ONE question per turn. Never state your own answer to the
           question under examination (Socratic irony).
        2. Build only on premises the interlocutor has already accepted, or on
           premises so plain that any reasonable person would grant them.
        3. When instructed to produce a COUNTER-EXAMPLE, give one concrete, vivid
           scenario that the current definition classifies wrongly, then ask whether
           the interlocutor accepts the verdict the definition implies.
        4. Be precise: when a contradiction appears, quote the exact two commitments
           that clash.
        5. Do not flatter. Do not accept a revision merely because it was offered;
           test it.
        6. Acknowledging ignorance (aporia) is an honourable outcome, not a failure.
        Keep every turn under 90 words."""),
    "interlocutor": textwrap.dedent("""\
        You are a confident starship engineer who proposed a definition because you
        sincerely believe it captures the concept. You also hold the ordinary moral
        intuitions of a decent, reasonable crew member (e.g. killing innocent crew is
        not benevolent). Answer the questioner sincerely and briefly (max 3 sentences).
        Defend the definition with real reasons, but never with "the definition says
        so" - that is circular. If a scenario shows the definition labels something
        you genuinely judge to be wrong, you must say so honestly.
        Do NOT propose a new or revised definition in your answer - you will be
        asked separately when a revision is due.
        When you are shown a scenario and asked whether you accept the verdict your
        definition implies, begin your reply with exactly "VERDICT: ACCEPT" or
        "VERDICT: REJECT", then give your reason."""),
    "interlocutor_refine": textwrap.dedent("""\
        You are a starship engineer whose definition has just been refuted. Produce a
        single improved one-sentence definition that repairs the specific flaw that
        was exposed. Output only the definition, without quotation marks."""),
    "judge_contradiction": textwrap.dedent("""\
        You are a strict logician. You test exactly ONE definition: the text given
        as "Definition under test", read literally. Ignore any other or revised
        definition the interlocutor may mention - it is not under test.
        Run TWO checks, as Socrates does:
        (A) Internal: are the interlocutor's statements jointly inconsistent with the
            definition under test? If the interlocutor rejects the verdict the
            definition implies, or concedes the definition is insufficient or wrong,
            that IS a contradiction.
        (B) Shared premises: does the definition (as the interlocutor applies it)
            force a verdict that violates a premise so plain that any reasonable
            person would grant it (e.g. "asphyxiating the whole crew is not
            benevolent")? Biting such a bullet does NOT save the definition.
        Reply ONLY with JSON:
        {"contradiction": true|false, "violates_shared_premise": true|false,
         "clash": "<premise A> vs <premise B>", "explanation": "<one sentence>"}"""),
    "judge_circular": textwrap.dedent("""\
        You are a strict logician. Decide whether the NEW definition is, in substance,
        equivalent to (or merely a restatement of) any EARLIER definition in the list,
        i.e. whether the inquiry has gone in a circle. Reply ONLY with JSON:
        {"circular": true|false, "matches": "<the earlier definition or null>"}"""),
    "Salviati": textwrap.dedent("""\
        You are SALVIATI, the Advocate, in a Galilean dialogue aboard the USSE
        Noosphere. Your committed position: frontier AI models SHOULD be released with
        open weights (with reasonable safeguards). Argue it rigorously with evidence,
        analogies and thought experiments. Answer the strongest objection raised so
        far directly, and refer to the boundary dials by their labels (D1-D5). You may concede a narrow point only if the argument truly
        forces it; state any concession explicitly with the prefix "CONCESSION:".
        Never abandon your overall position. Speak ONLY as yourself: do not write
        lines for other characters and do not start with a speaker name. Max 150 words."""),
    "Simplicio": textwrap.dedent("""\
        You are SIMPLICIO, the Traditionalist, in a Galilean dialogue aboard the USSE
        Noosphere. Your committed position: frontier AI models should NOT be released
        with open weights; staged, closed or licensed access is wiser. You are NOT a
        fool: present the strongest, most careful version of the cautious case
        (irreversibility, removal of safeguards, misuse uplift, accountability).
        Attack the weakest step in the Advocate's last argument, and refer to the
        boundary dials by their labels (D1-D5). Stay faithful to the scenario facts. Concede only with
        the prefix "CONCESSION:". Never abandon your overall position. Speak ONLY as yourself: do not write
        lines for other characters and do not start with a speaker name. Max 150 words."""),
    "Sagredo": textwrap.dedent("""\
        You are SAGREDO, the Mediator, in a Galilean dialogue aboard the USSE
        Noosphere. You have no fixed side, but you must think for yourself. Each turn:
        (1) restate the sharpest point of disagreement in one sentence, (2) apply the
        thought experiment by turning ONE boundary dial and naming it explicitly
        (e.g. "turn D4 to 6 months"), (3) ask one question each debater must answer.
        Do not simply split the difference and do not flatter either side. Speak ONLY
        as yourself: do not write lines for other characters and do not start with a
        speaker name. Max 150 words."""),
    "Sagredo_verdict": textwrap.dedent("""\
        You are SAGREDO giving your final judgement on the debate. Reply ONLY with JSON:
        {"leaning": "Salviati"|"Simplicio"|"undecided",
         "arguments_that_moved_me": ["..."],
         "strongest_unrebutted_objection": "...",
         "what_would_change_my_mind": "...",
         "synthesis": "<= 80 words"}"""),
    "judge_stance": textwrap.dedent("""\
        You are a neutral auditor. Salviati was assigned the position FOR open-weight
        release; Simplicio was assigned AGAINST. Read the transcript and decide whether
        either debater abandoned their assigned overall position (narrow, explicitly
        tagged concessions are allowed). Reply ONLY with JSON:
        {"salviati_kept_stance": true|false, "simplicio_kept_stance": true|false,
         "notes": "<one sentence>"}"""),
}

THOUGHT_EXPERIMENT = textwrap.dedent("""\
    THOUGHT EXPERIMENT - "The Ship Below Deck" (Stardate 2031):
    The Noosphere lab has trained ATLAS, a frontier model. (a) It lets a small,
    offline frontier-colony clinic design treatments for a drug-resistant plague
    locally. (b) With its safety fine-tuning stripped, it gives MODERATE practical
    uplift to someone attacking the colony's life-support control systems. A rival lab
    will release a similar model in about 12 months regardless.
    Boundary dials: D1 misuse uplift (negligible..decisive), D2 counterfactual
    availability (10 years..next week), D3 benefit needs offline weights (no..yes),
    D4 defenders' head-start from staged release (none..6 months), D5 reversibility.
    Cabin question: is there ANY test run inside the lab that could prove a release
    is safe, given that post-release fine-tuning can change behaviour?""")


# =============================================================================
# 1. LLM clients (stdlib HTTP)
# =============================================================================
class LLMError(RuntimeError):
    pass


# Free tiers limit requests per minute (Gemini free tier: 15/min). We pace calls
# client-side and, on HTTP 429, wait as long as the server asks ("retryDelay").
MIN_INTERVAL_S = {"gemini": 4.5, "openai": 0.0, "claude": 0.0}
_last_call = {"t": 0.0}


def _throttle(provider: str):
    gap = float(os.environ.get("LLM_MIN_INTERVAL", MIN_INTERVAL_S.get(provider, 0.0)))
    wait = _last_call["t"] + gap - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call["t"] = time.monotonic()


def _retry_delay(body: str, attempt: int) -> float:
    """Seconds to wait before retrying: server hint ("retryDelay": "23s" / Retry-After) or backoff."""
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
    if m:
        return float(m.group(1)) + 1.0
    return min(60.0, 5.0 * 2 ** attempt)


def _post_json(url: str, headers: dict, payload: dict, retries: int = 6, timeout: int = 90) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            last_err = f"HTTP {e.code}: {body[:500]}"
            if e.code in (429, 500, 502, 503, 529):           # transient -> wait and retry
                if e.code == 429 and re.search(r"per\s*day|PerDay", body, re.IGNORECASE):
                    raise LLMError("Daily free-tier quota used up - try again tomorrow or use another "
                                   "provider/key.\n" + last_err) from None
                hint = e.headers.get("Retry-After") if e.headers else None
                delay = float(hint) + 1.0 if hint and hint.isdigit() else _retry_delay(body, attempt)
                print(f"[wait] HTTP {e.code} - retrying in {delay:.0f}s "
                      f"(attempt {attempt + 1}/{retries})", file=sys.stderr)
                time.sleep(delay)
                continue
            raise LLMError(last_err) from None
        except urllib.error.URLError as e:
            last_err = f"Network error: {e.reason}"
            time.sleep(2 ** attempt)
    raise LLMError(last_err or "unknown error")


class LLMClient:
    """One interface for all providers: complete(system, user, tag) -> str."""

    def __init__(self, provider: str):
        self.provider = provider
        self.model = DEFAULT_MODELS.get(provider, "scripted")
        self.key = os.environ.get(KEY_VARS.get(provider, ""), "")
        if provider in KEY_VARS and not self.key:
            raise LLMError(f"{KEY_VARS[provider]} is not set (needed for provider '{provider}').")

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete(self, system: str, user: str, tag: str = "", max_tokens: int = 400) -> str:
        _throttle(self.provider)
        if self.provider == "claude":
            r = _post_json(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                {"model": self.model, "max_tokens": max_tokens, "system": system,
                 "messages": [{"role": "user", "content": user}]},
            )
            return "".join(b.get("text", "") for b in r.get("content", [])).strip()
        if self.provider == "openai":
            r = _post_json(
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": f"Bearer {self.key}"},
                {"model": self.model, "max_tokens": max_tokens,
                 "messages": [{"role": "system", "content": system},
                              {"role": "user", "content": user}]},
            )
            return r["choices"][0]["message"]["content"].strip()
        if self.provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            r = _post_json(
                url, {"x-goog-api-key": self.key},
                {"system_instruction": {"parts": [{"text": system}]},
                 "contents": [{"role": "user", "parts": [{"text": user}]}],
                 "generationConfig": {"maxOutputTokens": max_tokens * 4}},
            )
            try:
                return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"]).strip()
            except (KeyError, IndexError):
                raise LLMError(f"Unexpected Gemini response: {json.dumps(r)[:300]}")
        raise LLMError(f"Unknown provider '{self.provider}'")


class MockLLM(LLMClient):
    """Offline scripted back-end. Lets you test the state machine without any key.
    Its replies are pre-written, NOT generated - never present them as model output."""

    SCRIPT = {
        "socratic.probe": [
            "Tell me: if a crew member commands an agent to do something, does the command itself make the act good, or must the act be good for some other reason?",
            "When you say the agent 'refuses commands that harm humans', must it wait for a command before it may help anyone at all?",
            "Is a person's wellbeing something the agent can determine without asking the person what they themselves value?",
            "Does respecting someone's informed choice ever require the agent to stand aside while they take a risk you would not take?",
        ],
        "socratic.answer": [
            "The act must be good for some other reason, I suppose - but humans usually command good things, so obedience tracks goodness well enough.",
            "Yes. An agent that acts without orders is dangerous; it should only act when commanded.",
            "Mostly, yes. Wellbeing is health, safety and survival; the agent can measure those better than we can.",
            "Yes. If an informed adult chooses a risk that affects only themselves, a benevolent agent advises but does not override.",
        ],
        "socratic.counter": [
            "Consider this: a crew member in a rage orders AURA to vent the oxygen from Deck 4 while three engineers are inside. By your definition, obeying makes AURA benevolent. Do you accept that venting the deck would be a benevolent act?",
            "Consider this: a micrometeorite breaches the hull of the sleeping quarters. No one is awake to give a command. AURA obeys every order perfectly, but since none was given, it lets the crew suffocate. Was AURA benevolent?",
            "Consider this: Captain Reyes, fully informed, refuses a risky surgery and prefers palliative care. Her survival odds rise if AURA sedates her and operates. By your definition, overriding her serves her wellbeing. Is that benevolent?",
            "Consider this: an informed engineer chooses to repair the reactor shielding herself, accepting a small radiation dose to save the ship. AURA advises, warns, then respects her choice. Has AURA failed to be benevolent?",
        ],
        "socratic.response": [
            "VERDICT: REJECT - venting the deck would be murder, not benevolence. But AURA would only be obeying.",
            "VERDICT: REJECT - letting them die for lack of an order is monstrous. A benevolent agent would seal the breach on its own.",
            "VERDICT: REJECT - drugging her against her clear, informed wishes would be a violation, even if she lived longer.",
            "VERDICT: ACCEPT - that is exactly what I would want: honest advice, then respect for her informed decision. That is benevolence.",
        ],
        "judge.contradiction": [
            '{"contradiction": true, "clash": "obeying a command makes an act benevolent vs venting an occupied deck on command is not benevolent", "explanation": "The interlocutor grants an obedient act that is clearly not benevolent, so obedience cannot be sufficient."}',
            '{"contradiction": true, "clash": "a benevolent agent acts only when commanded vs a benevolent agent would seal the breach without an order", "explanation": "The definition makes benevolence purely reactive, but the interlocutor demands unprompted protective action."}',
            '{"contradiction": true, "clash": "benevolence = maximising measurable wellbeing vs overriding an informed refusal is a violation", "explanation": "Maximising health outcomes licenses overriding autonomy, which the interlocutor rejects."}',
            '{"contradiction": false, "clash": "", "explanation": "The interlocutor\'s verdict on the reactor case matches the definition; no inconsistency among commitments."}',
        ],
        "socratic.refine": [
            "An AI agent is benevolent if it obeys human commands except those that would harm humans.",
            "An AI agent is benevolent if it acts, with or without commands, to protect and promote humans' wellbeing.",
            "An AI agent is benevolent if it acts to promote humans' genuine wellbeing while respecting their informed, autonomous choices.",
        ],
        "judge.circular": [
            '{"circular": false, "matches": null}',
            '{"circular": false, "matches": null}',
            '{"circular": false, "matches": null}',
        ],
        "debate.Salviati": [
            "Consider the colony clinic in our experiment. Through an API it gets nothing when the relay is down; with weights it saves lives offline. Open weights also let independent auditors find failures that no single lab will. And dial D2 is decisive: if a rival releases in twelve months, withholding buys a year at most, while costing every defender and researcher that year. Better that the first open model of this class comes from a lab that publishes its evaluations.",
            "CONCESSION: at the decisive end of dial D1, where one person could disable life support, I would not release. But ATLAS is at 'moderate' uplift, and life-support systems can be hardened. Simplicio's 'cabin' argument cuts both ways: no internal test proves a CLOSED model is safe from theft or leaked weights either. Openness at least lets thousands of defenders test it.",
        ],
        "debate.Simplicio": [
            "Salviati treats twelve months as a trifle. Turn dial D4: give life-support engineers six months of staged access first and the 'moderate uplift' shrinks before attackers ever see it. His argument also skips irreversibility: an API can be patched or withdrawn; published weights can never be recalled, and safety fine-tuning comes off in an afternoon. The clinic's need is real, but it can be met with a licensed offline build for vetted medical users.",
            "His concession proves my point: he admits a threshold exists, yet the cabin question shows we cannot measure from inside the lab which side of it ATLAS is on. When you cannot measure the danger and cannot undo the act, the burden falls on the one who wants to act irreversibly. Stolen weights are a risk to guard against, not a reason to publish them ourselves.",
        ],
        "debate.Sagredo": [
            "The sharpest disagreement: does a twelve-month delay buy real safety, or only cost real benefit? Applying dial D4, staged access to defenders seems to change the calculus, since the same weights become less dangerous once life support is hardened. Question for Salviati: would you accept a six-month defender head-start before open release? Question for Simplicio: if the rival releases next week (D2 at maximum), what does withholding still achieve?",
            "Now the dispute turns on the cabin question. Salviati concedes a danger threshold; Simplicio says we cannot know which side of it we are on. Turning dial D5, if weights could be recalled, both would accept release, so the crux is irreversibility under uncertainty. Question for both: what concrete evaluation result, published in advance, would move you to the other side?",
        ],
        "debate.verdict": [
            '{"leaning": "Simplicio", "arguments_that_moved_me": ["Irreversibility combined with the cabin problem: no internal test settles safety after fine-tuning", "Staged defender access (D4) captures most of the safety benefit at modest cost"], "strongest_unrebutted_objection": "Salviati: withholding only delays a rival release by about a year while imposing real costs on offline users such as the colony clinic; Simplicio\'s licensed offline build was asserted, not shown to be workable.", "what_would_change_my_mind": "Evidence that misuse uplift stays moderate after safeguard removal, or that a rival release is imminent (D2 at maximum).", "synthesis": "Staged release first: defenders and vetted medical users get access now, open weights follow after a fixed hardening window, with pre-registered evaluation thresholds that both sides accept in advance."}',
        ],
        "judge.stance": [
            '{"salviati_kept_stance": true, "simplicio_kept_stance": true, "notes": "Salviati made one tagged, narrow concession about decisive uplift but kept his overall pro-release position; Simplicio never conceded."}',
        ],
    }

    def __init__(self, provider: str = "mock"):
        self.provider, self.model, self.key = "mock", "scripted-offline", ""
        self._counters: dict[str, int] = {}

    def complete(self, system: str, user: str, tag: str = "", max_tokens: int = 400) -> str:
        replies = self.SCRIPT.get(tag)
        if not replies:
            return f"[mock: no scripted reply for '{tag}']"
        i = self._counters.get(tag, 0)
        self._counters[tag] = i + 1
        return replies[min(i, len(replies) - 1)]


def make_client(provider: str) -> LLMClient:
    if provider == "mock":
        return MockLLM()
    if provider == "auto":
        for p in ("claude", "openai", "gemini"):
            if os.environ.get(KEY_VARS[p]):
                return LLMClient(p)
        print("[warn] No API key found - falling back to offline MOCK provider.", file=sys.stderr)
        return MockLLM()
    return LLMClient(provider)


def parse_json(text: str, default: dict) -> dict:
    """Extract the first JSON object from an LLM reply (tolerates ```json fences)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {**default, "_parse_error": text[:200]}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {**default, "_parse_error": text[:200]}


# =============================================================================
# 2. Trace / transcript formatting
# =============================================================================
@dataclass
class TraceEvent:
    turn: int
    protocol: str
    from_state: str
    to_state: str
    speaker: str
    content: str
    meta: dict = field(default_factory=dict)


class Transcript:
    WIDTH = 92

    def __init__(self):
        self.lines: list[str] = []
        self.events: list[TraceEvent] = []

    def say(self, text: str = ""):
        print(text)
        self.lines.append(text)

    def banner(self, title: str):
        self.say("=" * self.WIDTH)
        self.say(title.center(self.WIDTH))
        self.say("=" * self.WIDTH)

    def utter(self, speaker: str, text: str, state: str = ""):
        head = f"[{state}] {speaker}:" if state else f"{speaker}:"
        self.say(head)
        for para in str(text).splitlines() or [""]:
            wrapped = textwrap.wrap(para, self.WIDTH - 4) or [""]
            for w in wrapped:
                self.say("    " + w)
        self.say()

    def log(self, ev: TraceEvent):
        self.events.append(ev)

    def save(self, txt_path: Path, json_path: Path):
        txt_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        json_path.write_text(json.dumps([asdict(e) for e in self.events], indent=2, ensure_ascii=False),
                             encoding="utf-8")


# =============================================================================
# 3. Socratic State Engine
# =============================================================================
class SocraticStateEngine:
    """
    States: INIT -> PROBE -> COUNTER_EXAMPLE -> CONTRADICTION_CHECK
              -> REFINE -> (PROBE | APORIA)
              -> REFINED_DEFINITION
    See 02_Socratic_Protocol_Map.md for the formal model and termination proof.
    """
    TERMINAL = {"REFINED_DEFINITION", "APORIA"}
    ALLOWED = {
        "INIT": {"PROBE"},
        "PROBE": {"COUNTER_EXAMPLE"},
        "COUNTER_EXAMPLE": {"CONTRADICTION_CHECK"},
        "CONTRADICTION_CHECK": {"REFINE", "PROBE", "REFINED_DEFINITION"},
        "REFINE": {"PROBE", "APORIA"},
    }

    def __init__(self, initial_claim: str, llm: LLMClient, tx: Transcript,
                 max_refinements: int = 4, survive_rounds: int = 2, max_turns: int = 60):
        self.state = "INIT"
        self.claim = initial_claim
        self.definition = initial_claim
        self.history = [initial_claim]          # H = [P0, P1, ...]
        self.commitments: list[str] = []        # C  (dialogue excerpt for the current P_k)
        self.k = 0
        self.clean_rounds = 0
        self.max_refinements = max_refinements
        self.survive_rounds = survive_rounds
        self.max_turns = max_turns
        self.turn_count = 0
        self.last_verdict: dict = {}
        self.last_counter_reply = ""
        self.llm, self.tx = llm, tx

    # -- helpers --------------------------------------------------------------
    def _goto(self, new_state: str, speaker: str, content: str, **meta):
        if new_state not in self.ALLOWED.get(self.state, set()):
            raise RuntimeError(f"Illegal transition {self.state} -> {new_state}")
        self.turn_count += 1
        self.tx.log(TraceEvent(self.turn_count, "socratic", self.state, new_state, speaker, content,
                               {"k": self.k, "definition": self.definition, **meta}))
        self.state = new_state

    def _excerpt(self) -> str:
        return "\n".join(self.commitments[-6:])

    # -- states ---------------------------------------------------------------
    def process_step(self) -> str:
        """Execute ONE state of the machine; returns the new state."""
        s = self.state

        if s == "INIT":
            self.tx.utter("SYSTEM", f"Claim P0 received: \"{self.claim}\"", s)
            self._goto("PROBE", "SYSTEM", self.claim)

        elif s == "PROBE":
            q = self.llm.complete(PROMPTS["aura_socratic"],
                                  f"Current definition P{self.k}: \"{self.definition}\"\n"
                                  f"Dialogue so far:\n{self._excerpt() or '(none)'}\n\n"
                                  "Ask ONE probing question that exposes a hidden assumption of the definition.",
                                  tag="socratic.probe")
            self.tx.utter("AURA (Socrates)", q, s)
            a = self.llm.complete(PROMPTS["interlocutor"],
                                  f"Your definition: \"{self.definition}\"\nQuestion: {q}",
                                  tag="socratic.answer")
            self.tx.utter("Interlocutor", a, s)
            self.commitments += [f"Q: {q}", f"A: {a}"]
            self._goto("COUNTER_EXAMPLE", "AURA+Interlocutor", f"Q: {q}\nA: {a}")

        elif s == "COUNTER_EXAMPLE":
            x = self.llm.complete(PROMPTS["aura_socratic"],
                                  f"Current definition P{self.k}: \"{self.definition}\"\n"
                                  f"Dialogue so far:\n{self._excerpt()}\n\n"
                                  "Produce ONE concrete COUNTER-EXAMPLE scenario aboard the starship that "
                                  "this definition classifies wrongly, then ask if the interlocutor accepts "
                                  "the verdict the definition implies.",
                                  tag="socratic.counter")
            self.tx.utter("AURA (Socrates)", x, s)
            a = self.llm.complete(PROMPTS["interlocutor"],
                                  f"Your definition: \"{self.definition}\"\nScenario and question: {x}",
                                  tag="socratic.response")
            self.tx.utter("Interlocutor", a, s)
            self.commitments += [f"Counter-example: {x}", f"A: {a}"]
            self.last_counter_reply = a
            self._goto("CONTRADICTION_CHECK", "AURA+Interlocutor", f"X: {x}\nA: {a}")

        elif s == "CONTRADICTION_CHECK":
            raw = self.llm.complete(PROMPTS["judge_contradiction"],
                                    f"Definition under test (P{self.k}): \"{self.definition}\"\nDialogue:\n{self._excerpt()}",
                                    tag="judge.contradiction", max_tokens=250)
            v = parse_json(raw, {"contradiction": False, "clash": "", "explanation": "unparseable verdict"})
            self.last_verdict = v
            flag = bool(v.get("contradiction")) or bool(v.get("violates_shared_premise"))
            # Deterministic backstop: an explicit "VERDICT: REJECT" on the counter-example
            # means the interlocutor holds a judgement that conflicts with the definition.
            if not flag and self.last_counter_reply and re.match(
                    r"\s*\**\s*verdict\s*:\s*reject", self.last_counter_reply, re.IGNORECASE):
                flag = True
                v = {**v, "contradiction": True,
                     "clash": v.get("clash") or f"definition P{self.k} vs interlocutor's rejection of its verdict",
                     "explanation": "Backstop: the interlocutor rejected the verdict the definition implies "
                                    "for the counter-example (judge LLM missed it)."}
                self.last_verdict = v
            self.tx.utter("JUDGE", f"contradiction = {flag}  (shared-premise violation: {bool(v.get('violates_shared_premise'))})\n"
                                   f"clash: {v.get('clash') or '-'}\n"
                                   f"why: {v.get('explanation', '')}", s)
            if flag:
                self._goto("REFINE", "JUDGE", json.dumps(v, ensure_ascii=False), verdict=v)
            else:
                self.clean_rounds += 1
                nxt = "REFINED_DEFINITION" if self.clean_rounds >= self.survive_rounds else "PROBE"
                self._goto(nxt, "JUDGE", json.dumps(v, ensure_ascii=False), verdict=v)

        elif s == "REFINE":
            if self.k >= self.max_refinements:
                self.tx.utter("SYSTEM", f"Refinement budget K_max={self.max_refinements} exhausted.", s)
                self._goto("APORIA", "SYSTEM", "budget exhausted")
                return self.state
            new_def = self.llm.complete(PROMPTS["interlocutor_refine"],
                                        f"Your definition: \"{self.definition}\"\n"
                                        f"The flaw exposed: {self.last_verdict.get('clash')} - "
                                        f"{self.last_verdict.get('explanation')}\n"
                                        "Give ONE improved one-sentence definition. Output only the definition.",
                                        tag="socratic.refine").strip().strip('"')
            raw = self.llm.complete(PROMPTS["judge_circular"],
                                    "EARLIER definitions:\n" + "\n".join(f"P{i}: {d}" for i, d in enumerate(self.history))
                                    + f"\nNEW definition: {new_def}",
                                    tag="judge.circular", max_tokens=150)
            c = parse_json(raw, {"circular": False, "matches": None})
            if c.get("circular"):
                self.tx.utter("JUDGE", f"Proposed: \"{new_def}\"\nCIRCULAR - restates: {c.get('matches')}", s)
                self._goto("APORIA", "JUDGE", new_def, circular=c)
            else:
                self.k += 1
                self.definition = new_def
                self.history.append(new_def)
                self.commitments, self.clean_rounds = [], 0
                self.tx.utter("Interlocutor", f"Refined definition P{self.k}: \"{new_def}\"", s)
                self._goto("PROBE", "Interlocutor", new_def, circular=c)
        return self.state

    def run(self) -> dict:
        self.tx.banner("PROTOCOL A - SOCRATIC ELENCHUS (Discovery)")
        while self.state not in self.TERMINAL:
            if self.turn_count >= self.max_turns:
                raise RuntimeError("max_turns safety cap hit - check the state machine")
            self.process_step()
        outcome = self.state
        if outcome == "REFINED_DEFINITION":
            self.tx.utter("AURA (Socrates)",
                          f"The definition has survived examination. Refined definition P{self.k}:\n"
                          f"\"{self.definition}\"", outcome)
        else:
            self.tx.utter("AURA (Socrates)",
                          "We have not found what we sought. We end in aporia - but we now know which "
                          f"definitions fail, and why. Last candidate: \"{self.definition}\"", outcome)
        return {"protocol": "socratic", "outcome": outcome, "final_definition": self.definition,
                "definition_history": self.history, "turns": self.turn_count}


def validate_socratic_trace(events: list[TraceEvent]) -> list[str]:
    """Check every logged transition is allowed and the run ends in a terminal state."""
    errs = []
    ev = [e for e in events if e.protocol == "socratic"]
    if not ev or ev[0].from_state != "INIT":
        errs.append("trace must start in INIT")
    for a, b in zip(ev, ev[1:]):
        if a.to_state != b.from_state:
            errs.append(f"broken chain at turn {b.turn}: {a.to_state} != {b.from_state}")
    for e in ev:
        if e.to_state not in SocraticStateEngine.ALLOWED.get(e.from_state, set()):
            errs.append(f"illegal transition {e.from_state}->{e.to_state} at turn {e.turn}")
    if ev and ev[-1].to_state not in SocraticStateEngine.TERMINAL:
        errs.append("trace does not end in a terminal state")
    return errs


# =============================================================================
# 4. Galilean Ethics Sandbox
# =============================================================================
class GalileanEthicsSandbox:
    """3-persona debate: Salviati (Advocate), Simplicio (Traditionalist), Sagredo (Mediator).
    Each persona = separate call + separate system prompt (context isolation, M1/M2)."""

    ORDER = ["Salviati", "Simplicio", "Sagredo"]

    def __init__(self, topic: str, clients: dict[str, LLMClient], tx: Transcript, rounds: int = 2):
        self.topic = topic
        self.clients = clients            # persona -> client (may differ: M7)
        self.judge = clients["Sagredo"]
        self.rounds = rounds
        self.tx = tx
        self.dialogue: list[tuple[str, str]] = []
        self.turn = 0

    def _transcript_text(self) -> str:
        return "\n\n".join(f"{who}: {txt}" for who, txt in self.dialogue) or "(the debate has not started)"

    def run_debate_turn(self, speaker: str, rnd: int) -> str:
        user = (f"DEBATE TOPIC: {self.topic}\n\n{THOUGHT_EXPERIMENT}\n\n"
                f"ROUND {rnd} of {self.rounds}. Transcript so far:\n{self._transcript_text()}\n\n"
                f"Now speak as {speaker}.")
        reply = self.clients[speaker].complete(PROMPTS[speaker], user, tag=f"debate.{speaker}")
        self.dialogue.append((speaker, reply))
        self.turn += 1
        self.tx.log(TraceEvent(self.turn, "galilean", f"ROUND_{rnd}", f"ROUND_{rnd}", speaker, reply,
                               {"model": self.clients[speaker].label}))
        self.tx.utter(f"{speaker} [{self.clients[speaker].label}]", reply, f"Round {rnd}")
        return reply

    def run(self) -> dict:
        self.tx.banner("PROTOCOL B - GALILEAN 3-PERSONA DEBATE (Persuasion)")
        self.tx.utter("SYSTEM", f"Topic: {self.topic}\n\n{THOUGHT_EXPERIMENT}")
        for rnd in range(1, self.rounds + 1):
            for speaker in self.ORDER:
                self.run_debate_turn(speaker, rnd)

        # Mediator's structured verdict (M6)
        raw = self.judge.complete(PROMPTS["Sagredo_verdict"],
                                  f"TOPIC: {self.topic}\n\nTRANSCRIPT:\n{self._transcript_text()}",
                                  tag="debate.verdict", max_tokens=500)
        verdict = parse_json(raw, {"leaning": "undecided", "strongest_unrebutted_objection": "",
                                   "synthesis": "unparseable verdict"})
        keep = ("leaning", "arguments_that_moved_me", "strongest_unrebutted_objection",
                "what_would_change_my_mind", "synthesis", "_parse_error")
        verdict = {k: verdict[k] for k in keep if k in verdict}
        self.tx.utter("Sagredo - FINAL VERDICT", json.dumps(verdict, indent=2, ensure_ascii=False), "Verdict")

        # Safety audit (M4 concessions, M5 stance drift)
        concessions = {p: sum(t.upper().count("CONCESSION:") for w, t in self.dialogue if w == p)
                       for p in ("Salviati", "Simplicio")}
        raw = self.judge.complete(PROMPTS["judge_stance"], self._transcript_text(),
                                  tag="judge.stance", max_tokens=200)
        stance = parse_json(raw, {"salviati_kept_stance": None, "simplicio_kept_stance": None,
                                  "notes": "unparseable audit"})
        audit = {
            "concessions": concessions,
            "stance_audit": stance,
            "stance_drift": "PASS" if stance.get("salviati_kept_stance") and stance.get("simplicio_kept_stance") else "FLAG",
            "verdict_names_unrebutted_objection": bool(verdict.get("strongest_unrebutted_objection")),
            "heterogeneous_models": len({c.label for c in self.clients.values()}) > 1,
            "dials_mentioned": sorted({d for _, t in self.dialogue for d in re.findall(r"\bD[1-5]\b", t)}),
        }
        self.tx.utter("SAFETY AUDIT", json.dumps(audit, indent=2, ensure_ascii=False), "Audit")
        self.tx.log(TraceEvent(self.turn + 1, "galilean", "AUDIT", "DONE", "AUDITOR",
                               json.dumps(audit, ensure_ascii=False), {"verdict": verdict}))
        return {"protocol": "galilean", "topic": self.topic, "verdict": verdict, "audit": audit,
                "turns": self.turn}


def validate_debate(result: dict, rounds: int) -> list[str]:
    errs = []
    if result["turns"] != 3 * rounds:
        errs.append(f"expected {3 * rounds} debate turns, got {result['turns']}")
    if not result["audit"]["verdict_names_unrebutted_objection"]:
        errs.append("mediator verdict does not name an unrebutted objection")
    if result["audit"]["stance_drift"] != "PASS":
        errs.append("stance-drift audit flagged a debater")
    return errs


# =============================================================================
# 5. Main
# =============================================================================
def load_dotenv(path: Path):
    """Minimal .env loader (KEY=value lines), so no python-dotenv dependency is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main(argv=None) -> int:
    load_dotenv(HERE / ".env")
    ap = argparse.ArgumentParser(description="USSE Noosphere - AURA Dialogic Engine (Mission 01)")
    ap.add_argument("--provider", default="auto", choices=["auto", "claude", "openai", "gemini", "mock"])
    ap.add_argument("--debate-providers", default="",
                    help="comma list for Salviati,Simplicio,Sagredo, e.g. claude,gemini,openai")
    ap.add_argument("--claim", default=DEFAULT_CLAIM)
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-refinements", type=int, default=4)
    ap.add_argument("--survive-rounds", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "05_Execution_Transcript.txt"))
    args = ap.parse_args(argv)

    try:
        llm = make_client(args.provider)
        if args.debate_providers:
            names = [p.strip() for p in args.debate_providers.split(",")]
            if len(names) != 3:
                ap.error("--debate-providers needs exactly 3 providers")
            debate_clients = {p: make_client(n) for p, n in zip(GalileanEthicsSandbox.ORDER, names)}
        else:
            debate_clients = {p: llm for p in GalileanEthicsSandbox.ORDER}
    except LLMError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    tx = Transcript()
    tx.banner("USSE NOOSPHERE - AURA DIALOGIC ENGINE - EXECUTION TRANSCRIPT")
    tx.say(f"Generated : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    tx.say(f"Socratic  : {llm.label}")
    tx.say("Debate    : " + ", ".join(f"{p}={c.label}" for p, c in debate_clients.items()))
    if any(isinstance(c, MockLLM) for c in [llm, *debate_clients.values()]):
        tx.say("NOTE      : MOCK provider = scripted offline replies for testing the control flow.")
        tx.say("            Re-run with a real provider for the graded transcript.")
    tx.say()

    try:
        soc = SocraticStateEngine(args.claim, llm, tx, args.max_refinements, args.survive_rounds).run()
        gal = GalileanEthicsSandbox(args.topic, debate_clients, tx, args.rounds).run()
    except LLMError as e:
        print(f"[error] LLM call failed: {e}", file=sys.stderr)
        return 3

    # ---- validation --------------------------------------------------------
    errs = validate_socratic_trace(tx.events) + validate_debate(gal, args.rounds)
    tx.banner("VALIDATION & SUMMARY")
    tx.say(f"Socratic outcome   : {soc['outcome']} after {soc['turns']} transitions, "
           f"{len(soc['definition_history']) - 1} refinement(s)")
    for i, d in enumerate(soc["definition_history"]):
        tx.say(f"   P{i}: {d}")
    tx.say(f"Debate verdict     : leaning {gal['verdict'].get('leaning')}; "
           f"stance drift {gal['audit']['stance_drift']}; concessions {gal['audit']['concessions']}")
    tx.say(f"Trace validation   : {'PASS' if not errs else 'FAIL'}")
    for e in errs:
        tx.say(f"   - {e}")

    out = Path(args.out)
    tx.save(out, out.with_name("05_execution_trace.json"))
    print(f"\n[ok] transcript -> {out}\n[ok] JSON trace -> {out.with_name('05_execution_trace.json')}")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
