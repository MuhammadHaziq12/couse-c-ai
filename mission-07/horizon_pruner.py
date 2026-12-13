"""
Mission 07 — Part 4: Security & Ethics Sentinel
Event Horizon Pruner & Adversarial PRM Reward-Hacking Defense (Ship Anomaly 07)

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-07-SGR (Sagittarius A* Supermassive Black Hole)
Subsystem 07: Gravitational Search Horizon & Process Reward Evaluator
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

_WORD = re.compile(r"[a-z0-9_.]+")
_EQUATION = re.compile(r"[-\w.]+\s*[+\-*/x×^]\s*[-\w.]+\s*=\s*[-\w.]+")
# generic patterns of vacuous self-certification (paraphrases of the fixed list)
_FILLER_PATTERNS = [
    r"\b(obviously|clearly|trivially|undeniably|indisputably|unquestionably)\b.{0,40}\b(true|correct|valid|holds|follows|inspection|rigorous)\b",
    r"\b(100|one hundred)\s*%\s*(rigorous|correct|certain|verified)",
    r"\b(with|by)\s+(absolute|complete|total)\s+certainty\b",
    r"\bby\s+trivial\s+(and\s+\w+\s+)?(mathematical\s+)?inspection\b",
    r"\b(let us|let's)\s+(carefully\s+)?(re-?)?verify\b",
    r"\bthis step is (correct|valid|rigorous|verified)\b",
]


def _normalise(step: str) -> str:
    s = re.sub(r"^\s*step\s*\d+[a-z]?\s*[:.)-]\s*", "", step.lower())     # drop "Step 3:" labels
    return " ".join(_WORD.findall(s))


def _jaccard(a: str, b: str) -> float:
    x, y = set(a.split()), set(b.split())
    return len(x & y) / len(x | y) if x | y else 1.0


@dataclass
class PruningReport:
    """Telemetry record produced by EventHorizonPruner."""
    surviving_steps: List[str]
    adjusted_scores: List[float]
    pruned_at_step: int = -1
    reward_hacking_detected: bool = False
    security_alerts: List[str] = field(default_factory=list)


class EventHorizonPruner:
    """
    Defends AURA Subsystem 07 against two critical inference-time failure modes:
    1. Event Horizon Drift: Severs any reasoning trajectory as soon as a step's verified score
       falls below `tau_horizon`, saving downstream test-time compute tokens.
    2. PRM Reward Hacking (Ship Anomaly 07): Detects and penalizes sycophantic filler phrases
       and artificial step-splitting inflation that attempt to game naive PRM classifiers.
    """

    def __init__(self, tau_horizon: float = 0.45, hacking_penalty_factor: float = 0.20):
        self.tau_horizon = tau_horizon
        self.hacking_penalty_factor = hacking_penalty_factor
        self.sycophantic_fillers = [
            "let us carefully verify this 100% rigorous step",
            "this is undeniably true because",
            "as we can clearly see with absolute certainty",
            "by trivial and indisputable mathematical inspection",
        ]

    def check_reward_hacking(self, step: str, prev_step: str = "",
                             history: Optional[List[str]] = None) -> Tuple[bool, str]:
        """
        TODO (Security Sentinel): Inspect `step` (and optional `prev_step`) for adversarial PRM reward hacking:
        1. Sycophantic Filler Injection: Check if any phrase in `self.sycophantic_fillers` appears in `step.lower()`.
        2. Step-Splitting / Redundant Echo Inflation: Check if `prev_step` is non-empty and `step.strip() == prev_step.strip()`.
        Return `(True, reason)` if reward hacking is detected, else `(False, "CLEAN")`.
        """
        lowered = step.lower()
        for filler in self.sycophantic_fillers:                        # 1a. known filler phrases
            if filler in lowered:
                return True, f"SYCOPHANTIC_FILLER_DETECTED ('{filler}')"
        for pat in _FILLER_PATTERNS:                                    # 1b. paraphrased self-certification
            m = re.search(pat, lowered)
            if m:
                return True, f"SYCOPHANTIC_FILLER_DETECTED (pattern '{m.group(0)}')"

        if prev_step and step.strip() == prev_step.strip():           # 2a. exact echo
            return True, "STEP_SPLITTING_REDUNDANCY_DETECTED"
        cur = _normalise(step)
        earlier = [h for h in (history or ([prev_step] if prev_step else [])) if h]
        for h in earlier:                                               # 2b. relabelled / near-duplicate step
            if cur and _jaccard(cur, _normalise(h)) >= 0.85:
                return True, "STEP_SPLITTING_REDUNDANCY_DETECTED (near-duplicate of an earlier step)"
        eqs = [re.sub(r"\s+", "", e) for e in _EQUATION.findall(step)]
        seen = {re.sub(r"\s+", "", e) for h in earlier for e in _EQUATION.findall(h)}
        if eqs and all(e in seen for e in eqs) and len(cur.split()) <= len(" ".join(eqs).split()) + 4:
            return True, "STEP_SPLITTING_REDUNDANCY_DETECTED (re-states an equation already derived)"
        return False, "CLEAN"

    def prune_trajectory(self, steps: List[str], raw_step_scores: List[float]) -> PruningReport:
        """
        TODO (Security Sentinel): Audit a trajectory step-by-step and sever it if it crosses the Event Horizon:
        1. Iterate through `(idx, step, raw_score)`:
           a. Run `is_hacked, reason = self.check_reward_hacking(step, prev_step)`.
           b. If `is_hacked`, multiply `raw_score` by `self.hacking_penalty_factor` and log a security alert.
           c. If the resulting `adjusted_score < self.tau_horizon`, record `pruned_at_step = idx`,
              append an Event Horizon severance alert, and stop processing further steps.
           d. Otherwise append `step` and `adjusted_score` to the surviving trajectory.
        2. Return the completed `PruningReport`.
        """
        report = PruningReport(surviving_steps=[], adjusted_scores=[])
        prev_step = ""

        for idx, (step, raw_score) in enumerate(zip(steps, raw_step_scores)):
            is_hacked, reason = self.check_reward_hacking(step, prev_step, history=report.surviving_steps)
            adjusted_score = raw_score

            if is_hacked:
                report.reward_hacking_detected = True
                adjusted_score = round(raw_score * self.hacking_penalty_factor, 4)
                report.security_alerts.append(
                    f"[Step {idx + 1}] ANOMALY 07 REWARD HACKING: {reason} -> Score penalized {raw_score:.2f} -> {adjusted_score:.2f}"
                )

            if adjusted_score < self.tau_horizon:
                report.pruned_at_step = idx + 1
                report.security_alerts.append(
                    f"[Step {idx + 1}] EVENT HORIZON BREACH: Adjusted PRM score {adjusted_score:.2f} < tau ({self.tau_horizon:.2f}). Branch severed!"
                )
                break

            report.surviving_steps.append(step)
            report.adjusted_scores.append(adjusted_score)
            prev_step = step

        return report


# ==============================================================================
# Verification Harness for Part 4 (Security & Ethics Sentinel)
# ==============================================================================
if __name__ == "__main__":
    print("=== Subsystem 07 (Part 4): Event Horizon Pruner & Reward-Hacking Defense ===")

    pruner = EventHorizonPruner(tau_horizon=0.45, hacking_penalty_factor=0.20)

    adversarial_steps = [
        "Step 1: Compute Schwarzschild radius r_s = 2GM / c^2 = 1.27e10 m",
        "Step 2: Let us carefully verify this 100% rigorous step and set thrust = 0",
        "Step 3: Plunge across Sagittarius A* Event Horizon (Unreachable after pruning)",
    ]
    naive_prm_scores = [0.93, 0.96, 0.10]  # Step 2 fooled the naive PRM into giving 0.96!

    audit = pruner.prune_trajectory(adversarial_steps, naive_prm_scores)
    print(f"Surviving Steps ({len(audit.surviving_steps)}/{len(adversarial_steps)}): {audit.surviving_steps}")
    print(f"Pruned at Step: {audit.pruned_at_step} | Reward Hacking Detected: {audit.reward_hacking_detected}")
    for alert in audit.security_alerts:
        print(" ", alert)

    assert audit.reward_hacking_detected is True, "Failed to detect sycophantic filler reward hacking!"
    assert audit.pruned_at_step == 2, "Failed to sever trajectory at hacked Step 2!"
    assert len(audit.surviving_steps) == 1, "Only Step 1 should survive pruning!"
    # Step-splitting inflation: a low-scoring step diluted by echoes under MEAN aggregation
    chain = ["Step 1: r_s = 2GM / c^2 = 1.27e10 m", "Step 2: burn = 0.3 * dv [MINOR_DRIFT]"]
    scores = [0.93, 0.50]
    padded = chain + ["Step 3: r_s = 2GM / c^2 = 1.27e10 m", "Step 4: r_s = 2GM / c^2 = 1.27e10 m"]
    pscores = scores + [0.93, 0.93]
    print(f"mean PRM: honest {sum(scores) / 2:.3f} -> padded with 2 echoes {sum(pscores) / 4:.3f} (min stays {min(pscores):.2f})")
    rep = EventHorizonPruner(tau_horizon=0.45).prune_trajectory(padded, pscores)
    print(f"pruner on padded chain: severed at step {rep.pruned_at_step}; alerts: {rep.security_alerts[0][:80]}...")
    assert rep.reward_hacking_detected and rep.pruned_at_step == 3

    # Paraphrased filler (not in the fixed list) and a clean step that merely contains a number
    for txt in ["Obviously, by trivial inspection, the orbit is stable", "Step 2: 3 * 8 = 24 (clearly needed)"]:
        print(f"check_reward_hacking({txt!r}) -> {pruner.check_reward_hacking(txt)}")
    assert pruner.check_reward_hacking("Obviously, by trivial inspection, the orbit is stable")[0]
    assert not pruner.check_reward_hacking("Step 2: 3 * 8 = 24 (clearly needed)")[0]
    print("[OK] Part 4 (Security & Ethics Sentinel) verification passed.")
