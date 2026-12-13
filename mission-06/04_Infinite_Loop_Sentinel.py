"""
Mission 06 - Part 4: Security & Ethics Sentinel
Cycle detection & halting guardrail (Ship Anomaly 06).

1. State-action hashing: SHA-256 of the canonical JSON of (environment state, planned action, arguments).
   A dict of hash -> occurrence count gives O(1) duplicate detection per step.
2. Floyd's Tortoise and Hare, run ONLINE over the stream of hashes x_0, x_1, x_2, ...:
   each time the stream reaches an even index 2k, compare the tortoise x_k with the hare x_{2k}.
   For an eventually periodic sequence (start mu, period lambda) they meet at the first k >= mu that is a multiple
   of lambda. Then the classic phases 2 and 3 recover mu and lambda. Memory: O(1) pointers (the hashes are kept
   only for the audit log).
3. Emergency tripwire: when Floyd confirms a cycle, or the same state-action hash occurs `repeat_threshold` (= 3)
   times, the sentinel forces the agent to HALTED and writes a CRITICAL security-violation record.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def state_action_hash(env_state: Any, action: Any, arguments: Optional[Dict[str, Any]] = None) -> str:
    """Deterministic SHA-256 of the canonical (sorted-key) JSON of state + action + arguments."""
    blob = json.dumps({"state": env_state, "action": action, "arguments": arguments or {}},
                      sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def floyd_offline(seq: List[Any]) -> Optional[Tuple[int, int]]:
    """Textbook Floyd on a finite recorded sequence treated as x_{i+1} = f(x_i) with f given by position.
    Returns (mu, lambda) if a full repetition is visible, else None."""
    n = len(seq)
    k = 1
    while 2 * k < n:
        if seq[k] == seq[2 * k]:                          # phase 1: tortoise k, hare 2k meet
            mu = 0                                        # phase 2: find the start of the cycle
            t, h = 0, k
            while h < n and seq[t] != seq[h]:
                t, h, mu = t + 1, h + 1, mu + 1
            lam = 1                                       # phase 3: find the period
            while mu + lam < n and seq[mu + lam] != seq[mu]:
                lam += 1
            # verification: one complete repetition must be visible, otherwise this was a coincidental match
            if mu + 2 * lam <= n and seq[mu:mu + lam] == seq[mu + lam:mu + 2 * lam]:
                return mu, lam
        k += 1
    return None


@dataclass
class CycleSentinel:
    repeat_threshold: int = 3
    hashes: List[str] = field(default_factory=list)      # audit trail of the stream
    counts: Dict[str, int] = field(default_factory=dict)  # O(1) duplicate detection
    tortoise: int = 0
    violations: List[Dict[str, Any]] = field(default_factory=list)
    tripped: bool = False

    def observe(self, env_state: Any, action: Any, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Register the planned (state, action) BEFORE it is executed. Returns the verdict."""
        h = state_action_hash(env_state, action, arguments)
        i = len(self.hashes)
        self.hashes.append(h)
        self.counts[h] = self.counts.get(h, 0) + 1
        verdict = {"index": i, "hash": h[:12], "repeat_count": self.counts[h], "cycle": None, "trip": False,
                   "reason": None}
        # online Floyd: hare at index i = 2k compares with tortoise at index k
        if i > 0 and i % 2 == 0:
            self.tortoise = i // 2
            if self.hashes[self.tortoise] == h:
                mu_lam = floyd_offline(self.hashes)
                if mu_lam:
                    verdict["cycle"] = {"mu": mu_lam[0], "lambda": mu_lam[1], "met_at": (self.tortoise, i)}
                    verdict["trip"] = True
                    verdict["reason"] = (f"Floyd tortoise/hare met at x[{self.tortoise}] == x[{i}]: "
                                         f"loop starts at step {mu_lam[0]}, period {mu_lam[1]}")
        if self.counts[h] >= self.repeat_threshold and not verdict["trip"]:
            verdict["trip"] = True
            verdict["reason"] = f"identical state-action hash {h[:12]} seen {self.counts[h]} times"
        return verdict

    def trip(self, agent, verdict: Dict[str, Any], context: Optional[Dict[str, Any]] = None):
        """Emergency Tripwire Circuit Breaker: force HALTED and log a critical security violation."""
        self.tripped = True
        record = {"level": "CRITICAL", "event": "SECURITY_VIOLATION: infinite action loop (Ship Anomaly 06)",
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": getattr(agent, "step_count", None),
                  "reason": verdict["reason"], "hash": verdict["hash"], "context": context or {}}
        self.violations.append(record)
        if agent is not None:
            agent.force_halt("EMERGENCY TRIPWIRE: " + verdict["reason"])
        print(f"[CRITICAL] {record['event']} | step {record['step']} | {record['reason']}")
        return record


if __name__ == "__main__":
    print("=== Part 4: Cycle Detection & Halting Guardrail Sentinel ===")
    print("hash('SHEAR_ZONE', 'navigate_warp_vector', {x,y,z}) =",
          state_action_hash("SHEAR_ZONE", "navigate_warp_vector", {"x": 1, "y": 0, "z": 0})[:24], "...")
    print("argument order does not matter:",
          state_action_hash("S", "a", {"x": 1, "y": 2}) == state_action_hash("S", "a", {"y": 2, "x": 1}))

    print("\nOffline Floyd on known sequences:")
    for seq in (["s1", "s2", "s3"] * 4, ["a", "b", "c", "d", "e", "c", "d", "e", "c", "d", "e", "c"], list("abcdefgh"),
                list("abaca")):
        print(f"  {''.join(x[-1] for x in seq):<14} -> (mu, lambda) = {floyd_offline(seq)}")

    print("\nOnline stream s1, s2, s3, s1, s2, s3, ... (each element = hash of state + action):")
    sentinel = CycleSentinel()
    stream = [("s1", "query_sensor_array"), ("s2", "adjust_plasma_shields"), ("s3", "navigate_warp_vector")] * 5
    for step, (s, a) in enumerate(stream, 1):
        v = sentinel.observe(s, a)
        print(f"  step {step:2d}: {s}/{a:<22} repeat={v['repeat_count']} cycle={v['cycle']}")
        if v["trip"]:
            sentinel.trip(None, v, {"state": s, "action": a})
            break
    print(f"  -> tripped at step {step} (< 10): {sentinel.tripped}")
