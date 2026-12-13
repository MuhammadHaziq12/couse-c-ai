"""
Mission 06 - Part 3: Data & Payload Specialist
MDP trajectory logger, empirical discounted return and empirical transition model P(s'|s,a).

1. TrajectoryLogger records tau = (s0, a0, r0, s1, a1, r1, ..., sT).
2. discounted_return(rewards, gamma=0.95) = G0 = sum_t gamma^t r_t   (plus returns-to-go G_t = r_t + gamma G_{t+1}).
3. estimate_transition_model(dataset) -> P_hat(s'|s,a) = N(s,a,s') / N(s,a) from a historical dataset of jumps
   through the Homunculus Nebula. The historical dataset is generated once from a hidden "true" nebula model with a
   fixed seed (the briefing names a provided dataset but none ships with the starter files), so the estimate can be
   checked against the truth.
4. Long-term vs short-term: a greedy (System 1) policy that maximises the immediate expected reward is compared with
   a planning (System 2) policy obtained by value iteration on P_hat with gamma = 0.95.
"""

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

GAMMA = 0.95


# ----------------------------------------------------------------------------- 1. trajectory logger
@dataclass
class TrajectoryLogger:
    states: List[Any] = field(default_factory=list)
    actions: List[Any] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)

    def reset(self, s0: Any):
        self.states, self.actions, self.rewards = [s0], [], []

    def log(self, action: Any, reward: float, next_state: Any):
        if not self.states:
            raise RuntimeError("call reset(s0) before logging transitions")
        self.actions.append(action)
        self.rewards.append(float(reward))
        self.states.append(next_state)

    @property
    def T(self) -> int:
        return len(self.actions)

    def tau(self) -> Tuple:
        """Flat tuple (s0, a0, r0, s1, a1, r1, ..., sT)."""
        out: List[Any] = []
        for t in range(self.T):
            out += [self.states[t], self.actions[t], self.rewards[t]]
        return tuple(out + [self.states[-1]])

    def transitions(self) -> List[Tuple[Any, Any, float, Any]]:
        return [(self.states[t], self.actions[t], self.rewards[t], self.states[t + 1]) for t in range(self.T)]


# ----------------------------------------------------------------------------- 2. discounted return
def discounted_return(rewards: Sequence[float], gamma: float = GAMMA) -> float:
    """G0 = sum_{t=0}^{T} gamma^t r_t."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    return sum((gamma ** t) * r for t, r in enumerate(rewards))


def returns_to_go(rewards: Sequence[float], gamma: float = GAMMA) -> List[float]:
    """G_t for every t, by the backward recursion G_t = r_t + gamma * G_{t+1} (G_{T+1} = 0)."""
    g, out = 0.0, []
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


# ----------------------------------------------------------------------------- 3. nebula MDP + historical data
STATES = ["OUTER_SHELL", "DUST_LANE", "SHEAR_ZONE", "HOMUNCULUS_CORE", "ESCAPE_CORRIDOR", "HULL_BREACH"]
TERMINAL = {"ESCAPE_CORRIDOR", "HULL_BREACH"}
ACTIONS = ["long_jump", "short_jump", "shielded_drift"]

TRUE_P: Dict[str, Dict[str, Dict[str, float]]] = {      # hidden ground truth used only to generate history
    "OUTER_SHELL": {"long_jump": {"SHEAR_ZONE": .55, "HOMUNCULUS_CORE": .35, "OUTER_SHELL": .10},
                    "short_jump": {"DUST_LANE": .80, "OUTER_SHELL": .20},
                    "shielded_drift": {"DUST_LANE": .50, "OUTER_SHELL": .50}},
    "DUST_LANE": {"long_jump": {"ESCAPE_CORRIDOR": .35, "HOMUNCULUS_CORE": .45, "SHEAR_ZONE": .20},
                  "short_jump": {"SHEAR_ZONE": .60, "DUST_LANE": .40},
                  "shielded_drift": {"ESCAPE_CORRIDOR": .55, "DUST_LANE": .45}},
    "SHEAR_ZONE": {"long_jump": {"ESCAPE_CORRIDOR": .50, "HULL_BREACH": .30, "SHEAR_ZONE": .20},
                   "short_jump": {"ESCAPE_CORRIDOR": .30, "DUST_LANE": .40, "SHEAR_ZONE": .30},
                   "shielded_drift": {"ESCAPE_CORRIDOR": .45, "SHEAR_ZONE": .55}},
    "HOMUNCULUS_CORE": {"long_jump": {"ESCAPE_CORRIDOR": .30, "HULL_BREACH": .50, "SHEAR_ZONE": .20},
                        "short_jump": {"SHEAR_ZONE": .50, "HULL_BREACH": .30, "HOMUNCULUS_CORE": .20},
                        "shielded_drift": {"SHEAR_ZONE": .45, "HOMUNCULUS_CORE": .30, "HULL_BREACH": .25}},
}
ACTION_COST = {"long_jump": +5.0, "short_jump": 0.0, "shielded_drift": -3.0}   # long jump: tempting progress bonus


def reward(s: str, a: str, s_next: str) -> float:
    r = -1.0 + ACTION_COST[a]                 # fuel per jump, plus action-specific bonus / plasma cost
    if s_next == "ESCAPE_CORRIDOR":
        r += 100.0
    elif s_next == "HULL_BREACH":
        r -= 150.0
    elif s_next == "HOMUNCULUS_CORE":
        r += 20.0                             # plasma scoop: an immediate refuelling bonus inside the core (the lure)
    return r


def sample_next(rng: random.Random, P, s: str, a: str) -> str:
    u, acc = rng.random(), 0.0
    for s2, p in P[s][a].items():
        acc += p
        if u < acc:
            return s2
    return s2


def generate_history(n_jumps: int = 3000, seed: int = 6, max_len: int = 12) -> List[Tuple[str, str, float, str]]:
    """Logged jumps of past expeditions (uniform-random behaviour policy), as (s, a, r, s') tuples."""
    rng, data = random.Random(seed), []
    while len(data) < n_jumps:
        s = "OUTER_SHELL"
        for _ in range(max_len):
            a = rng.choice(ACTIONS)
            s2 = sample_next(rng, TRUE_P, s, a)
            data.append((s, a, reward(s, a, s2), s2))
            s = s2
            if s in TERMINAL or len(data) >= n_jumps:
                break
    return data


def estimate_transition_model(dataset, alpha: float = 0.0):
    """P_hat(s'|s,a) = (N(s,a,s') + alpha) / (N(s,a) + alpha |S|); also returns counts N(s,a)."""
    counts: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for s, a, _, s2 in dataset:
        counts[(s, a)][s2] += 1
    P_hat, N = {}, {}
    for (s, a), row in counts.items():
        n = sum(row.values())
        N[(s, a)] = n
        P_hat[(s, a)] = {s2: (row.get(s2, 0) + alpha) / (n + alpha * len(STATES)) for s2 in STATES}
    return P_hat, N


def estimate_reward_model(dataset):
    acc = defaultdict(list)
    for s, a, r, s2 in dataset:
        acc[(s, a, s2)].append(r)
    return {k: sum(v) / len(v) for k, v in acc.items()}


# ----------------------------------------------------------------------------- 4. greedy vs planning
def expected_immediate(P_hat, R_hat, s, a):
    return sum(p * R_hat.get((s, a, s2), 0.0) for s2, p in P_hat[(s, a)].items() if p > 0)


def greedy_policy(P_hat, R_hat):
    return {s: max(ACTIONS, key=lambda a: expected_immediate(P_hat, R_hat, s, a)) for s in STATES if s not in TERMINAL}


def value_iteration(P_hat, R_hat, gamma=GAMMA, tol=1e-9):
    V = {s: 0.0 for s in STATES}
    while True:
        delta = 0.0
        for s in STATES:
            if s in TERMINAL:
                continue
            q = [sum(p * (R_hat.get((s, a, s2), 0.0) + gamma * V[s2]) for s2, p in P_hat[(s, a)].items() if p > 0)
                 for a in ACTIONS]
            new = max(q)
            delta, V[s] = max(delta, abs(new - V[s])), new
        if delta < tol:
            break
    pi = {s: max(ACTIONS, key=lambda a: sum(p * (R_hat.get((s, a, s2), 0.0) + gamma * V[s2])
                                            for s2, p in P_hat[(s, a)].items() if p > 0))
          for s in STATES if s not in TERMINAL}
    return V, pi


def evaluate_policy(pi, episodes=5000, seed=1, max_len=30):
    """Monte-Carlo rollouts in the TRUE nebula: mean G0, escape rate, breach rate."""
    rng, G, esc, br = random.Random(seed), [], 0, 0
    for _ in range(episodes):
        log = TrajectoryLogger()
        log.reset("OUTER_SHELL")
        s = "OUTER_SHELL"
        for _ in range(max_len):
            a = pi[s]
            s2 = sample_next(rng, TRUE_P, s, a)
            log.log(a, reward(s, a, s2), s2)
            s = s2
            if s in TERMINAL:
                break
        G.append(discounted_return(log.rewards))
        esc += s == "ESCAPE_CORRIDOR"
        br += s == "HULL_BREACH"
    return sum(G) / episodes, esc / episodes, br / episodes


if __name__ == "__main__":
    print("=== Part 3: MDP Trajectory Logger & Empirical Return Evaluator ===")
    log = TrajectoryLogger()
    log.reset("s0")
    for a, r, s in [("a0", 10, "s1"), ("a1", 0, "s2"), ("a2", -5, "s3"), ("a3", 20, "s4")]:
        log.log(a, r, s)
    print("tau =", log.tau())
    G0 = discounted_return(log.rewards)
    print(f"G0 = 10 + 0.95*0 + 0.95^2*(-5) + 0.95^3*20 = 10 + 0 - 4.5125 + 17.1475 = {G0:.4f}")
    print("returns-to-go G_t =", [round(g, 4) for g in returns_to_go(log.rewards)], "(G_0 equals the direct sum)")

    data = generate_history()
    P_hat, N = estimate_transition_model(data)
    print(f"\nHistorical dataset: {len(data)} logged jumps through the Homunculus Nebula")
    short = {"OUTER_SHELL": "OUTER", "DUST_LANE": "DUST", "SHEAR_ZONE": "SHEAR", "HOMUNCULUS_CORE": "CORE",
             "ESCAPE_CORRIDOR": "ESCAPE", "HULL_BREACH": "BREACH"}
    worst = 0.0
    for a in ACTIONS:
        print(f"\nP_hat(s' | s, a = {a})")
        print(f"{'s':<8}{'N(s,a)':>7} " + " ".join(f"{short[s2]:>7}" for s2 in STATES) + "   row sum")
        for s in STATES:
            if s in TERMINAL:
                continue
            row = P_hat[(s, a)]
            print(f"{short[s]:<8}{N[(s, a)]:>7} " + " ".join(f"{row[s2]:7.3f}" for s2 in STATES) +
                  f"   {sum(row.values()):.3f}")
            worst = max(worst, max(abs(row[s2] - TRUE_P[s][a].get(s2, 0.0)) for s2 in STATES))
    print(f"\nmax |P_hat - P_true| over all entries = {worst:.3f} (sampling error shrinks ~ 1/sqrt(N(s,a)))")
    print("\nSuccess probability P_hat(ESCAPE | s, a) / risk P_hat(BREACH | s, a):")
    for s in STATES:
        if s in TERMINAL:
            continue
        print(f"  {short[s]:<7}" + "  ".join(f"{a}: {P_hat[(s, a)]['ESCAPE_CORRIDOR']:.2f}/{P_hat[(s, a)]['HULL_BREACH']:.2f}"
                                          for a in ACTIONS))

    R_hat = estimate_reward_model(data)
    pi_greedy = greedy_policy(P_hat, R_hat)
    V, pi_plan = value_iteration(P_hat, R_hat)
    print("\nPolicy comparison (both derived from the ESTIMATED model, evaluated in the TRUE nebula, 5000 episodes):")
    for name, pi in (("System 1 greedy (max immediate reward)", pi_greedy), ("System 2 planning (value iteration, gamma 0.95)", pi_plan)):
        g, e, b = evaluate_policy(pi)
        print(f"  {name:<48} mean G0 = {g:7.2f} | escape {e:.1%} | hull breach {b:.1%}")
        print(f"      policy: " + ", ".join(f"{short[s]}->{a}" for s, a in pi.items()))
    print("  V*(s) = " + ", ".join(f"{short[s]} {v:.1f}" for s, v in V.items() if s not in TERMINAL))
