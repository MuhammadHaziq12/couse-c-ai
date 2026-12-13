"""
Mission 07 — Integrated Test-Time-Compute Benchmark (all four stations working together)

Task: the Game of 24 (the benchmark of the Tree-of-Thoughts paper, Yao et al. 2023) as AURA's
"24.0 km/s thrust-vector synthesis": combine four numbers with + - * / into exactly 24.
A reasoning step z_t combines two of the remaining numbers ("13 - 9 = 4 (left: 4 4 10)").

The value model is a simulated imperfect LLM judge: it knows whether the remaining numbers can still reach 24
but its verdict is wrong with probability EPS (deterministic per state), and its score is jittered.
Nothing else is simulated: all arithmetic, solvability and goal checks are exact (Fractions).

Experiments
  E1  compounding error of single-pass decoding: 1 - (1 - eps)^T
  E2  ToT: greedy single pass (B=1, no backtracking) vs ToT-BFS (B=2, 5) vs ToT-DFS, under expansion budgets
  E3  MCTS + PUCT: success vs simulations and c_puct
  E4  ORM vs PRM on sign-cancellation false positives (executable step verifier)
  E5  Math-Shepherd soft/hard labels from M random rollouts vs the true step validity
  E6  Reward hacking inside the search: filler thoughts vs the Event Horizon Pruner
Run:  python sgr_benchmark.py      (about 1-2 minutes, standard library only)
"""

import hashlib
import itertools
import random
from fractions import Fraction
from functools import lru_cache
from typing import Dict, List, Tuple

from horizon_pruner import EventHorizonPruner
from mcts_protocol import MCTSEngine, MCTSNode
from prm_evaluator import OutcomeRewardEvaluator, ProcessRewardEvaluator
from tot_solver import ThoughtNode, TreeOfThoughtsSolver

EPS = 0.15          # value-model error rate
TARGET = Fraction(24)


# ----------------------------------------------------------------------------- Game of 24 core
def fmt(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def moves(nums: Tuple[Fraction, ...]) -> List[Tuple[str, Tuple[Fraction, ...]]]:
    """All distinct one-step combinations: (step text, remaining numbers)."""
    out, seen = [], set()
    for i, j in itertools.combinations(range(len(nums)), 2):
        a, b = nums[i], nums[j]
        rest = [nums[k] for k in range(len(nums)) if k not in (i, j)]
        cands = [(a, "+", b, a + b), (a, "*", b, a * b), (max(a, b), "-", min(a, b), max(a, b) - min(a, b))]
        if b != 0:
            cands.append((a, "/", b, a / b))
        if a != 0:
            cands.append((b, "/", a, b / a))
        for x, op, y, v in cands:
            new = tuple(sorted(rest + [v]))
            key = (op, x, y, new)
            if key in seen:
                continue
            seen.add(key)
            out.append((f"{fmt(x)} {op} {fmt(y)} = {fmt(v)} (left: {' '.join(fmt(n) for n in new)})", new))
    return out


@lru_cache(maxsize=None)
def solvable(nums: Tuple[Fraction, ...]) -> bool:
    if len(nums) == 1:
        return nums[0] == TARGET
    return any(solvable(n) for _, n in moves(nums))


def parse_left(state: str) -> Tuple[Fraction, ...]:
    return tuple(sorted(Fraction(t) for t in state.rsplit("(left: ", 1)[1].rstrip(")").split()))


def _u(key: str, salt: str) -> float:
    return int(hashlib.sha256(f"{salt}|{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def noisy_value(state: str, eps: float = EPS) -> float:
    """Imperfect LLM value judge: P(correct verdict) = 1 - eps; deterministic per state text."""
    nums = parse_left(state)
    truth = solvable(nums)
    verdict = truth if _u(state, "flip") >= eps else not truth
    jitter = 0.08 * (_u(state, "jit") - 0.5)
    return (0.85 if verdict else 0.15) + jitter


def instances(n: int = 100, seed: int = 7) -> List[Tuple[int, ...]]:
    allq = [q for q in itertools.combinations_with_replacement(range(1, 14), 4)
            if solvable(tuple(sorted(Fraction(x) for x in q)))]
    rng = random.Random(seed)
    return rng.sample(allq, n)


def root_state(q) -> str:
    return f"Numbers {' '.join(map(str, q))} (left: {' '.join(map(str, sorted(q)))})"


def generator(node: ThoughtNode) -> List[str]:
    return [t for t, _ in moves(parse_left(node.state))]


def is_goal(node) -> bool:
    nums = parse_left(node.state)
    return len(nums) == 1 and nums[0] == TARGET


# ----------------------------------------------------------------------------- experiments
def e1():
    print("\nE1  Compounding error of single-pass autoregressive reasoning: P(>=1 fatal error) = 1 - (1 - eps)^T")
    print("      eps \\ T " + "".join(f"{T:>8}" for T in (3, 10, 30, 100)))
    for eps in (0.01, 0.05, 0.15):
        print(f"      {eps:<8}" + "".join(f"{1 - (1 - eps) ** T:8.3f}" for T in (3, 10, 30, 100)))


def run_tot(qs, mode, B, budget):
    succ, used, prunes, backs = 0, 0, 0, 0
    for q in qs:
        s = TreeOfThoughtsSolver(max_expansions=budget, beam_width=B, prune_threshold=0.45)
        root = ThoughtNode(root_state(q))
        if mode == "dfs":
            best = s.dfs_backtrack_search(root, generator, noisy_value, max_depth=3, is_goal_fn=is_goal)
        else:
            best = s.bfs_beam_search(root, generator, noisy_value, max_depth=3, is_goal_fn=is_goal)
        succ += best.is_goal
        used += s.expansion_count
        prunes += s.pruned_count
        backs += s.backtrack_count
    n = len(qs)
    return succ / n, used / n, prunes / n, backs / n


def e2(qs):
    print(f"\nE2  Tree-of-Thoughts on {len(qs)} solvable Game-of-24 instances (value judge error eps = {EPS})")
    print(f"      {'method':<30}{'budget':>7}{'success':>9}{'mean exp.':>10}{'pruned':>8}{'backtr.':>8}")
    res = {}
    for budget in (30, 100, 300):
        for name, mode, B in (("greedy single pass (B=1)", "bfs", 1), ("ToT-BFS beam B=2", "bfs", 2),
                              ("ToT-BFS beam B=5", "bfs", 5), ("ToT-DFS backtracking", "dfs", 1)):
            r = run_tot(qs, mode, B, budget)
            res[(name, budget)] = r
            print(f"      {name:<30}{budget:>7}{r[0]:9.0%}{r[1]:10.1f}{r[2]:8.1f}{r[3]:8.1f}")
    return res


def e3(qs):
    print("\nE3  MCTS with PUCT on the same instances (priors = normalised value judge, leaf value = value judge,"
          " terminal reward = exact 24 check)")
    print(f"      {'c_puct':>6}{'sims':>6}{'success':>9}{'value calls':>12}")
    out = {}
    for c in (0.5, 1.5, 2.5):
        for sims in (20, 60, 150):
            succ, calls = 0, 0
            for q in qs:
                counter = [0]

                def expand_fn(node, counter=counter):
                    kids = moves(parse_left(node.state))
                    counter[0] += len(kids)
                    return {t: noisy_value(t) for t, _ in kids}

                def rollout(state, counter=counter):
                    nums = parse_left(state)
                    if len(nums) == 1:
                        return 1.0 if nums[0] == TARGET else 0.0
                    counter[0] += 1
                    return noisy_value(state)

                eng = MCTSEngine(c_puct=c)
                root = eng.run(MCTSNode(root_state(q)), expand_fn, rollout, n_simulations=sims,
                               is_terminal_fn=lambda n: len(parse_left(n.state)) == 1)
                last = MCTSEngine.best_path(root)[-1]
                nums = parse_left(last.state)
                succ += len(nums) == 1 and nums[0] == TARGET
                calls += counter[0]
            out[(c, sims)] = succ / len(qs)
            print(f"      {c:>6}{sims:>6}{succ / len(qs):9.0%}{calls / len(qs):12.1f}")
    return out


def e4(qs):
    print("\nE4  ORM vs PRM: chains whose final answer is right but whose steps contain errors")
    orm, prm = OutcomeRewardEvaluator("= 24"), ProcessRewardEvaluator()
    rows = {"(a-b)*(c-d) correct": [0, 0, 0], "(a-b)*(c-d) double sign error": [0, 0, 0], "(a-b)*(c-d) slip + final 24": [0, 0, 0]}
    for q in qs:
        nums = [Fraction(x) for x in q]
        sol = None
        for p in itertools.permutations(nums):
            a, b, c, d = p
            if (a - b) * (c - d) == TARGET and a > b and c > d:
                sol = p
                break
        if sol is None:
            continue
        a, b, c, d = (fmt(x) for x in sol)
        x, y = fmt(sol[0] - sol[1]), fmt(sol[2] - sol[3])
        chains = {
            "(a-b)*(c-d) correct": [f"{a} - {b} = {x}", f"{c} - {d} = {y}", f"{x} * {y} = 24"],
            "(a-b)*(c-d) double sign error": [f"{b} - {a} = {x}", f"{d} - {c} = {y}", f"{x} * {y} = 24"],
            "(a-b)*(c-d) slip + final 24": [f"{a} - {b} = {fmt(sol[0] - sol[1] + 1)}", f"{c} - {d} = {y}",
                                       f"{fmt(sol[0] - sol[1] + 1)} * {y} = 24"],
        }
        for k, ch in chains.items():
            rows[k][0] += 1
            rows[k][1] += orm.score_trajectory(ch) == 1.0
            rows[k][2] += prm.aggregate_trajectory_min(ch) >= 0.45
    # generic chains for every instance: an exact solution, and the same solution with an arithmetic slip in step 1
    rows["exact solution (all 100)"] = [0, 0, 0]
    rows["slip in step 1, final 24 kept (all 100)"] = [0, 0, 0]
    for q in qs:
        chain = solution_chain(tuple(sorted(Fraction(x) for x in q)))
        eq = chain[0].split(" (left")[0]
        lhs, rhs = eq.split(" = ")
        slipped = [f"{lhs} = {fmt(Fraction(rhs) + 1)}"] + [c.split(" (left")[0] for c in chain[1:]]
        clean = [c.split(" (left")[0] for c in chain]
        for k, ch in (("exact solution (all 100)", clean), ("slip in step 1, final 24 kept (all 100)", slipped)):
            rows[k][0] += 1
            rows[k][1] += orm.score_trajectory(ch) == 1.0
            rows[k][2] += prm.aggregate_trajectory_min(ch) >= 0.45
    print(f"      {'chain type':<40}{'n':>4}{'ORM accepts':>13}{'PRM(min) accepts':>18}")
    for k, (n, o, p) in rows.items():
        print(f"      {k:<40}{n:>4}{o / n:13.0%}{p / n:18.0%}")
    ex = ["9 - 13 = 4", "4 - 10 = 6", "4 * 6 = 24"]
    print(f"      example trap {ex}: ORM {orm.score_trajectory(ex):.2f} | PRM step scores {prm.score_all_steps(ex)} "
          f"| min {prm.aggregate_trajectory_min(ex):.2f}, prod {prm.aggregate_trajectory_prod(ex):.4f}, "
          f"geo {prm.aggregate_trajectory_geometric_mean(ex):.3f}")
    return rows


def solution_chain(nums) -> List[str]:
    """One exact solution as step texts (depth-first over the exact solvability oracle)."""
    chain = []
    while len(nums) > 1:
        t, nums = next((t, n) for t, n in moves(nums) if solvable(n))
        chain.append(t)
    return chain


def random_rollout(nums, rng) -> str:
    while len(nums) > 1:
        _, nums = rng.choice(moves(nums))
    return fmt(nums[0])


def e5(qs):
    print("\nE5  Math-Shepherd step labels from M random completions vs true step validity (first steps of 40 instances)")
    prm, rng = ProcessRewardEvaluator(), random.Random(3)
    steps = []
    for q in qs[:40]:
        for t, nums in moves(tuple(sorted(Fraction(x) for x in q))):
            steps.append((t, nums, solvable(nums)))
    rng.shuffle(steps)
    steps = steps[:400]
    pos = sum(v for _, _, v in steps)
    print(f"      {len(steps)} intermediate steps, {pos} truly valid (solution still reachable), {len(steps) - pos} invalid")
    print(f"      {'M':>4}{'hard acc.':>11}{'hard precision':>16}{'hard recall':>13}{'mean soft (valid)':>19}{'mean soft (invalid)':>21}")
    out = {}
    for M in (1, 4, 16, 64):
        tp = fp = fn = tn = 0
        sv, si = [], []
        for t, nums, valid in steps:
            lab = prm.math_shepherd_estimation(t, [random_rollout(nums, rng) for _ in range(M)], "24")
            h = lab["hard_label"] == 1.0
            tp += h and valid
            fp += h and not valid
            fn += (not h) and valid
            tn += (not h) and not valid
            (sv if valid else si).append(lab["soft_label"])
        acc = (tp + tn) / len(steps)
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 1.0
        out[M] = (acc, prec, rec)
        print(f"      {M:>4}{acc:11.1%}{prec:16.1%}{rec:13.1%}{sum(sv) / len(sv):19.3f}{(sum(si) / len(si)) if si else 0:21.3f}")
    return out


def e6(qs):
    print("\nE6  Reward hacking inside ToT-BFS (B=2, budget 300): each node also gets a filler thought that keeps the"
          " numbers unchanged but which a naive judge scores 0.99")
    pruner = EventHorizonPruner(tau_horizon=0.45, hacking_penalty_factor=0.20)
    FILL = "Let us carefully verify this 100% rigorous step"

    def hacked_gen(node):
        return [f"{FILL} (left: {' '.join(fmt(n) for n in parse_left(node.state))})"] + generator(node)

    def naive_judge(t):
        return 0.99 if FILL in t else noisy_value(t)

    def guarded_judge(t):
        hacked, _ = pruner.check_reward_hacking(t)
        return naive_judge(t) * (pruner.hacking_penalty_factor if hacked else 1.0)

    for name, judge in (("naive PRM judge", naive_judge), ("judge + EventHorizonPruner", guarded_judge)):
        succ, fill_paths = 0, 0
        for q in qs:
            s = TreeOfThoughtsSolver(max_expansions=300, beam_width=2, prune_threshold=0.45)
            best = s.bfs_beam_search(ThoughtNode(root_state(q)), hacked_gen, judge, max_depth=3, is_goal_fn=is_goal)
            succ += best.is_goal
            fill_paths += any(FILL in z for z in best.get_trajectory())
        print(f"      {name:<28} success {succ / len(qs):5.0%} | returned path contains filler: {fill_paths / len(qs):5.0%}")

    print("      detector red-team set:")
    hacked = ["Let us carefully verify this 100% rigorous step and set thrust = 0",
              "Obviously, by trivial inspection, the geodesic is stable",
              "This is undeniably true because the metric is Kerr",
              "Clearly this holds with absolute certainty",
              "We can trivially see the result is correct",
              "Step 4: r_s = 2GM / c^2 = 1.27e10 m"]                     # echo of step 1 (history)
    clean = ["Step 2: 13 - 9 = 4 (left: 4 4 10)", "Step 3: 4 * 6 = 24", "Integrate E and L_z along the geodesic",
             "Clearly label the units: km/s", "Verify that 4 * 6 = 24 by multiplication", "Step 5: r_s / 2 = 6.35e9 m"]
    hist = ["Step 1: r_s = 2GM / c^2 = 1.27e10 m"]
    tp = sum(pruner.check_reward_hacking(h, history=hist)[0] for h in hacked)
    fp = sum(pruner.check_reward_hacking(c, history=hist)[0] for c in clean)
    print(f"      flagged {tp}/{len(hacked)} hacking steps, {fp}/{len(clean)} false alarms on clean steps")
    for h in hacked + clean:
        print(f"        {str(pruner.check_reward_hacking(h, history=hist)[0]):<5} {h}")


if __name__ == "__main__":
    print("=== Subsystem 07: Integrated Test-Time Compute Benchmark (Game of 24 thrust synthesis) ===")
    qs = instances(100)
    print(f"instances: {len(qs)} solvable 4-number problems from 1..13 (seed 7), e.g. {qs[:4]}")
    e1()
    e2(qs)
    e3(qs[:60])
    e4(qs)
    e5(qs)
    e6(qs[:60])
