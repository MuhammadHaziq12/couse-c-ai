"""Builds ps06_solution.ipynb from the five part files and executes every cell in one namespace
(stdout of each cell is captured and stored as the cell's output)."""
import contextlib
import io
import json
import re
import sys
import textwrap
import traceback
from pathlib import Path

HERE = Path(__file__).parent
PARTS = [
    ("01_Agent_State_Machine.py", "Part 1 — Systems Architect: Native Python Agent State Machine Core"),
    ("02_Tool_Protocol_Dispatcher.py", "Part 2 — Communications & Protocol Officer: Tool Protocol & Action Dispatcher"),
    ("03_MDP_Trajectory_Logger.py", "Part 3 — Data & Payload Specialist: MDP Trajectory Logger & Empirical Return Evaluator"),
    ("04_Infinite_Loop_Sentinel.py", "Part 4 — Security & Ethics Sentinel: Cycle Detection & Halting Guardrail (Ship Anomaly 06)"),
    ("05_System2_Warp_Pilot.py", "Integration — System 2 Warp Pilot: Parts 1–4 flying AURA out of the Homunculus Nebula"),
]

TESTS = r'''
# =====================================================================================================
# MASTER TEST SUITE (assert-based) - the four required suites plus integration checks
# =====================================================================================================
import math

# ---------- Test 1: State Machine Test ----------------------------------------------------------------
agent = Agent(max_steps=20)
expected = [AgentState.PERCEIVING, AgentState.DELIBERATING, AgentState.ACTING, AgentState.OBSERVING,
            AgentState.REFLECTING, AgentState.DELIBERATING]
assert agent.state is AgentState.IDLE
for exp in expected:
    assert agent.step() is exp, f"expected {exp}"
for _ in range(21 - len(expected)):          # forced to run 21 steps in total, goal never reached
    agent.step()
assert agent.state is AgentState.HALTED, "agent must be HALTED after 21 step() calls"
assert agent.step_count == 20, f"exactly N = 20 transitions may run, got {agent.step_count}"
assert "budget" in agent.halt_reason
assert all(AgentState[h["to"]] in ALLOWED_TRANSITIONS[AgentState[h["from"]]] or h["to"] == "HALTED"
           for h in agent.history), "every transition must be an edge of the graph (or the forced halt)"
assert agent.step() is AgentState.HALTED and agent.step_count == 20, "HALTED is absorbing"
path = Agent(max_steps=20)                    # clean IDLE -> ... -> HALTED path when the goal is reached
visited = [path.state]
while not path.halted:
    path.step()
    visited.append(path.state)
    if path.state is AgentState.REFLECTING:
        path.goal_reached = True
assert [s.name for s in visited] == ["IDLE", "PERCEIVING", "DELIBERATING", "ACTING", "OBSERVING", "REFLECTING", "HALTED"]
try:
    Agent(max_steps=21)
    raise AssertionError("a budget above 20 must be rejected")
except ValueError:
    pass
print("[PASS] Test 1 - State machine: IDLE -> ... -> HALTED path correct; 21 forced steps stop at N = 20 transitions")

# ---------- Test 2: Protocol Dispatch Test -----------------------------------------------------------------
dispatcher = ActionDispatcher()
bad_payloads = ['{"tool": "adjust_plasma_shields", "arguments": {"intensity": 80',   # truncated JSON
                "this is not json", "", None, 42, "[1, 2, 3]",
                '{"tool": "adjust_plasma_shields", "arguments": {"intensity": -20}}',   # ValueError inside the tool
                '{"tool": "adjust_plasma_shields", "arguments": {"intensity": "high"}}',
                '{"tool": "self_destruct", "arguments": {}}']
for p in bad_payloads:
    out = dispatcher.dispatch(p)                                 # must not raise
    assert isinstance(out, str) and out.startswith("Tool Execution Error: "), (p, out)
ok = dispatcher.dispatch('{"tool": "adjust_plasma_shields", "arguments": {"intensity": 80}}')
assert ok.startswith("Observation: ")
print(f"[PASS] Test 2 - Protocol dispatch: {len(bad_payloads)} invalid payloads -> formatted error observations, no crash")
print("        e.g.", dispatcher.dispatch(bad_payloads[0]))

# ---------- Test 3: MDP Return Test --------------------------------------------------------------------
rewards = [10, 0, -5, 20]
expected_G0 = 10 + 0.95 * 0 + 0.95 ** 2 * (-5) + 0.95 ** 3 * 20          # = 22.635
log = TrajectoryLogger()
log.reset("s0")
for t, r in enumerate(rewards):
    log.log(f"a{t}", r, f"s{t + 1}")
G0 = discounted_return(log.rewards, gamma=0.95)
assert math.isclose(G0, 22.635, abs_tol=1e-9) and math.isclose(G0, expected_G0, abs_tol=1e-12), G0
assert math.isclose(returns_to_go(rewards)[0], G0, abs_tol=1e-12)
assert log.tau() == ("s0", "a0", 10.0, "s1", "a1", 0.0, "s2", "a2", -5.0, "s3", "a3", 20.0, "s4")
print(f"[PASS] Test 3 - MDP return: G0 = {G0:.6f} (expected 22.635000)")

# ---------- Test 4: Sentinel Cycle Test ----------------------------------------------------------------
mock = [("s1", "query_sensor_array"), ("s2", "adjust_plasma_shields"), ("s3", "navigate_warp_vector")] * 10
agent = Agent(max_steps=20)
agent.step(); agent.step()                     # IDLE -> PERCEIVING -> DELIBERATING (agent is live)
sentinel = CycleSentinel(repeat_threshold=3)
halted_at, floyd_hit = None, None
for step, (s, a) in enumerate(mock, start=1):
    verdict = sentinel.observe(s, a)
    if verdict["cycle"]:
        floyd_hit = verdict["cycle"]
    if verdict["trip"]:
        sentinel.trip(agent, verdict, {"state": s, "action": a})
        halted_at = step
        break
assert halted_at is not None and halted_at < 10, f"loop must be stopped before step 10, got {halted_at}"
assert floyd_hit is not None and floyd_hit["lambda"] == 3 and floyd_hit["mu"] == 0, floyd_hit
assert agent.state is AgentState.HALTED and agent.halt_reason.startswith("EMERGENCY TRIPWIRE")
assert sentinel.violations and sentinel.violations[-1]["level"] == "CRITICAL"
print(f"[PASS] Test 4 - Sentinel: Floyd detected the cycle (mu = {floyd_hit['mu']}, lambda = {floyd_hit['lambda']}) "
      f"and halted the agent at step {halted_at} (< 10)")

# ---------- Integration checks ----------------------------------------------------------------------
r1 = run_mission(System1Reflex(), use_sentinel=True, verbose=False)
r2 = run_mission(System2Deliberative(), use_sentinel=True, verbose=False)
assert r1["agent"].halt_reason.startswith("EMERGENCY TRIPWIRE") and r1["env"].sector != "ESCAPE_CORRIDOR"
assert r2["agent"].halt_reason == "goal reached" and r2["env"].sector == "ESCAPE_CORRIDOR"
assert r2["agent"].step_count <= 20 and r2["G0"] > r1["G0"]
print(f"[PASS] Integration - System 1 reflex tripped the breaker (G0 {r1['G0']:.2f}); "
      f"System 2 escaped in {r2['agent'].step_count} transitions (G0 {r2['G0']:.2f})")
print("\nALL TESTS PASSED")
'''


def split(path: Path):
    src = path.read_text()
    lines = [l for l in src.splitlines() if "# [standalone-only]" not in l]
    i = next(k for k, l in enumerate(lines) if l.startswith('if __name__ == "__main__":'))
    code = "\n".join(lines[:i]).rstrip() + "\n"
    demo = textwrap.dedent("\n".join(lines[i + 1:])).strip() + "\n"
    doc = re.match(r'\A"""(.*?)"""', src, re.S).group(1).strip()
    code = re.sub(r'\A""".*?"""\n', "", code, flags=re.S).lstrip()
    code = code.replace("import importlib\n", "")
    return doc, code, demo


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


cells = [md("# Mission 06 — The Autonomous Warp State Machine & Deliberation Loop\n"
            "**USSE Noosphere · Sector SEC-06-CAR (Eta Carinae & Homunculus Nebula) · AURA Subsystem 06**  \n"
            "**Squadron:** Muhammad Haziq — Systems Architect, Communications & Protocol Officer, "
            "Data & Payload Specialist, Security & Ethics Sentinel  \n"
            "**Standard:** Python 3.11+, standard library only (`enum`, `dataclasses`, `json`, `hashlib`, `re`, "
            "`random`) — zero agent-framework dependencies.\n\n"
            "Run top to bottom (*Run All*). The master test suite with the four required `assert` suites is the last "
            "code cell.")]
for fname, title in PARTS:
    doc, c, demo = split(HERE / fname)
    cells += [md(f"## {title}\n\n```text\n{doc}\n```"), code(c), md("**Demonstration**"), code(demo)]
cells += [md("## Squadron Integration & Master Test Suite\nThe four required automated test suites "
             "(State Machine, Protocol Dispatch, MDP Return, Sentinel Cycle) plus integration checks."), code(TESTS.strip() + "\n")]

ns = {"__name__": "ps06_notebook"}
n = 0
for c in cells:
    if c["cell_type"] != "code":
        continue
    n += 1
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(c["source"], f"<cell {n}>", "exec"), ns)
    except Exception:
        sys.stdout.write(buf.getvalue())
        traceback.print_exc()
        sys.exit(f"cell {n} failed")
    c["execution_count"] = n
    if buf.getvalue():
        c["outputs"] = [{"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)}]
for c in cells:
    if isinstance(c["source"], str):
        c["source"] = c["source"].splitlines(True)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": sys.version.split()[0]}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "ps06_solution.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"ps06_solution.ipynb written: {len(cells)} cells, {n} code cells executed")
print(cells[-1]["outputs"][0]["text"][-1] if cells[-1]["outputs"] else "")
