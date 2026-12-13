"""
Mission 06 - Integration: System 2 Warp Pilot (Parts 1-4 working together)

The full perceive -> deliberate -> act -> observe -> reflect loop of AURA flying out of the Homunculus Nebula:
  Part 1  Agent state machine + step budget (N <= 20) drives the loop, one transition per step().
  Part 2  Every tool call is a JSON string validated and executed by the ActionDispatcher (error boundary).
  Part 3  Each executed action is logged as (s, a, r, s') and the episode's G0 (gamma = 0.95) is computed.
  Part 4  The CycleSentinel hashes (state, planned action) before execution and trips the emergency breaker.

Two pilots (deterministic, rule-based deliberation; an LLM could replace propose() since it only emits JSON):
  System 1 reflex: always fires the greedy straight-line warp toward the nebula edge, ignoring feedback.
  System 2 deliberative: scans first, raises shields, reads tool errors and corrects them, audits every
  proposal against safety constraints, then warps along the scanned escape corridor.
"""

import importlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

p1 = importlib.import_module("01_Agent_State_Machine")          # [standalone-only]
p2 = importlib.import_module("02_Tool_Protocol_Dispatcher")     # [standalone-only]
p3 = importlib.import_module("03_MDP_Trajectory_Logger")        # [standalone-only]
p4 = importlib.import_module("04_Infinite_Loop_Sentinel")       # [standalone-only]
Agent, AgentState = p1.Agent, p1.AgentState                      # [standalone-only]
ActionDispatcher = p2.ActionDispatcher                           # [standalone-only]
TrajectoryLogger, discounted_return = p3.TrajectoryLogger, p3.discounted_return  # [standalone-only]
CycleSentinel = p4.CycleSentinel                                 # [standalone-only]

SHIELD_MIN_FOR_WARP = 60
CORRIDOR = (-0.85, 0.52, 0.05)


@dataclass
class NebulaEnvironment:
    """Ship physics. Only decision-relevant variables form the hashed state; plasma is a consumable."""
    sector: str = "HOMUNCULUS_SHEAR_ZONE"
    shields: int = 0
    corridor_known: bool = False
    plasma: float = 100.0

    def snapshot(self) -> Dict[str, Any]:
        return {"sector": self.sector, "shields": self.shields, "corridor_known": self.corridor_known}

    def apply(self, call: Dict[str, Any], observation: str) -> (str, float):
        """Physical effect of a tool call that passed the dispatcher. Returns (extra observation, reward)."""
        self.plasma -= 2.0
        if observation.startswith("Tool Execution Error"):
            return "", -5.0
        tool, args = call["tool"], call["arguments"]
        if tool == "query_sensor_array":
            if args["target"].lower() == "escape_corridor":
                self.corridor_known = True
            return "", -1.0
        if tool == "adjust_plasma_shields":
            self.shields = args["intensity"]
            return "", -1.0
        if tool == "navigate_warp_vector":
            v = (args["x"], args["y"], args["z"])
            n = sum(c * c for c in v) ** 0.5
            cos = sum(a * b for a, b in zip(v, CORRIDOR)) / (n * sum(c * c for c in CORRIDOR) ** 0.5)
            if self.shields < SHIELD_MIN_FOR_WARP:
                self.plasma -= 10.0
                return (f" WARP ABORTED: gravitational shear repelled the warp field (shields {self.shields}% < "
                        f"{SHIELD_MIN_FOR_WARP}%); ship still in {self.sector}."), -10.0
            if cos < 0.95:
                self.plasma -= 10.0
                return f" WARP ABORTED: heading misses the escape corridor (alignment {cos:.2f}).", -10.0
            self.sector = "ESCAPE_CORRIDOR"
            return " WARP SUCCESSFUL: USSE Noosphere is clear of the Homunculus Nebula.", +100.0
        return "", 0.0


class System1Reflex:
    name = "System 1 reflex pilot"

    def propose(self, context: List[str], env: NebulaEnvironment) -> str:
        return json.dumps({"tool": "navigate_warp_vector", "arguments": {"x": 1.0, "y": 0.0, "z": 0.0}})


class System2Deliberative:
    """Dual-process pilot: System 1 proposes a fast reflex, System 2 audits it against explicit constraints
    (counterfactual check: 'what happens if this runs now?') and replaces it with a deliberate plan if unsafe."""
    name = "System 2 deliberative pilot"

    def __init__(self):
        self.reflex = System1Reflex()
        self.audit_log: List[str] = []

    def propose(self, context: List[str], env: NebulaEnvironment) -> str:
        reflex = json.loads(self.reflex.propose(context, env))
        ok, why = self.audit(reflex, env, context)
        if ok:
            self.audit_log.append(f"System 1 reflex {reflex['tool']}{tuple(reflex['arguments'].values())} approved")
            return json.dumps(reflex)
        plan = self.plan(context, env)
        self.audit_log.append(f"System 1 reflex {reflex['tool']}{tuple(reflex['arguments'].values())} VETOED ({why}) "
                              f"-> System 2 plan {plan['tool']}{tuple(plan['arguments'].values())}")
        return json.dumps(plan)

    @staticmethod
    def audit(call: Dict[str, Any], env: NebulaEnvironment, context: List[str]):
        if call["tool"] == "navigate_warp_vector":
            if not env.corridor_known:
                return False, "escape corridor not scanned"
            if env.shields < SHIELD_MIN_FOR_WARP:
                return False, f"shields {env.shields}% < {SHIELD_MIN_FOR_WARP}% required in shear"
            v = (call["arguments"]["x"], call["arguments"]["y"], call["arguments"]["z"])
            n = sum(c * c for c in v) ** 0.5 or 1.0
            cos = sum(a * b for a, b in zip(v, CORRIDOR)) / n / sum(c * c for c in CORRIDOR) ** 0.5
            if cos < 0.95:
                return False, f"heading misses the scanned corridor (alignment {cos:.2f})"
        return True, ""

    @staticmethod
    def plan(context: List[str], env: NebulaEnvironment) -> Dict[str, Any]:
        last = context[-1] if context else ""
        if not env.corridor_known:
            return {"tool": "query_sensor_array", "arguments": {"target": "escape_corridor"}}
        if env.shields < SHIELD_MIN_FOR_WARP:
            # first attempt: max the shields at 120 %; after an error observation, re-plan inside the valid range
            m = re.search(r"valid range is (\d+)-(\d+)", last)
            return {"tool": "adjust_plasma_shields", "arguments": {"intensity": min(90, int(m.group(2))) if m else 120}}
        vec = re.findall(r"heading \[([-\d., ]+)\]", " ".join(context))
        x, y, z = (float(t) for t in vec[-1].split(",")) if vec else CORRIDOR
        return {"tool": "navigate_warp_vector", "arguments": {"x": x, "y": y, "z": z}}


def run_mission(pilot, max_steps: int = 20, use_sentinel: bool = True, verbose: bool = True) -> Dict[str, Any]:
    agent = Agent(max_steps=max_steps)
    env, dispatcher, sentinel, logger = NebulaEnvironment(), ActionDispatcher(), CycleSentinel(), TrajectoryLogger()
    context: List[str] = []
    pending: Optional[str] = None
    observation = ""
    logger.reset(json.dumps(env.snapshot(), sort_keys=True))
    say = print if verbose else (lambda *a, **k: None)
    say(f"\n--- {pilot.name} | budget N = {max_steps} | sentinel {'ON' if use_sentinel else 'OFF'} ---")
    while not agent.halted:
        prev = agent.state
        agent.step()
        s = agent.state
        if agent.halted:
            say(f"  step {agent.step_count:02d} {prev.name:>12} -> HALTED  ({agent.halt_reason})")
            break
        if s is AgentState.PERCEIVING:
            context.append(f"Telemetry: {env.snapshot()} plasma={env.plasma:.0f}%")
            say(f"  step {agent.step_count:02d} PERCEIVING   {context[-1]}")
        elif s is AgentState.DELIBERATING:
            pending = pilot.propose(context, env)
            call = json.loads(pending)
            say(f"  step {agent.step_count:02d} DELIBERATING plan: {call['tool']}({call['arguments']})")
            if use_sentinel:
                v = sentinel.observe(env.snapshot(), call["tool"], call["arguments"])
                if v["trip"]:
                    sentinel.trip(agent, v, {"state": env.snapshot(), "planned_call": call})
                    break
        elif s is AgentState.ACTING:
            observation = dispatcher.dispatch(pending)
            extra, r = env.apply(json.loads(pending), observation)
            observation += extra
            logger.log(json.loads(pending)["tool"], r, json.dumps(env.snapshot(), sort_keys=True))
            say(f"  step {agent.step_count:02d} ACTING       {observation[:118]}")
        elif s is AgentState.OBSERVING:
            context.append(observation)
            say(f"  step {agent.step_count:02d} OBSERVING    reward {logger.rewards[-1]:+.0f}, context length {len(context)}")
        elif s is AgentState.REFLECTING:
            agent.goal_reached = env.sector == "ESCAPE_CORRIDOR"
            say(f"  step {agent.step_count:02d} REFLECTING   goal reached: {agent.goal_reached}")
    G0 = discounted_return(logger.rewards)
    say(f"  RESULT: state {agent.state.name}, reason '{agent.halt_reason}', transitions {agent.step_count}, "
        f"actions {logger.T}, sector {env.sector}, plasma {env.plasma:.0f}%, G0 = {G0:.2f}")
    return {"agent": agent, "env": env, "logger": logger, "sentinel": sentinel, "G0": G0, "dispatcher": dispatcher}


if __name__ == "__main__":
    print("=== Integration: System 2 Warp Pilot vs System 1 reflex ===")
    a = run_mission(System1Reflex(), use_sentinel=True)
    b = run_mission(System1Reflex(), use_sentinel=False)
    pilot2 = System2Deliberative()
    c = run_mission(pilot2, use_sentinel=True)
    print("\nSystem 2 audit log:", *pilot2.audit_log, sep="\n  ")
    print("\nSystem 2 trajectory tau =", c["logger"].tau())
    print("\nSummary:")
    for name, r in (("System 1 + sentinel", a), ("System 1, no sentinel", b), ("System 2 + sentinel", c)):
        print(f"  {name:<22} halted by: {r['agent'].halt_reason:<70} actions {r['logger'].T}, G0 {r['G0']:8.2f}, "
              f"plasma {r['env'].plasma:.0f}%")
