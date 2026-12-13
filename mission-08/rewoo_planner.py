"""
Mission 08 — Part 1: Systems Architect (Lead Engineer)
ReWOO (Reasoning Without Observation) Decoupled DAG Planner, Worker & Token Profiler

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula)
Subsystem 08: ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

_TOKEN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Deterministic word/punctuation token count (a stand-in for a BPE tokenizer, about 1.3 tokens per word)."""
    return len(_TOKEN.findall(text))


@dataclass
class PlanStep:
    """Represents a single symbolic node #E_i = ToolName[raw_arg] in a ReWOO DAG."""
    var_name: str
    plan_desc: str
    tool_name: str
    raw_arg: str
    dependencies: List[str] = field(default_factory=list)


class ReWOOEngine:
    """
    Implements the 3-stage ReWOO (Reasoning Without Observation) paradigm (Xu et al., 2023):
      1. Planner (P): Emits a complete symbolic execution graph (#E1, #E2, ..., #EK) in one LLM call.
      2. Worker (E): Resolves #E variable dependencies in topological levels and executes tools.
      3. Solver (S): Synthesizes final output from resolved evidence in a single final LLM call.
    Also supports dynamic fallback re-planning when a tool emits a runtime sensor fault (e.g. ERR_CORONA_SPIKE).
    """

    VAR_PATTERN = re.compile(r"#E\d+\b")

    def __init__(self, tools: Dict[str, Callable[[str], str]]):
        self.tools = tools
        self.last_trace: List[Dict[str, object]] = []

    @classmethod
    def substitute(cls, raw_arg: str, evidence: Dict[str, str]) -> str:
        """Replace every #E<k> token by its resolved evidence. Whole-token match, so '#E1' never
        corrupts '#E12' (plain str.replace in evidence order would)."""
        return cls.VAR_PATTERN.sub(lambda m: evidence.get(m.group(0), m.group(0)), raw_arg)

    def parse_blueprint(self, blueprint_text: str) -> List[Tuple[str, str, str, str]]:
        """
        TODO (Systems Architect): Parse a ReWOO blueprint containing lines formatted as:
            Plan: <reasoning>
            #E1 = ToolName[argument_string_possibly_referencing_#E_vars]
        Return a list of tuples: (var_name, plan_desc, tool_name, raw_arg).
        """
        steps: List[Tuple[str, str, str, str]] = []
        current_plan = ""
        for line in blueprint_text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("Plan:"):
                current_plan = line[len("Plan:") :].strip()
            elif line.startswith("#E"):
                match = re.match(r"^(#E\d+)\s*=\s*(\w+)\[(.*)\]$", line)
                if match:
                    var_name, tool_name, raw_arg = match.groups()
                    steps.append((var_name, current_plan, tool_name, raw_arg))
        return steps

    def to_plan_steps(self, steps: List[Tuple[str, str, str, str]]) -> List[PlanStep]:
        """Converts parsed 4-tuples into structured PlanStep nodes with extracted #E dependencies."""
        plan_nodes: List[PlanStep] = []
        for var_name, plan_desc, tool_name, raw_arg in steps:
            deps = sorted(set(self.VAR_PATTERN.findall(raw_arg)), key=lambda v: int(v[2:]))
            plan_nodes.append(
                PlanStep(
                    var_name=var_name,
                    plan_desc=plan_desc,
                    tool_name=tool_name,
                    raw_arg=raw_arg,
                    dependencies=deps,
                )
            )
        return plan_nodes

    def build_dependency_levels(self, steps: List[Tuple[str, str, str, str]]) -> List[List[str]]:
        """
        TODO (Systems Architect): Group step variable names (#E1, #E2, ...) into topological
        execution levels so that independent tool calls in the same level can execute concurrently.
        Raise ValueError if an unresolvable or cyclic dependency is detected.
        """
        remaining: Dict[str, Set[str]] = {}
        order_index: Dict[str, int] = {}

        defined = [s[0] for s in steps]
        if len(defined) != len(set(defined)):
            raise ValueError(f"Duplicate evidence variable in ReWOO plan: {defined}")
        for idx, (var_name, _, _, raw_arg) in enumerate(steps):
            deps = set(self.VAR_PATTERN.findall(raw_arg))
            if var_name in deps:
                raise ValueError(f"{var_name} depends on itself")
            unknown = deps - set(defined)
            if unknown:
                raise ValueError(f"{var_name} references undefined evidence {sorted(unknown)}")
            remaining[var_name] = deps
            order_index[var_name] = idx

        resolved: Set[str] = set()
        levels: List[List[str]] = []

        while remaining:
            ready = [
                var
                for var, deps in remaining.items()
                if deps.issubset(resolved)
            ]
            if not ready:
                raise ValueError(f"Cyclic or unresolved variable dependency in ReWOO DAG: {remaining}")
            ready.sort(key=lambda v: order_index[v])
            levels.append(ready)
            for var in ready:
                resolved.add(var)
                del remaining[var]

        return levels

    def execute_dag(
        self,
        steps: List[Tuple[str, str, str, str]],
        fallback_replan_fn: Optional[Callable[[str, str], str]] = None,
        parallel: bool = False,
    ) -> Dict[str, str]:
        """
        TODO (Systems Architect): Resolve variable placeholders (#E1, #E2, ...) in tool arguments
        and execute each tool in topological level order, storing outputs in an evidence dictionary.
        If a tool output contains 'ERR_' and `fallback_replan_fn` is provided, invoke
        `fallback_replan_fn(var_name, error_output)` to recover gracefully.
        """
        step_lookup: Dict[str, Tuple[str, str, str, str]] = {s[0]: s for s in steps}
        levels = self.build_dependency_levels(steps)
        evidence: Dict[str, str] = {}
        self.last_trace = []

        def run_one(var_name: str) -> Tuple[str, str, str, float]:
            _, _, tool_name, raw_arg = step_lookup[var_name]
            if tool_name not in self.tools:
                raise KeyError(f"Unknown tool '{tool_name}' referenced in step {var_name}")
            resolved_arg = self.substitute(raw_arg, evidence)
            t0 = time.perf_counter()
            output = self.tools[tool_name](resolved_arg)
            return var_name, resolved_arg, output, time.perf_counter() - t0

        for depth, level in enumerate(levels):
            if parallel and len(level) > 1:          # independent calls of one level run concurrently
                with ThreadPoolExecutor(max_workers=len(level)) as pool:
                    results = list(pool.map(run_one, level))
            else:
                results = [run_one(v) for v in level]
            for var_name, resolved_arg, output, dt in results:
                replanned = False
                if "ERR_" in output and fallback_replan_fn is not None:
                    output = fallback_replan_fn(var_name, output)
                    replanned = True
                evidence[var_name] = output
                self.last_trace.append({"level": depth, "var": var_name, "arg": resolved_arg, "output": output,
                                        "seconds": round(dt, 4), "replanned": replanned})
        return evidence

    def solve_prompt(self, task: str, steps, evidence: Dict[str, str]) -> str:
        """Solver (S) input: the task, the plan and all evidence, assembled once."""
        lines = [f"Task: {task}"]
        for var, plan, tool, arg in steps:
            lines.append(f"Plan: {plan}\n{var} = {tool}[{arg}] -> {evidence.get(var, '?')}")
        return "\n".join(lines) + "\nAnswer:"

    @staticmethod
    def measured_prompt_tokens(task_prompt: str, steps, evidence: Dict[str, str]) -> Dict[str, int]:
        """Builds the ACTUAL prompts both paradigms would send for this executed task and counts their tokens.
        ReAct: call t re-sends the prompt plus every earlier Thought/Action/Observation (K calls).
        ReWOO: one Planner call (prompt) + one Solver call (prompt + plan + evidence)."""
        react, prefix = 0, task_prompt
        for var, plan, tool, arg in steps:
            react += count_tokens(prefix)
            prefix += f"\nThought: {plan}\nAction: {tool}[{arg}]\nObservation: {evidence[var]}"
        plan_text = "\n".join(f"Plan: {p}\n{v} = {t}[{a}]" for v, p, t, a in steps)
        rewoo = count_tokens(task_prompt) + count_tokens(task_prompt + "\n" + plan_text + "\n" +
                                                         "\n".join(f"{v} -> {evidence[v]}" for v, *_ in steps))
        return {"react_tokens": react, "rewoo_tokens": rewoo,
                "savings_pct": round(100 * (react - rewoo) / react, 2) if react else 0.0}

    @staticmethod
    def compare_token_cost(
        k_steps: int,
        base_tokens: int,
        step_tokens: int,
        obs_tokens: int,
    ) -> Dict[str, float]:
        """
        TODO (Systems Architect): Compute theoretical cumulative input token cost for K-step ReAct vs. ReWOO:
          C_ReAct = sum_{t=1..K} (base_tokens + (t - 1) * (step_tokens + obs_tokens))
                  = K * base_tokens + (K * (K - 1) // 2) * (step_tokens + obs_tokens)
          C_ReWOO = 2 * base_tokens + K * (step_tokens + obs_tokens)
        Return {'react_tokens': ..., 'rewoo_tokens': ..., 'savings_pct': ..., 'speedup_ratio': ...}.
        """
        per_turn_growth = step_tokens + obs_tokens
        react_tokens = sum(base_tokens + (t - 1) * per_turn_growth for t in range(1, k_steps + 1))
        rewoo_tokens = 2 * base_tokens + k_steps * per_turn_growth
        savings_pct = ((react_tokens - rewoo_tokens) / react_tokens) * 100.0 if react_tokens > 0 else 0.0
        speedup_ratio = react_tokens / rewoo_tokens if rewoo_tokens > 0 else 1.0
        return {
            "react_tokens": float(react_tokens),
            "rewoo_tokens": float(rewoo_tokens),
            "savings_pct": round(savings_pct, 2),
            "speedup_ratio": round(speedup_ratio, 2),
        }


# ==============================================================================
# Verification Harness for Part 1 (Systems Architect)
# ==============================================================================
if __name__ == "__main__":
    import time
    print("=== Subsystem 08 (Part 1): ReWOO DAG Planner & Token Profiler Verification ===")

    BLUEPRINT = """
    Plan: Scan Cygnus X-1 hard X-ray flare flux from primary telemetry array.
    #E1 = TelemetryScan[Cygnus_X1_Corona_Sector_08]
    Plan: Measure Veil Nebula shockwave plasma density in parallel.
    #E2 = PlasmaProbe[Veil_Nebula_Shock_Front]
    Plan: Compute Hohmann escape burn vector combining X-ray flux #E1 and plasma density #E2.
    #E3 = HohmannCalc[flux=#E1, density=#E2]
    Plan: Modulate deflector shield harmonics for burn trajectory #E3.
    #E4 = ShieldModulate[vector=#E3]
    """

    mock_tools: Dict[str, Callable[[str], str]] = {
        "TelemetryScan": lambda arg: f"XRayFlux({arg})=4.2e37_erg/s",
        "PlasmaProbe": lambda arg: f"IonDensity({arg})=14.8_cm^-3",
        "HohmannCalc": lambda arg: f"DeltaV({arg})=18.4_km/s",
        "ShieldModulate": lambda arg: f"HarmonicLock({arg})=STABLE",
    }

    engine = ReWOOEngine(mock_tools)
    steps = engine.parse_blueprint(BLUEPRINT)
    levels = engine.build_dependency_levels(steps)
    evidence = engine.execute_dag(steps)

    print(f"Parsed Steps ({len(steps)}): {[s[0] for s in steps]}")
    print(f"Topological Parallel Execution Levels: {levels}")
    for k, v in evidence.items():
        print(f"  {k} -> {v}")

    assert levels == [["#E1", "#E2"], ["#E3"], ["#E4"]], f"Unexpected DAG levels: {levels}"
    assert "4.2e37_erg/s" in evidence["#E3"] and "14.8_cm^-3" in evidence["#E3"]
    assert evidence["#E4"].startswith("HarmonicLock(vector=DeltaV(")

    print("\n--- ReAct vs. ReWOO Cumulative Input Token Benchmark (L0=1200, L_step=120, L_obs=280) ---")
    for k in (3, 5, 8):
        metrics = ReWOOEngine.compare_token_cost(k_steps=k, base_tokens=1200, step_tokens=120, obs_tokens=280)
        print(
            f"  K={k} tools | ReAct={int(metrics['react_tokens']):6d} tok | "
            f"ReWOO={int(metrics['rewoo_tokens']):5d} tok | "
            f"Savings={metrics['savings_pct']:5.2f}% ({metrics['speedup_ratio']:.2f}x)"
        )

    m5 = ReWOOEngine.compare_token_cost(5, 1200, 120, 280)
    assert m5["react_tokens"] == 10000.0 and m5["rewoo_tokens"] == 4400.0

    # --- extra checks -------------------------------------------------------------------------------
    many = "\n".join([f"#E{i} = Echo[v{i}]" for i in range(1, 13)] + ["#E13 = Echo[#E1 and #E12]"])
    ev = ReWOOEngine({"Echo": lambda a: f"<{a}>"}).execute_dag(ReWOOEngine({}).parse_blueprint(many))
    print("#E1 vs #E12 substitution:", ev["#E13"])
    assert ev["#E13"] == "<<v1> and <v12>>", "whole-token substitution failed"

    for bad in ("#E1 = Echo[#E2]\n#E2 = Echo[#E1]", "#E1 = Echo[#E7]"):
        try:
            engine.build_dependency_levels(engine.parse_blueprint(bad))
            raise AssertionError("invalid DAG accepted")
        except ValueError as e:
            print("rejected invalid DAG:", e)

    slow = {k: (lambda f: (lambda a: (time.sleep(0.2), f(a))[1]))(f) for k, f in mock_tools.items()}
    e2 = ReWOOEngine(slow)
    t0 = time.perf_counter(); e2.execute_dag(steps, parallel=False); seq = time.perf_counter() - t0
    t0 = time.perf_counter(); e2.execute_dag(steps, parallel=True); par = time.perf_counter() - t0
    print(f"wall-clock with 0.2 s tools: sequential {seq:.2f} s, level-parallel {par:.2f} s ({seq / par:.2f}x)")
    assert par < seq

    faulty = dict(mock_tools, PlasmaProbe=lambda a: "ERR_CORONA_SPIKE: probe saturated")
    ev = ReWOOEngine(faulty).execute_dag(steps, fallback_replan_fn=lambda v, err: "IonDensity(backup_probe)=15.1_cm^-3")
    print("fallback re-plan on ERR_ ->", ev["#E2"], "| downstream:", ev["#E3"][:60])
    assert "backup_probe" in ev["#E3"]

    measured = ReWOOEngine.measured_prompt_tokens("You are AURA. Plan an escape burn from Cygnus X-1. " * 20, steps, evidence)
    print("measured prompt tokens for this 4-step task:", measured)
    print("[OK] Part 1 (Systems Architect) verification passed.")
