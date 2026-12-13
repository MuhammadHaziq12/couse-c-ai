"""
Mission 08 — Part 2: Communications & Protocol Officer
3-Actor Reflexion Verbal RL & AST Traceback Surgeon (Shinn et al., NeurIPS 2023)

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-08-CYG (Cygnus X-1 & Veil Nebula)
Subsystem 08: ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager
"""

import hashlib
import random
import re
import traceback
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class TracebackParser:
    """Helper utility to extract structured (file, line_number, exception_type, fault_summary) from Python tracebacks."""

    LINE_PATTERN = re.compile(r'File "([^"]+)", line (\d+)')
    EXC_PATTERN = re.compile(r"^([A-Za-z_]\w*(?:Error|Exception|Warning)):\s*(.*)$")

    @classmethod
    def parse(cls, stderr_text: str) -> Dict[str, str]:
        file_name = "unknown.py"
        line_number = "-1"
        exception_type = "RuntimeError"
        fault_summary = stderr_text.strip()

        lines = [ln.strip() for ln in stderr_text.strip().splitlines() if ln.strip()]
        for ln in lines:
            m_loc = cls.LINE_PATTERN.search(ln)
            if m_loc:
                file_name, line_number = m_loc.group(1), m_loc.group(2)
            m_exc = cls.EXC_PATTERN.match(ln)
            if m_exc:
                exception_type, fault_summary = m_exc.group(1), m_exc.group(2)

        return {
            "file": file_name,
            "line_number": line_number,
            "exception_type": exception_type,
            "fault_summary": fault_summary,
        }


class ReflexionSurgeon:
    """
    Implements the 3-Actor Verbal Reinforcement Learning loop (Shinn et al., 2023):
      - Actor (M_a): Generates candidate code patches conditioned on bounded episodic memory.
      - Evaluator (M_e): Executes deterministic unit tests / runtime verification (grounded external oracle).
      - Self-Reflection (M_sr): Translates traceback diagnostics into a natural-language critique r_k
        stored in a sliding episodic buffer capped at Omega = 3, with SHA-256 cycle detection.
    """

    def __init__(self, max_trials: int = 4, buffer_cap: int = 3):
        self.max_trials = max_trials
        self.buffer_cap = buffer_cap
        self.episodic_buffer: List[str] = []
        self.patch_hashes: Set[str] = set()

    def parse_traceback(self, stderr_text: str) -> Dict[str, str]:
        """
        TODO (Protocol Officer): Extract structured diagnostics from a Python traceback string.
        Return {'file': ..., 'line_number': ..., 'exception_type': ..., 'fault_summary': ...}.
        """
        return TracebackParser.parse(stderr_text)

    def generate_verbal_reflection(self, diag: Dict[str, str], failed_code: str) -> str:
        """
        TODO (Protocol Officer): Synthesize a structured natural-language reflection r_k diagnosing
        the root cause and prescribing a concrete code constraint for trial k+1.
        Append r_k to `self.episodic_buffer` while enforcing sliding-window capacity `self.buffer_cap`
        (evicting the oldest reflection when len(self.episodic_buffer) > self.buffer_cap).
        """
        exc = diag.get("exception_type", "Exception")
        line_no = diag.get("line_number", "?")
        summary = diag.get("fault_summary", "")

        if exc == "ZeroDivisionError":
            prescription = "Guard denominator against zero before dividing telemetry flux."
        elif exc == "KeyError":
            prescription = f"Use dict.get() or verify key {summary} exists in telemetry packet."
        elif exc == "IndexError":
            prescription = "Check array bounds before indexing shockwave sample buffer."
        elif exc == "TypeError" and "NoneType" in summary:
            prescription = "Replace missing (None) sensor readings with 0.0 before arithmetic."
        elif exc == "ValueError" and "float" in summary:
            prescription = "Wrap float() parsing of raw telemetry strings in try/except and default to 0.0."
        else:
            prescription = f"Resolve {exc} ({summary}) with explicit input validation."

        reflection = (
            f"[Reflection Line {line_no} | {exc}]: Fault '{summary}'. "
            f"Constraint for next trial: {prescription}"
        )
        self.episodic_buffer.append(reflection)
        if len(self.episodic_buffer) > self.buffer_cap:
            self.episodic_buffer.pop(0)
        return reflection

    def is_duplicate_patch(self, candidate_code: str) -> bool:
        """
        TODO (Protocol Officer): Compute SHA-256 hash of whitespace-normalized `candidate_code`.
        Return True if already seen in `self.patch_hashes`, else record the digest and return False.
        """
        norm = "\n".join(line.strip() for line in candidate_code.strip().splitlines() if line.strip())
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in self.patch_hashes:
            return True
        self.patch_hashes.add(digest)
        return False

    def run_repair_loop(
        self,
        initial_code: str,
        evaluator_fn: Callable[[str], Tuple[bool, str]],
        actor_patch_fn: Callable[[str, List[str]], str],
    ) -> Dict[str, object]:
        """
        TODO (Protocol Officer): Execute up to `self.max_trials` iterations of:
          1. Check if `initial_code` / `current_code` is a duplicate patch via `is_duplicate_patch`.
          2. Evaluate `current_code` via `evaluator_fn(current_code) -> (passed, stderr)`.
          3. If `passed` is True, return a success report dictionary.
          4. Otherwise, parse the traceback (`parse_traceback`), generate a verbal reflection
             (`generate_verbal_reflection`), and synthesize the next candidate patch via
             `actor_patch_fn(current_code, list(self.episodic_buffer))`.
        """
        current_code = initial_code
        history: List[Dict[str, object]] = []

        for trial in range(1, self.max_trials + 1):
            duplicate = self.is_duplicate_patch(current_code)
            if duplicate and trial > 1:
                # SHA-256 cycle guard: the actor re-proposed a patch that already failed -> stop the loop
                history.append({"trial": trial, "passed": False, "duplicate": True,
                                "reflection": "CYCLE_DETECTED: patch already evaluated, repair loop halted"})
                return {"success": False, "trials_used": trial, "final_code": current_code,
                        "episodic_buffer": list(self.episodic_buffer), "history": history,
                        "halt_reason": "CYCLE_DETECTED"}
            passed, stderr = evaluator_fn(current_code)

            if passed:
                history.append({"trial": trial, "passed": True, "duplicate": duplicate, "reflection": "PASS"})
                return {
                    "success": True,
                    "trials_used": trial,
                    "final_code": current_code,
                    "episodic_buffer": list(self.episodic_buffer),
                    "history": history,
                }

            diag = self.parse_traceback(stderr)
            reflection = self.generate_verbal_reflection(diag, current_code)
            history.append(
                {
                    "trial": trial,
                    "passed": False,
                    "duplicate": duplicate,
                    "exception": diag["exception_type"],
                    "reflection": reflection,
                }
            )

            if trial < self.max_trials:
                next_code = actor_patch_fn(current_code, list(self.episodic_buffer))
                current_code = next_code

        return {
            "success": False,
            "trials_used": self.max_trials,
            "final_code": current_code,
            "episodic_buffer": list(self.episodic_buffer),
            "history": history,
        }


# ------------------------------------------------------------------------------ grounded evaluator & actors
def make_test_evaluator(func_name: str, cases: List[Tuple[tuple, Any]], filename: str = "telemetry_parser.py"):
    """Evaluator M_e: really executes the candidate and its unit tests; failures return the REAL traceback."""
    def evaluate(code: str) -> Tuple[bool, str]:
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, filename, "exec"), ns)
            fn = ns[func_name]
            for args, expected in cases:
                got = fn(*args)
                if abs(got - expected) > 1e-9:
                    raise AssertionError(f"{func_name}{args!r} returned {got!r}, expected {expected!r}")
        except Exception:
            tb = traceback.format_exc()
            return False, tb
        return True, ""
    return evaluate


REWRITES = {  # what a code-writing actor does for a given diagnosis (deterministic stand-in for an LLM)
    "ZeroDivisionError": (r"^(\s*)return (.+?) / (.+)$", r"\1return ((\2) / (\3)) if (\3) else 0.0"),
    "KeyError": (r"(\w+)\[('\w+')\]", r"\1.get(\2, 0.0)"),
    "IndexError": (r"(\w+)\[(\w+)\]", r"(\1[\2] if \2 < len(\1) else 0.0)"),
    "TypeError": (r"for (\w+) in (\w+)", r"for \1 in (0.0 if _v is None else _v for _v in \2)"),
    "ValueError": (r"float\((\w+)\)", r"_safe_float(\1)"),
}
SAFE_FLOAT = "def _safe_float(x):\n    try:\n        return float(x)\n    except (TypeError, ValueError):\n        return 0.0\n"


def apply_rewrite(code: str, exc: str, summary: str = "") -> str:
    pat, rep = REWRITES[exc]
    if exc == "KeyError" and summary:                    # fix exactly the missing key, everywhere
        key = summary.strip("'\" ")
        return re.sub(rf"(\w+)\['{re.escape(key)}'\]", rf"\1.get('{key}', 0.0)", code)
    new = re.sub(pat, rep, code, count=1, flags=re.M)
    if exc == "ValueError" and "_safe_float" in new and "def _safe_float" not in new:
        new = SAFE_FLOAT + new
    return new


def grounded_actor(code: str, reflections: List[str]) -> str:
    """Actor M_a conditioned on the latest reflection, which names the exception from the real traceback."""
    m = re.search(r"\| (\w+)\]: Fault '(.*?)'\.", reflections[-1]) if reflections else None
    exc, summary = (m.group(1), m.group(2)) if m else ("", "")
    return apply_rewrite(code, exc, summary) if exc in REWRITES else code


def make_intrinsic_actor(seed: int = 0):
    """Ablation (Huang et al., 2023): self-correction WITHOUT the external oracle's traceback -
    the actor only knows 'something is wrong' and guesses which repair to apply."""
    rng = random.Random(seed)
    def actor(code: str, reflections: List[str]) -> str:
        return apply_rewrite(code, rng.choice(sorted(REWRITES)))
    return actor


BUG_SUITE = {
    "flux_rate": ("def flux_rate(packet):\n    return packet['flux'] / packet['window']\n",
                  [(({"flux": 8.0, "window": 2.0},), 4.0), (({"flux": 8.0, "window": 0},), 0.0), (({"window": 2.0},), 0.0)]),
    "mean_burst": ("def mean_burst(xs):\n    total = 0.0\n    for x in xs:\n        total += x\n    return total / len(xs)\n",
                   [(([1.0, 3.0],), 2.0), (([],), 0.0)]),
    "sample_at": ("def sample_at(buf, i):\n    return buf[i] * 2.0\n", [(([1.0, 2.0], 1), 4.0), (([1.0], 5), 0.0)]),
    "sum_readings": ("def sum_readings(rs):\n    total = 0.0\n    for r in rs:\n        total += r\n    return total\n",
                     [(([1.0, 2.0],), 3.0), (([1.0, None, 2.0],), 3.0)]),
    "parse_gain": ("def parse_gain(raw):\n    return float(raw) * 1.5\n", [(("2",), 3.0), (("N/A",), 0.0)]),
    "shield_ratio": ("def shield_ratio(cfg):\n    return cfg['shield'] / cfg['flux']\n",
                     [(({"shield": 3.0, "flux": 1.5},), 2.0), (({"flux": 2.0},), 0.0), (({"shield": 1.0, "flux": 0},), 0.0)]),
}


def run_bug_suite(actor_factory, max_trials: int = 5) -> List[Dict[str, Any]]:
    rows = []
    for name, (code, cases) in BUG_SUITE.items():
        surgeon = ReflexionSurgeon(max_trials=max_trials, buffer_cap=3)
        rep = surgeon.run_repair_loop(code, make_test_evaluator(name, cases), actor_factory())
        rows.append({"bug": name, "success": rep["success"], "trials": rep["trials_used"],
                     "halt": rep.get("halt_reason", "PASS" if rep["success"] else "MAX_TRIALS"),
                     "exceptions": [h.get("exception") for h in rep["history"] if h.get("exception")]})
    return rows


# ==============================================================================
# Verification Harness for Part 2 (Communications & Protocol Officer)
# ==============================================================================
if __name__ == "__main__":
    print("=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===")

    surgeon = ReflexionSurgeon(max_trials=4, buffer_cap=3)

    BUGGY_CODE_V1 = """
def normalize_xray_flux(packet):
    return packet['flux'] / packet['window_sec']
"""

    PATCH_V2 = """
def normalize_xray_flux(packet):
    if packet['window_sec'] == 0:
        return 0.0
    return packet['flux'] / packet['window_sec']
"""

    PATCH_V3 = """
def normalize_xray_flux(packet):
    flux = packet.get('flux', 0.0)
    window = packet.get('window_sec', 1.0)
    if window == 0:
        return 0.0
    return flux / window
"""

    def mock_unit_test_evaluator(code_str: str) -> Tuple[bool, str]:
        if "packet.get('flux'" not in code_str and "if packet['window_sec'] == 0" not in code_str:
            return (
                False,
                'Traceback (most recent call last):\n'
                '  File "telemetry_parser.py", line 3, in normalize_xray_flux\n'
                'ZeroDivisionError: division by zero when window_sec=0',
            )
        if "packet.get('flux'" not in code_str:
            return (
                False,
                'Traceback (most recent call last):\n'
                '  File "telemetry_parser.py", line 5, in normalize_xray_flux\n'
                "KeyError: 'flux'",
            )
        return True, ""

    def mock_actor(curr_code: str, reflections: List[str]) -> str:
        latest = reflections[-1] if reflections else ""
        if "ZeroDivisionError" in latest:
            return PATCH_V2
        if "KeyError" in latest:
            return PATCH_V3
        return curr_code

    report = surgeon.run_repair_loop(BUGGY_CODE_V1, mock_unit_test_evaluator, mock_actor)
    print(f"Repair Success: {report['success']} in {report['trials_used']} trials")
    for step in report["history"]:  # type: ignore[union-attr]
        print(f"  Trial {step['trial']}: passed={step['passed']} | {step['reflection']}")

    assert report["success"] is True and report["trials_used"] == 3
    assert surgeon.is_duplicate_patch(PATCH_V3) is True, "Duplicate patch SHA-256 guard failed!"

    # --- real tracebacks from executed unit tests -----------------------------------------------------
    ok, tb = make_test_evaluator("flux_rate", BUG_SUITE["flux_rate"][1])(BUG_SUITE["flux_rate"][0])
    print("\nReal traceback parsed:", ReflexionSurgeon().parse_traceback(tb))

    print("\nBug suite (6 faulty telemetry functions, unit tests executed for real, max 5 trials):")
    print(f"  {'bug':<14}{'grounded Reflexion':<34}{'intrinsic self-correction (no traceback)'}")
    g_rows = run_bug_suite(lambda: grounded_actor)
    i_rows = run_bug_suite(lambda: make_intrinsic_actor(seed=1))
    for g, i in zip(g_rows, i_rows):
        g_txt = f"{'PASS' if g['success'] else g['halt']} in {g['trials']} trials"
        i_txt = f"{'PASS' if i['success'] else i['halt']} in {i['trials']} trials"
        print(f"  {g['bug']:<14}{g_txt:<34}{i_txt}")
    gs, is_ = sum(r["success"] for r in g_rows), sum(r["success"] for r in i_rows)
    print(f"  solved: grounded {gs}/6, intrinsic {is_}/6; intrinsic loops stopped by the SHA-256 cycle guard: "
          f"{sum(r['halt'] == 'CYCLE_DETECTED' for r in i_rows)}")
    assert gs == 6
    seeds = [sum(r["success"] for r in run_bug_suite(lambda sd=sd: make_intrinsic_actor(seed=sd))) for sd in range(20)]
    print(f"  intrinsic over 20 random seeds: mean {sum(seeds) / 20:.2f}/6 solved (min {min(seeds)}, max {max(seeds)})")

    cyc = ReflexionSurgeon(max_trials=6).run_repair_loop(BUGGY_CODE_V1, mock_unit_test_evaluator,
                                                         lambda c, r: BUGGY_CODE_V1 + "\n")
    print("actor that re-submits the same patch:", cyc["halt_reason"], "after", cyc["trials_used"], "trials")
    assert cyc["halt_reason"] == "CYCLE_DETECTED" and cyc["trials_used"] == 2
    print("[OK] Part 2 (Communications & Protocol Officer) verification passed.")
