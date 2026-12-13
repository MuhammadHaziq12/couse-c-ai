"""
Mission 06 - Part 1: Systems Architect (Lead Engineer)
Native Python Agent State Machine Core with a hard step budget (no agent framework, standard library only).

Transition graph (exactly one transition per call to step()):
    IDLE -> PERCEIVING -> DELIBERATING -> ACTING -> OBSERVING -> REFLECTING
    REFLECTING -> DELIBERATING   (loop: the goal is not reached yet)
    REFLECTING -> HALTED         (terminal: goal reached or halt requested)
Budget: at most N <= 20 transitions. A step() call that would make the step count exceed N forces HALTED.
HALTED is absorbing: further step() calls change nothing.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

MAX_STEP_BUDGET = 20


class AgentState(Enum):
    IDLE = "IDLE"
    PERCEIVING = "PERCEIVING"
    DELIBERATING = "DELIBERATING"
    ACTING = "ACTING"
    OBSERVING = "OBSERVING"
    REFLECTING = "REFLECTING"
    HALTED = "HALTED"


# The only legal edges of the graph (used to validate every transition)
ALLOWED_TRANSITIONS: Dict[AgentState, frozenset] = {
    AgentState.IDLE: frozenset({AgentState.PERCEIVING}),
    AgentState.PERCEIVING: frozenset({AgentState.DELIBERATING}),
    AgentState.DELIBERATING: frozenset({AgentState.ACTING}),
    AgentState.ACTING: frozenset({AgentState.OBSERVING}),
    AgentState.OBSERVING: frozenset({AgentState.REFLECTING}),
    AgentState.REFLECTING: frozenset({AgentState.DELIBERATING, AgentState.HALTED}),
    AgentState.HALTED: frozenset(),
}


class IllegalTransitionError(RuntimeError):
    pass


@dataclass
class Agent:
    name: str = "AURA"
    max_steps: int = MAX_STEP_BUDGET
    state: AgentState = AgentState.IDLE
    step_count: int = 0
    goal_reached: bool = False                  # set by the REFLECTING phase of the controller
    halt_requested: bool = False                # set by guardrails (e.g. the cycle tripwire)
    halt_reason: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    verbose: bool = False

    def __post_init__(self):
        if not isinstance(self.max_steps, int) or not 1 <= self.max_steps <= MAX_STEP_BUDGET:
            raise ValueError(f"max_steps must be an integer in [1, {MAX_STEP_BUDGET}], got {self.max_steps!r}")

    # -- helpers
    @property
    def halted(self) -> bool:
        return self.state is AgentState.HALTED

    def _next_state(self) -> AgentState:
        if self.state is AgentState.REFLECTING:
            return AgentState.HALTED if (self.goal_reached or self.halt_requested) else AgentState.DELIBERATING
        if self.state is AgentState.HALTED:
            return AgentState.HALTED
        return next(iter(ALLOWED_TRANSITIONS[self.state]))

    def _record(self, prev: AgentState, new: AgentState, note: str):
        self.history.append({"step": self.step_count, "from": prev.name, "to": new.name, "note": note})
        if self.verbose:
            print(f"  step {self.step_count:02d}: {prev.name:<12} -> {new.name:<12} {note}")

    def force_halt(self, reason: str):
        """Emergency stop from any state (used by the budget and by the guardrail sentinel)."""
        if self.halted:
            return
        prev = self.state
        self.state, self.halt_reason, self.halt_requested = AgentState.HALTED, reason, True
        self._record(prev, AgentState.HALTED, f"[FORCED HALT] {reason}")

    # -- 3. the step transition function
    def step(self) -> AgentState:
        """Execute exactly one state transition and return the new state."""
        if self.halted:
            return self.state                                   # absorbing terminal state
        if self.step_count + 1 > self.max_steps:                # 4. step budget N <= 20
            self.force_halt(f"step budget exhausted ({self.step_count}/{self.max_steps} transitions used)")
            return self.state
        if self.halt_requested and self.state is not AgentState.REFLECTING:
            self.force_halt(self.halt_reason or "halt requested")
            return self.state
        prev, new = self.state, self._next_state()
        if new not in ALLOWED_TRANSITIONS[prev]:
            raise IllegalTransitionError(f"{prev.name} -> {new.name} is not an edge of the state graph")
        self.step_count += 1
        self.state = new
        if new is AgentState.HALTED:
            self.halt_reason = "goal reached" if self.goal_reached else (self.halt_reason or "halt requested")
        self._record(prev, new, "")
        return self.state


if __name__ == "__main__":
    print("=== Part 1: Agent State Machine ===")
    print("States:", [s.name for s in AgentState])

    print("\nDemo A - two deliberation cycles, then the goal is reached:")
    a = Agent(max_steps=20, verbose=True)
    while not a.halted:
        a.step()
        if a.state is AgentState.REFLECTING and sum(h["to"] == "REFLECTING" for h in a.history) == 2:
            a.goal_reached = True
    print(f"-> HALTED after {a.step_count} transitions, reason: {a.halt_reason}")

    print("\nDemo B - goal never reached, budget N = 20, step() called 25 times:")
    b = Agent(max_steps=20)
    for _ in range(25):
        b.step()
    print(f"-> state {b.state.name}, transitions executed {b.step_count}, reason: {b.halt_reason}")
    print("   last 3 history entries:", b.history[-3:])

    try:
        Agent(max_steps=50)
    except ValueError as e:
        print(f"\nDemo C - budget above the cap is rejected: {e}")
