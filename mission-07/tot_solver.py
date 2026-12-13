"""
Mission 07 — Part 1: Systems Architect (Lead Engineer)
Tree-of-Thoughts (ToT) Breadth-First Beam Search & Depth-First Backtracking Solver

Starship Operational Unit: USSE Noosphere Bridge Crew
Sector: SEC-07-SGR (Sagittarius A* Supermassive Black Hole)
Subsystem 07: Gravitational Search Horizon & Process Reward Evaluator

Compute budget: one "expansion" = one evaluator call on one generated child thought. Both searches stop
creating children as soon as expansion_count >= max_expansions (strict, never exceeded).
Scoring: cumulative_score = min over the path (weakest-link, the same reduction as PRM(min) in Part 3).
Optional is_goal_fn(node) -> bool lets a search recognise a solved state: BFS then prefers goal nodes and
DFS stops as soon as one is found (no budget is wasted after success).
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class ThoughtNode:
    """Represents a discrete semantic reasoning step z_t in a Tree-of-Thoughts."""
    state: str
    depth: int = 0
    step_score: float = 1.0
    cumulative_score: float = 1.0
    parent: Optional["ThoughtNode"] = None
    children: List["ThoughtNode"] = field(default_factory=list)
    is_pruned: bool = False
    is_goal: bool = False

    def add_child(self, child_state: str, step_score: float) -> "ThoughtNode":
        """Creates and attaches a child ThoughtNode, inheriting minimum-link cumulative score."""
        child = ThoughtNode(
            state=child_state,
            depth=self.depth + 1,
            step_score=step_score,
            cumulative_score=min(self.cumulative_score, step_score),
            parent=self,
        )
        self.children.append(child)
        return child

    def get_trajectory(self) -> List[str]:
        """Reconstructs the full chain of thoughts [z_0, z_1, ..., z_t] from root to this node."""
        path: List[str] = []
        curr: Optional[ThoughtNode] = self
        while curr is not None:
            path.append(curr.state)
            curr = curr.parent
        return list(reversed(path))

    def __repr__(self) -> str:  # keep printing of trees short (no recursive children dump)
        return f"ThoughtNode(depth={self.depth}, score={self.cumulative_score:.2f}, state={self.state[:40]!r})"


def _better(a: ThoughtNode, b: ThoughtNode) -> bool:
    """Ranking for the returned node: goal first, then deeper, then higher weakest-link score."""
    return (a.is_goal, a.depth, a.cumulative_score) > (b.is_goal, b.depth, b.cumulative_score)


class TreeOfThoughtsSolver:
    """
    Executes deliberate System 2 Tree-of-Thoughts search under a strict inference compute budget.
    Supports both ToT-BFS (Beam Search of width B) and ToT-DFS (Chronological Backtracking).
    """

    def __init__(self, max_expansions: int = 16, beam_width: int = 2, prune_threshold: float = 0.45):
        if max_expansions < 1 or beam_width < 1:
            raise ValueError("max_expansions and beam_width must be >= 1")
        self.max_expansions = max_expansions
        self.beam_width = beam_width
        self.prune_threshold = prune_threshold
        self.expansion_count = 0
        self.pruned_count = 0
        self.backtrack_count = 0

    def _reset(self):
        self.expansion_count = self.pruned_count = self.backtrack_count = 0

    def _budget_left(self) -> bool:
        return self.expansion_count < self.max_expansions

    def _expand(self, node, generator_fn, evaluator_fn, is_goal_fn) -> List[ThoughtNode]:
        """Generate, score and attach children of `node` within the budget; return the non-pruned ones."""
        valid: List[ThoughtNode] = []
        for thought_str in generator_fn(node):
            if not self._budget_left():
                break
            self.expansion_count += 1
            score = float(evaluator_fn(thought_str))
            child = node.add_child(thought_str, score)
            if score < self.prune_threshold:
                child.is_pruned = True
                self.pruned_count += 1
                continue
            child.is_goal = bool(is_goal_fn(child)) if is_goal_fn else False
            valid.append(child)
        return valid

    def bfs_beam_search(
        self,
        root: ThoughtNode,
        generator_fn: Callable[[ThoughtNode], List[str]],
        evaluator_fn: Callable[[str], float],
        max_depth: int = 3,
        is_goal_fn: Optional[Callable[[ThoughtNode], bool]] = None,
    ) -> ThoughtNode:
        """ToT-BFS: keep the best `beam_width` non-pruned nodes per depth (ranked by weakest-link score,
        then step score). Returns the best goal node if one was found, else the deepest/highest-scoring node."""
        self._reset()
        beam: List[ThoughtNode] = [root]
        best_node: ThoughtNode = root
        for _ in range(max_depth):
            candidates: List[ThoughtNode] = []
            for node in beam:
                if not self._budget_left():
                    break
                candidates += self._expand(node, generator_fn, evaluator_fn, is_goal_fn)
            for c in candidates:
                if _better(c, best_node):
                    best_node = c
            if not candidates or not self._budget_left():
                break
            candidates.sort(key=lambda c: (c.cumulative_score, c.step_score), reverse=True)
            beam = [c for c in candidates if not c.is_goal][: self.beam_width]   # goals are finished
            if not beam:
                break
        return best_node

    def dfs_backtrack_search(
        self,
        root: ThoughtNode,
        generator_fn: Callable[[ThoughtNode], List[str]],
        evaluator_fn: Callable[[str], float],
        max_depth: int = 3,
        is_goal_fn: Optional[Callable[[ThoughtNode], bool]] = None,
    ) -> ThoughtNode:
        """ToT-DFS: always descend into the highest-scoring valid child; when a node has no valid child
        (all pruned below threshold) or is a dead end at max_depth, chronologically backtrack to the
        parent's next-best child. Stops on the first goal or when the budget is exhausted."""
        self._reset()
        best_node: ThoughtNode = root
        found = False

        def _dfs(node: ThoughtNode) -> None:
            nonlocal best_node, found
            if _better(node, best_node):
                best_node = node
            if node.is_goal:
                found = True
                return
            if node.depth >= max_depth or not self._budget_left():
                return
            children = self._expand(node, generator_fn, evaluator_fn, is_goal_fn)
            children.sort(key=lambda c: (c.is_goal, c.step_score), reverse=True)
            for child in children:
                if found:
                    return
                _dfs(child)
                if found:
                    return
                self.backtrack_count += 1           # child subtree exhausted without a goal -> backtrack

        _dfs(root)
        return best_node


# ==============================================================================
# Verification Harness for Part 1 (Systems Architect)
# ==============================================================================
if __name__ == "__main__":
    print("=== Subsystem 07 (Part 1): Tree-of-Thoughts Solver Verification ===")

    # Mock Sagittarius A* 24-Vector Thruster Synthesis Tree
    MOCK_BRANCHES = {
        "Prompt: Synthesize 24.0 km/s from [4, 9, 10, 13]": [
            "Step 1A: 13 - 9 = 4 (Remaining: [4, 4, 10]) [VALID]",
            "Step 1B: 10 + 13 = 23 (Remaining: [4, 9, 23]) [DEAD-END]",
        ],
        "Step 1A: 13 - 9 = 4 (Remaining: [4, 4, 10]) [VALID]": [
            "Step 2A: 10 - 4 = 6 (Remaining: [4, 6]) [OPTIMAL]",
            "Step 2B: 4 + 4 = 8 (Remaining: [8, 10]) [DEAD-END]",
        ],
        "Step 2A: 10 - 4 = 6 (Remaining: [4, 6]) [OPTIMAL]": [
            "Step 3A: 4 * 6 = 24.0 km/s -> Escape Geodesic Locked! [GOAL]",
        ],
    }

    def mock_generator(node: ThoughtNode) -> List[str]:
        return MOCK_BRANCHES.get(node.state, [])

    def mock_evaluator(thought: str) -> float:
        if "[GOAL]" in thought:
            return 0.98
        if "[OPTIMAL]" in thought:
            return 0.92
        if "[VALID]" in thought:
            return 0.85
        return 0.25  # Dead-end branch below prune_threshold

    solver = TreeOfThoughtsSolver(max_expansions=12, beam_width=2, prune_threshold=0.45)

    root_bfs = ThoughtNode("Prompt: Synthesize 24.0 km/s from [4, 9, 10, 13]")
    best_bfs = solver.bfs_beam_search(root_bfs, mock_generator, mock_evaluator, max_depth=3)
    print(f"[ToT-BFS] Expansions Used: {solver.expansion_count}/{solver.max_expansions} | pruned: {solver.pruned_count}")
    print(f"[ToT-BFS] Best Terminal Score: {best_bfs.cumulative_score:.2f}")
    print(f"[ToT-BFS] Winning Trajectory: {' -> '.join(best_bfs.get_trajectory())}")

    root_dfs = ThoughtNode("Prompt: Synthesize 24.0 km/s from [4, 9, 10, 13]")
    best_dfs = solver.dfs_backtrack_search(root_dfs, mock_generator, mock_evaluator, max_depth=3)
    print(f"[ToT-DFS] Expansions Used: {solver.expansion_count}/{solver.max_expansions} | pruned: {solver.pruned_count}")
    print(f"[ToT-DFS] Winning Trajectory: {' -> '.join(best_dfs.get_trajectory())}")

    assert "[GOAL]" in best_bfs.state, "ToT-BFS failed to reach [GOAL] state!"
    assert "[GOAL]" in best_dfs.state, "ToT-DFS failed to reach [GOAL] state!"

    # Extra checks: strict budget and chronological backtracking
    WIDE = {"R": [f"bad{i}" for i in range(3)] + ["mid"], "mid": ["deadA", "deadB"], "bad0": [], "bad1": [], "bad2": []}
    deep = {"R": ["x1 [VALID]", "y1 [VALID]"], "x1 [VALID]": ["x2 [DEAD-END]"], "y1 [VALID]": ["y2 [VALID]"],
            "y2 [VALID]": ["y3 [GOAL]"]}
    s = TreeOfThoughtsSolver(max_expansions=3, beam_width=2)
    s.bfs_beam_search(ThoughtNode("R"), lambda n: WIDE.get(n.state, []), lambda t: 0.9, max_depth=3)
    assert s.expansion_count == 3, "budget must never be exceeded"
    s = TreeOfThoughtsSolver(max_expansions=10, beam_width=2)
    g = s.dfs_backtrack_search(ThoughtNode("R"), lambda n: deep.get(n.state, []),
                               lambda t: 0.9 if "x1" in t else (0.2 if "DEAD" in t else 0.8), max_depth=3,
                               is_goal_fn=lambda n: "[GOAL]" in n.state)
    print(f"[ToT-DFS backtrack test] path {' -> '.join(g.get_trajectory())} | backtracks {s.backtrack_count} "
          f"| expansions {s.expansion_count}")
    assert g.is_goal and s.backtrack_count >= 1, "DFS must backtrack out of the dead x-branch and find the goal"
    print("[OK] Part 1 (Systems Architect) verification passed.")
