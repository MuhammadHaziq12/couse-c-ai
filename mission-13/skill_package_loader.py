"""
Mission 13 — Part 1: Systems Architect (Starter Template)
Agent Skills Open Standard (agentskills.io) Validator & Three-Tier Loader
Waypoint: SEC-13-M104 (Sombrero Galaxy / Messier 104)

Instructions:
Implement the `# TODO` blocks in `AgentSkillLoader`, then run:
    python skill_package_loader.py
All assertions in the verification harness at the bottom must pass.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Tuple


NAME_REGEX = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class AgentSkillLoader:
    """Validates and lazily hydrates agentskills.io SKILL.md directories (Tiers 1, 2, 3)."""

    def parse_frontmatter(self, raw_markdown: str) -> Tuple[Dict[str, Any], str]:
        """
        Extract the YAML frontmatter block (`--- ... ---`) from `raw_markdown`.

        Requirements:
        1. Frontmatter MUST start on line 1 with `---` and end with a closing `---` line.
           If missing, raise `ValueError("Missing YAML frontmatter delimiters")`.
        2. Parse top-level `key: value` lines (stripping surrounding quotes if present)
           and support one level of nested two-space indented mappings (e.g., `metadata:`).
        3. Return `(frontmatter_dict, body_markdown.strip())`.
        """
        # TODO: Parse YAML frontmatter and Markdown body without third-party YAML libs.
        raise NotImplementedError("TODO: Implement AgentSkillLoader.parse_frontmatter()")

    def validate_frontmatter(self, frontmatter: Dict[str, Any], expected_dir_name: str) -> List[str]:
        """
        Validate parsed YAML frontmatter against agentskills.io invariants.

        Return a list of human-readable error strings (empty list means VALID):
        1. `name`: required non-empty str, 1..64 chars, matches `NAME_REGEX`,
           and MUST equal `expected_dir_name`.
        2. `description`: required non-empty str, length <= 1024 chars.
        3. `compatibility`: optional; if present, MUST be a str of length 1..500 chars.
        4. `allowed-tools`: optional; if present, MUST be a non-empty str.
        """
        # TODO: Validate frontmatter rules and return list of violations.
        raise NotImplementedError("TODO: Implement AgentSkillLoader.validate_frontmatter()")

    def load_tier1_catalog(self, skill_dir: Path) -> Dict[str, Any]:
        """
        Tier 1 (Startup Metadata): Load ONLY compact metadata without injecting the body.

        Requirements:
        1. Read `<skill_dir>/SKILL.md`, parse and validate frontmatter against `skill_dir.name`.
           If any validation violations exist, raise `ValueError("; ".join(violations))`.
        2. Return `{"name": ..., "description": ..., "allowed_tools": allowed_tools_list}`
           where `allowed_tools` is a `List[str]` split on whitespace (or `[]` if omitted).
           Do NOT include the Markdown body in the returned dictionary.
        """
        # TODO: Implement Tier 1 metadata-only loading.
        raise NotImplementedError("TODO: Implement AgentSkillLoader.load_tier1_catalog()")

    def load_tier2_body(self, skill_dir: Path) -> str:
        """
        Tier 2 (Dynamic Activation): Return the full Markdown instruction body of `SKILL.md`.
        """
        # TODO: Return the validated SKILL.md Markdown body.
        raise NotImplementedError("TODO: Implement AgentSkillLoader.load_tier2_body()")

    def read_tier3_resource(self, skill_dir: Path, relative_path: str) -> str:
        """
        Tier 3 (On-Demand Resource): Read a file inside `skill_dir` (e.g. `references/...` or `scripts/...`).

        Security Requirement:
        Resolve both `skill_dir` and `(skill_dir / relative_path)` via `.resolve()`.
        If the target path escapes `skill_dir` (e.g., `../../etc/passwd`), raise `PermissionError`.
        """
        # TODO: Safely resolve and read the Tier 3 resource inside `skill_dir`.
        raise NotImplementedError("TODO: Implement AgentSkillLoader.read_tier3_resource()")


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    loader = AgentSkillLoader()
    sample_dir = Path(__file__).parent / "skills" / "sombrero-astrometry"

    # 1. Tier 1 Startup Catalog (metadata only, no body)
    tier1 = loader.load_tier1_catalog(sample_dir)
    assert tier1["name"] == "sombrero-astrometry", "Tier 1 name mismatch"
    assert "Messier 104" in tier1["description"], "Tier 1 description missing"
    assert "body" not in tier1, "Tier 1 catalog must NOT include full SKILL.md body"
    assert "Read" in tier1["allowed_tools"], "Tier 1 allowed_tools parsing failed"

    # 2. Tier 2 Dynamic Body Hydration
    body = loader.load_tier2_body(sample_dir)
    assert "parallax_calc.py" in body and "SEC-13-M104" in body, "Tier 2 body hydration failed"

    # 3. Tier 3 On-Demand Reference Reading
    ref_text = loader.read_tier3_resource(sample_dir, "references/m104_catalog_notes.md")
    assert "NGC 4594" in ref_text, "Tier 3 reference read failed"

    # 4. Path-Traversal Guard on Tier 3
    try:
        loader.read_tier3_resource(sample_dir, "../../README.md")
        raise AssertionError("Path traversal should have raised PermissionError")
    except PermissionError:
        pass

    # 5. Frontmatter Spec Rejection Cases
    bad_errors = loader.validate_frontmatter(
        {"name": "Bad--Name_", "description": "x" * 1025, "compatibility": "y" * 501},
        expected_dir_name="good-name",
    )
    assert len(bad_errors) >= 3, f"Expected >= 3 spec violations, got {bad_errors}"

    print("[PASS] Architect: agentskills.io SKILL.md Validator & Three-Tier Loader Confirmed.")
