"""
Mission 12 — Part 3: Data & Payload Specialist
Progressive Disclosure Tool Router & Context Economics Benchmark
Waypoint: SEC-12-M33 (Triangulum Galaxy / NGC 604)
"""

from typing import Dict, List


class ProgressiveDisclosureRouter:
    """Two-stage deferred schema hydrator eliminating the Tool Schema Context Tax."""

    def __init__(self, full_registry: Dict[str, dict], tokens_per_schema: int = 180):
        self.registry = full_registry
        self.tokens_per_schema = tokens_per_schema

    def search_tools(self, query: str, top_k: int = 3) -> List[dict]:
        """Rank tools by keyword overlap and lazily hydrate only the top-k full schemas."""
        q_tokens = set(query.lower().split())
        scored = []
        for name, schema in self.registry.items():
            haystack = f"{name} {schema.get('description', '')} {schema.get('domain', '')}".lower()
            overlap = sum(1 for tok in q_tokens if tok in haystack)
            if overlap > 0:
                scored.append((overlap, name, schema))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{name: schema} for _, name, schema in scored[:top_k]]

    def calculate_token_savings(self, hydrated_tools: List[dict], index_overhead_tokens: int = 120) -> dict:
        eager_tax = len(self.registry) * self.tokens_per_schema
        progressive_tax = index_overhead_tokens + len(hydrated_tools) * self.tokens_per_schema
        savings = max(0, eager_tax - progressive_tax)
        savings_pct = round((savings / max(eager_tax, 1)) * 100.0, 2)
        multiplier = round(eager_tax / max(progressive_tax, 1), 2)
        return {
            "total_registry_tools": len(self.registry),
            "hydrated_tools": len(hydrated_tools),
            "eager_tokens": eager_tax,
            "progressive_tokens": progressive_tax,
            "tokens_saved": savings,
            "savings_percent": savings_pct,
            "compression_multiplier": multiplier,
        }


def build_starship_50_tool_registry() -> Dict[str, dict]:
    domains = ["spectroscopy", "astrogation", "propulsion", "life_support", "subspace_comms"]
    registry: Dict[str, dict] = {}
    for i in range(50):
        dom = domains[i % len(domains)]
        registry[f"{dom}_tool_{i:02d}"] = {
            "domain": dom,
            "description": f"Execute {dom.replace('_', ' ')} calibration #{i} in Triangulum NGC 604.",
            "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}},
        }
    return registry


if __name__ == "__main__":
    registry = build_starship_50_tool_registry()
    router = ProgressiveDisclosureRouter(registry, tokens_per_schema=180)

    hydrated = router.search_tools("spectroscopy calibration NGC 604", top_k=3)
    report = router.calculate_token_savings(hydrated)

    assert len(hydrated) == 3
    assert report["savings_percent"] > 90.0
    print(
        f"[PASS] Data: Progressive Disclosure Confirmed "
        f"(Eager={report['eager_tokens']} tok -> Progressive={report['progressive_tokens']} tok | "
        f"Saved {report['savings_percent']}% / {report['compression_multiplier']}x)."
    )
