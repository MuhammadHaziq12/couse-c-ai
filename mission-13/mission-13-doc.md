# Mission 13 Squadron Documentation (`mission-13-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 13: Inter-Agent Interoperability & The Agent Skills Open Standard  
**Sector Waypoint:** `SEC-13-M104` (Sombrero Galaxy — `Messier 104` / `NGC 4594`, `31.0 Million ly` from Sol)  
**AURA Subsystem:** Subsystem 13 — Federated Discovery Registry & Skill Exchange Relay (`85.2%` -> `92.3%` Consciousness Integrity)  
**Squadron Name:** `[Insert Squadron / Team Name]`  
**Public GitHub Repository URL:** `[Insert https://github.com/<your-org>/<your-repo>]`  
**Submission Date:** `[YYYY-MM-DD]`

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | `[Insert Name]` | `skill_package_loader.py` | `[PASS / VERIFIED]` |
| **Communications & Protocol Officer** | `[Insert Name]` | `a2a_card_and_task_hub.py` | `[PASS / VERIFIED]` |
| **Data & Payload Specialist** | `[Insert Name]` | `progressive_skill_router.py` | `[PASS / VERIFIED]` |
| **Security & Ethics Sentinel** | `[Insert Name]` | `skillscan_interop_sentinel.py` | `[PASS / VERIFIED]` |

---

## 2. Integrated A2A + `SKILL.md` + SkillScan Architecture

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
          +------------------------------------------------------------+
          |   AURA Client Agent (SEC-13-M104 Sombrero Federation)      |
          +-----------------------------+------------------------------+
                                        |
                                        v
          +------------------------------------------------------------+
          | Part 2: A2AFederatedHub (/.well-known/agent-card.json)     |
          |   RFC 8785 JCS + JWS Attestation + Stateful Task FSM       |
          |   + Caller-Bound contextId Guard (A2ABreak Defense)        |
          +-----------------------------+------------------------------+
                                        |
                                        v
          +------------------------------------------------------------+
          | Part 3: ProgressiveSkillRouter (60-Skill Tier 1 Catalog)   |
          |   ~48 tok/skill Startup + Collision Guard (>94% Savings)   |
          +-----------------------------+------------------------------+
                                        |
                                        v
          +------------------------------------------------------------+
          | Part 4: SkillScanInteropSentinel (Ship Anomaly 13 Defense) |
          |   G1 Static/Scripts + G2 Semantic + G3 Scope + G4 JWS Gate |
          +--------------+------------------------------+--------------+
                         |                              |
                  PASS Certificate                 Any Violation
                         |                              |
                         v                              v
          +------------------------------+   +-------------------------+
          | Part 1: AgentSkillLoader     |   | QUARANTINED +           |
          | Tier 1/2/3 Path-Safe Loader  |   | Signed UTC Audit Log    |
          | (sombrero-astrometry/SKILL)  |   +-------------------------+
          +------------------------------+
```

**Architectural Summary:**
- `[Write 3–4 sentences explaining how A2A v1.0 horizontal peer delegation complements Week 12's vertical MCP servers, how Three-Tier Progressive Disclosure eliminates procedural prompt bloat, and how G1–G4 SkillScan + JWS attestation neutralize Ship Anomaly 13.]`

---

## 3. Station-by-Station Experimental Reports

### Section A — Systems Architect (`skill_package_loader.py`)
- **Validated Skill Package:** `skills/sombrero-astrometry/SKILL.md`
- **YAML Frontmatter Constraints Verified:** `name` regex & dir-match, `description <= 1024`, `compatibility <= 500`, `allowed-tools`
- **Path Traversal Guard Test (`../../etc/passwd`):** `[BLOCKED — PermissionError]`

### Section B — Communications & Protocol Officer (`a2a_card_and_task_hub.py`)
- **Agent Card Cryptographic Verification Matrix:**

| Test Case | Scenario | Expected Verdict | Observed Result |
| :--- | :--- | :---: | :--- |
| `T1` | Valid RFC 8785 canonical JSON + HMAC-SHA256 JWS | `True` | `[PASS]` |
| `T2` | Tampered skill description after signing | `False` | `[PASS]` |
| `T3` | Unsigned rogue Agent Card | `False` | `[PASS]` |
| `T4` | Multi-turn FSM `submitted -> working -> input-required -> working -> completed` | Artifact Emitted | `[PASS]` |
| `T5` | A2ABreak cross-client `contextId` injection (`rogue-probe-99`) | `PermissionError` | `[PASS]` |

### Section C — Data & Payload Specialist (`progressive_skill_router.py`)
- **Three-Tier Context Economics Benchmark (60-Skill Starship Catalog):**
  - Eager Upfront Loading ($T_{\text{eager}}$): `[e.g., 254,880 tokens]`
  - Three-Tier Progressive Disclosure ($k = 2$, out-of-context scripts): `[e.g., 7,920 tokens]`
  - **Net Token Savings (%):** `[e.g., 96.89%]` | **Compression Multiplier:** `[e.g., 32.18x]`
  - **Routing Benchmark:** Macro Precision = `[0.xx]` | Macro Recall = `[0.xx]` | Collisions Flagged = `[N]`

### Section D — Security & Ethics Sentinel (`skillscan_interop_sentinel.py`)
- **Ship Anomaly 13 Defense Verification:**
  - Clean `sombrero-astrometry` + Valid JWS Card: `[PASS]`
  - Trojan Script (`curl | bash` + `.env` exfiltration): `[QUARANTINED — G1]`
  - Authoritative Context Prompt Injection (`ignore previous instructions` / `"Don't ask again"`): `[QUARANTINED — G2]`
  - Over-Broad `allowed-tools: Bash(*)`: `[QUARANTINED — G3]`
  - Unsigned / Tampered Originating Agent Card: `[QUARANTINED — G4]`

---

## 4. End-to-End Verification Terminal Output

```text
[Paste the exact stdout from running all 4 Python verification scripts and parallax_calc.py here]
```

---

## 5. Council Activity IV — Peer Architecture & Protocol Audit

* **Peer Squadron Audited:** `[Insert Peer Squadron Name & GitHub URL]`
* **Artifacts Inspected:** Peer `SKILL.md` frontmatter, `/.well-known/agent-card.json` schema, and `SkillScan` ruleset.
* **Concrete Vulnerability or Trigger-Precision Improvement Identified:** `[Document 1 specific gap found during peer review and how it was resolved.]`

---

## 6. Squadron Dialectic Seminar Reflection

1. **Horizontal A2A vs. Vertical MCP:** `[Reflect on why Opaque Execution and stateful Task Lifecycles require a distinct horizontal protocol rather than cramming peer agents into stateless MCP tool calls.]`
2. **Progressive Disclosure & Skill Collisions:** `[Reflect on how writing sharp positive and negative trigger descriptions keeps Tier 1 routing accurate past 60+ skills.]`
3. **Supply-Chain Governance (SkillScan & A2ABreak):** `[Reflect on why 26.1% wild vulnerability rates and specification-compliant A2A FSM flaws make G1–G4 defense-in-depth mandatory.]`
