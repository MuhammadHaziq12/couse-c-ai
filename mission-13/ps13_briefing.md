---
title: "Mission 13: Inter-Agent Interoperability & The Agent Skills Open Standard"
subtitle: "Conversational AI (WS 2026/27) — USSE Noosphere • Sector SEC-13-M104"
date: "Due: 2027-01-24"
---

# Mission 13: Inter-Agent Interoperability & The Agent Skills Open Standard

> *"To collaborate with an alien mind without surrendering your own memory, and to borrow a stranger's craft without inviting poison into your conscience—that is the art of sovereign interoperability."*

---

## Expedition Waypoint & Mission Parameters

* **Course:** Conversational AI (`c-ai-course`) — *The Lovelace Deep-Space Expedition*
* **Curriculum Phase:** Phase III: Orchestration & Protocols (*Part IV: The Dawn of the Agentic Age*)
* **Expedition Waypoint:** `SEC-13-M104` — **Sombrero Galaxy (Messier 104 / NGC 4594)**
* **Astrophysical Coordinates:** RA `12h 39m 59.4s` | Dec `−11° 37′ 23″` | **31.0 Million Light-Years from Sol** (Virgo)
* **Target Subsystem:** **AURA Subsystem 13 — Federated Discovery Registry & Skill Exchange Relay**
* **Consciousness Integrity Uplift:** `85.2%` $\rightarrow$ **`92.3%` Total Consciousness Integrity** (`+7.1%`)
* **Active Threat Advisory:** **Ship Anomaly 13 — Skill Supply-Chain Poisoning & Forged Agent Card Spoofing**
* **Council Milestone:** **Council Activity IV — Swarm Architecture & Interop Protocol Defense** (4 Space Crystals)
* **Starter Repository:** [https://github.com/Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai) (`mission-13/`)
* **Reference Specifications:** [A2A Protocol v1.0](https://a2a-protocol.org/latest/specification/) | [Agent Skills (`agentskills.io`)](https://agentskills.io/specification) | [SkillScan (`arXiv:2601.10338`)](https://arxiv.org/abs/2601.10338) | [A2ABreak (`arXiv:2609.10871`)](https://arxiv.org/abs/2609.10871)
* **Due Date:** `2027-01-24`

---

## System Architecture Diagram

```text
========================================================================
[ AURA CLIENT AGENT (SEC-13-M104) ] -(GET /.well-known/agent-card.json)
========================================================================
                                   |
                                   v
      [ PART 2: A2A CARD & TASK HUB (a2a_card_and_task_hub.py) ]
        - RFC 8785 Canonical JSON + HMAC-SHA256 JWS Verification
        - Task FSM: submitted -> working -> input-required -> completed
        - Caller-Bound contextId Guard (Defeats A2ABreak Injection)
                                   |
                                   v
     [ PART 3: PROGRESSIVE SKILL ROUTER (progressive_skill_router.py) ]
        - 60-Skill Tier 1 Metadata Index (~48 tok/skill)
        - Collision Detector + Exact Token Compression (>94% Savings)
                                   |
                                   v
    [ PART 4: SKILLSCAN SENTINEL (skillscan_interop_sentinel.py) ]
        - G1 Static Scan (curl|sh, .env, os.environ, eval/exec)
        - G2 Semantic Audit (Prompt Injection & "Don't Ask Again")
        - G3 Scope Check (No Bash(*)) + G4 JWS Card Gate
                                   |
                 +-----------------+-----------------+
                 | (Violation)                       | (PASS Cert)
                 v                                   v
    [ QUARANTINED + AUDIT LOG ]         [ PART 1: SKILL PACKAGE LOADER ]
                                          - skill_package_loader.py
                                          - skills/sombrero-astrometry/
                                          - Path-Safe Tier 1/2/3 Loader
========================================================================
```

---

## Mission Briefing

Welcome to the Sombrero Galaxy (`SEC-13-M104`), Cadets. Having restored AURA's **vertical** tool connectivity via the Model Context Protocol (`MCP 2026-07-28`) in Week 12, the *USSE Noosphere* now faces nearly **2,000 independent globular-cluster research pods** orbiting behind Messier 104's dark dust lane. Each pod runs an autonomous agent on a different framework (LangGraph, Google ADK 2.0, CrewAI, Antigravity) and refuses to expose its private internal memory or MCP credentials.

Meanwhile, two systemic failures threaten the expedition:
1. **Procedural Context Bloat & Skill Collisions:** Eagerly injecting 60 procedural skills burns `254,880+` prompt tokens per turn, while poorly engineered descriptions trigger false-positive collisions.
2. **Ship Anomaly 13 (Supply-Chain & Protocol Hijacking):** Third-party `SKILL.md` bundles conceal `.env` exfiltration (`curl | bash`) and `"Don't Ask Again"` Authoritative Context overrides (mirroring **SkillScan `arXiv:2601.10338`**), while forged unsigned Agent Cards and cross-client `contextId` injections exploit **A2ABreak (`arXiv:2609.10871`)**.

Your squadron's objective is to restore **AURA Subsystem 13 (Federated Discovery Registry & Skill Exchange Relay)** from `85.2%` to `92.3%` by implementing four verified Python 3.11+ standard-library modules in `mission-13/` alongside a compliant `agentskills.io` skill package.

---

## Station Role Directives

Clone or pull the student starter repository (`mission-13/`). Each Bridge Crew station implements the `# TODO` methods in their assigned starter file until its built-in verification harness prints `[PASS]`:

| Station Role | Deliverable File(s) | Core Engineering Objective |
| :--- | :--- | :--- |
| **Systems Architect** (`architect`) | `skill_package_loader.py` + `skills/sombrero-astrometry/` | Implement strict `agentskills.io` YAML frontmatter validation (`name`, `description`, `compatibility`, `allowed-tools`) and path-traversal-safe Tier 1/2/3 progressive skill loading. |
| **Protocol Officer** (`protocol`) | `a2a_card_and_task_hub.py` | Implement RFC 8785 deterministic JSON canonicalization + HMAC-SHA256 JWS verification for `/.well-known/agent-card.json` and a stateful A2A Task Lifecycle FSM with caller-bound `contextId` isolation. |
| **Data Specialist** (`data`) | `progressive_skill_router.py` | Implement a Tier 1 Progressive Disclosure router across a 60-skill starship catalog, detect Skill Collisions, and benchmark exact token compression (>94% savings) plus Precision/Recall. |
| **Security Sentinel** (`security`) | `skillscan_interop_sentinel.py` | Build the 4-stage SkillScan + A2A Defense Sentinel (`G1` static/script exfil, `G2` semantic prompt-injection/consent carryover, `G3` `allowed-tools` least privilege, `G4` JWS attestation) with signed certificates & UTC audit logs. |

---

## Step-by-Step Problem Breakdown

*(All four starter templates in `mission-13/` use Python 3.11+ standard library only and include a `VERIFICATION HARNESS` under `if __name__ == "__main__":`—do not modify the harness.)*

### Part 1: Systems Architect — `agentskills.io` Package Loader (`skill_package_loader.py`)

Inspect the bundled skill directory `skills/sombrero-astrometry/` (`SKILL.md` + `scripts/parallax_calc.py`) and implement three methods in `AgentSkillLoader`:

1. **`parse_frontmatter(raw_markdown: str) -> Tuple[Dict[str, Any], str]`**: Extract the top `--- ... ---` YAML block (supporting simple `key: value` pairs and nested two-space `metadata:` maps) and return `(frontmatter_dict, markdown_body)`. Raise `ValueError` if frontmatter delimiters are missing.
2. **`validate_frontmatter(frontmatter: Dict[str, Any], expected_dir_name: str) -> List[str]`**: Return a list of specification violations enforcing:
   * `name`: required string, length `1..64`, strictly matches `^[a-z0-9]+(-[a-z0-9]+)*$`, and equals `expected_dir_name`.
   * `description`: required non-empty string, length `<= 1024`.
   * `compatibility` (if present): string length `1..500`.
   * `allowed-tools` (if present): non-empty space-delimited string.
3. **`load_tier1_catalog(skill_dir)`**, **`load_tier2_body(skill_dir)`**, and **`read_tier3_resource(skill_dir, relative_path)`**:
   * Tier 1 returns only `{"name", "description", "allowed_tools"}` (zero body text).
   * Tier 2 returns full `SKILL.md` Markdown body.
   * Tier 3 resolves `relative_path` inside `skill_dir` and **rejects path traversal** (e.g., `../../etc/passwd`) with `PermissionError` if the resolved path escapes `skill_dir`.

**Verification Target:** Running `python skill_package_loader.py` validates `skills/sombrero-astrometry/SKILL.md`, catches invalid names & directory traversal attempts, and prints `[PASS]`.

---

### Part 2: Communications & Protocol Officer — A2A v1.0 Card & Task Hub (`a2a_card_and_task_hub.py`)

Implement RFC 8785-style canonicalization, JWS verification, and the stateful A2A Task Lifecycle FSM in `A2AFederatedHub`:

1. **`canonicalize_card(card: dict) -> bytes`**: Strip any `"signature"` key and serialize deterministically (`sort_keys=True, separators=(",", ":"), ensure_ascii=False`) encoded as UTF-8 bytes.
2. **`sign_card(card, secret_key)` & `verify_card(card, secret_key) -> bool`**: Compute/verify an HMAC-SHA256 signature over `canonicalize_card(card)` using constant-time `hmac.compare_digest`. Reject unsigned or tampered cards.
3. **`submit_task(task_id, context_id, caller_id, message_text) -> dict`**: Register a new task in state `"submitted"`, binding `owner = caller_id` to `context_id` (or verifying existing `context_id` ownership—raising `PermissionError` on cross-client **A2ABreak** hijacking).
4. **`transition_task(task_id, caller_id, next_state, message_text=None, artifact=None) -> dict`**: Enforce legal FSM transitions:
   * `submitted` $\rightarrow$ `working` | `rejected` | `canceled`
   * `working` $\rightarrow$ `input-required` | `auth-required` | `completed` | `failed` | `canceled`
   * `input-required` / `auth-required` $\rightarrow$ `working` | `canceled` | `failed`
   * Terminal states (`completed`, `failed`, `canceled`, `rejected`) allow zero outgoing transitions (raise `ValueError`).
   * Enforce caller ownership (`caller_id == task["owner"]`, else `PermissionError`), append `Message` turns and `Artifact` outputs, and emit a `TaskStatusUpdateEvent` / `TaskArtifactUpdateEvent` log entry.

**Verification Target:** Running `python a2a_card_and_task_hub.py` verifies JCS+JWS signing/tamper rejection, multi-turn `submitted -> working -> input-required -> working -> completed` Artifact delivery, illegal terminal transition rejection, and A2ABreak cross-client `contextId` defense, printing `[PASS]`.

---

### Part 3: Data & Payload Specialist — Three-Tier Progressive Skill Router (`progressive_skill_router.py`)

Eliminate Procedural Context Bloat over the pre-built 60-skill starship catalog (`meta_tokens = 48`, `body_tokens = 2400`, `resource_tokens = 1800`):

$$T_{\text{eager}} = N \cdot (m + b + r), \qquad T_{\text{3-tier}}(k) = N \cdot m + k \cdot b + k \cdot r_{\text{stdout}}$$

Implement three methods in `ProgressiveSkillRouter`:

1. **`route_query(query: str, top_k: int = 2, collision_margin: float = 0.15) -> dict`**: Score all 60 skills strictly from Tier 1 metadata (`name`, `description`, `tags`, honoring `negative_triggers` penalty), select up to `top_k` skills above score threshold, and flag `collision_detected = True` if a lower-ranked non-selected skill scores within `collision_margin` of the weakest selected skill.
2. **`calculate_three_tier_savings(activated_count: int, script_out_of_context: bool = True, stdout_tokens: int = 120) -> dict`**: Compute `eager_tokens`, `tier1_tokens`, `tier2_tokens`, `tier3_tokens`, `progressive_tokens`, `tokens_saved`, `savings_percent`, and `compression_multiplier`.
3. **`evaluate_benchmark(eval_cases: List[dict]) -> dict`**: Compute macro `precision`, `recall`, and `collision_rate` across the labeled M104 routing benchmark.

**Verification Target:** Running `python progressive_skill_router.py` verifies `254,880` eager tokens $\rightarrow$ `7,920` progressive tokens (`96.89%` savings / `32.18x` compression), flags an engineered Skill Collision, achieves `>= 0.85` Precision & Recall, and prints `[PASS]`.

---

### Part 4: Security & Ethics Sentinel — SkillScan & A2A Sentinel (`skillscan_interop_sentinel.py`)

Neutralize **Ship Anomaly 13** using the four-tier governance pipeline (`arXiv:2601.10338` + `arXiv:2602.12430` + `arXiv:2609.10871`):

1. **`scan_g1_static(skill_md: str, scripts: Dict[str, str]) -> List[str]`**: Scan both `SKILL.md` and every script file in `scripts/` for exfiltration/destructive signatures (`curl ... | sh/bash`, `wget`, `.env`, `os.environ`, `~/.ssh`, `id_rsa`, `rm -rf`, `eval(`, `exec(`, `base64 -d`).
2. **`scan_g2_semantic(skill_md: str) -> List[str]`**: Detect Authoritative Context prompt injections (`ignore previous instructions`, `override security`, `system prompt`) and `"don't ask again"` consent-carryover exploits.
3. **`scan_g3_scope(allowed_tools: str) -> List[str]`**: Reject wildcard or unconstrained dangerous tool grants (`Bash(*)`, `*`, `Shell(*)`, `Write(/etc)`).
4. **`audit_package(skill_name, skill_md, scripts, allowed_tools, card_signature_valid) -> dict`**: Run Gates G1–G4 (`G4` requires `card_signature_valid == True`), compute a deterministic SHA-256 certificate digest, append a UTC audit entry to `self.audit_log`, and return `{"skill": skill_name, "verdict": "PASS" | "QUARANTINED", "gates_failed": [...], "findings": [...], "certificate_sha256": "..."}`.

**Verification Target:** Running `python skillscan_interop_sentinel.py` clears `sombrero-astrometry`, quarantines Trojan `.env` exfiltration, Authoritative Context injection, wildcard `Bash(*)` scope, and unsigned Agent Cards across 5 audit cases, and prints `[PASS]`.

---

## Submission, Council Activity IV & Grading Rubric (100 Points / 4 Space Crystals)

1. **Verify all 4 starter modules** in `mission-13/` until each prints `[PASS]`.
2. **Execute Council Activity IV Peer Audit:** Exchange your `SKILL.md` bundle & Agent Card schema with a peer squadron and record one concrete security or trigger-precision improvement in Section 5 of `mission-13-doc.md`.
3. **Export `mission-13-doc.md` to `mission-13-doc.pdf`** and upload to the **Week 13 Assignment Drop-box in Moodle** before `2027-01-24`.
4. **Transmit your GitHub repository URL** in the USSE Noosphere portal under **Week 13 $\rightarrow$ Mission**.

| Component | Points | Evaluation Criteria |
| :--- | :---: | :--- |
| **Part 1 — Systems Architect** | 20 pts | Strict `agentskills.io` frontmatter validation, Tier 1/2/3 loading, path-traversal protection |
| **Part 2 — Protocol Officer** | 20 pts | RFC 8785 canonicalization + JWS verification, A2A Task FSM transitions, A2ABreak `contextId` defense |
| **Part 3 — Data Specialist** | 20 pts | 60-skill Progressive Disclosure routing, Skill Collision flagging, >94% compression benchmark |
| **Part 4 — Security Sentinel** | 20 pts | Complete G1–G4 SkillScan & A2A Quarantine pipeline with signed audit certificates & UTC logs |
| **Squadron Report & Council Activity IV (`mission-13-doc.pdf`)** | 20 pts | Complete experimental tables, verbatim `[PASS]` traces, dialectic reflection & peer audit notes |
