# Mission 13: Sombrero Federated Discovery & Skill Exchange — A2A v1.0 & `SKILL.md`

**Starship Operational Unit:** USSE Noosphere Bridge Crew  
**Course:** Conversational AI — Winter Semester 2026/27  
**Module:** Week 13 — Inter-Agent Interoperability & The Agent Skills Open Standard  
**Waypoint:** Sector `SEC-13-M104`: Sombrero Galaxy (`Messier 104` / `NGC 4594`, `31.0 Million ly` from Sol, Virgo)  
**AURA Subsystem Repair:** Subsystem 13: Federated Discovery Registry & Skill Exchange Relay (`+7.1%` -> `92.3%` total integrity)  
**Specifications:** [A2A Protocol v1.0](https://a2a-protocol.org/latest/specification/) | [Agent Skills (`agentskills.io`)](https://agentskills.io/specification) | [SkillScan (`arXiv:2601.10338`)](https://arxiv.org/abs/2601.10338) | [A2ABreak (`arXiv:2609.10871`)](https://arxiv.org/abs/2609.10871)  
**IDE & Tools Standard:** Visual Studio Code + Google Antigravity (`agy`) | Python 3.11+ (stdlib only)  
**Instructor Reference Repository:** [https://github.com/Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai)

---

## Mission Folder Structure & Role Deliverables

```text
mission-13/
├── README.md                          <- Mission overview, quick-start verification & Moodle PDF guide
├── ps13_briefing.md                   <- Full mission specification & grading rubric
├── skills/
│   └── sombrero-astrometry/           <- Compliant agentskills.io bundle used by Part 1 & Part 4
│       ├── SKILL.md                   <- Strict YAML frontmatter + operational body
│       ├── scripts/
│       │   └── parallax_calc.py       <- Out-of-context executable astrometry script
│       └── references/
│           └── m104_catalog_notes.md  <- On-demand Tier 3 reference documentation
├── skill_package_loader.py            <- Part 1: Systems Architect (agentskills.io Validator & 3-Tier Loader)
├── a2a_card_and_task_hub.py           <- Part 2: Protocol Officer (JCS+JWS Agent Cards & Stateful Task FSM)
├── progressive_skill_router.py        <- Part 3: Data Specialist (60-Skill 3-Tier Router & Collision Benchmarks)
├── skillscan_interop_sentinel.py      <- Part 4: Security Sentinel (G1–G4 SkillScan & Ship Anomaly 13 Defense)
└── mission-13-doc.md                  <- Part 5: Final Squadron Report & Council Activity IV Peer Audit (Export to PDF!)
```

---

## Station Role Deliverables Checklist

Before compiling your final documentation and submitting to Moodle, ensure all four station officers have implemented and verified their modules:

- [ ] **Part 1 — Systems Architect (`skill_package_loader.py`):** Parse & validate `SKILL.md` YAML frontmatter against `agentskills.io` constraints and implement path-traversal-safe Tier 1/2/3 loading against `skills/sombrero-astrometry/`.
- [ ] **Part 2 — Communications & Protocol Officer (`a2a_card_and_task_hub.py`):** Implement RFC 8785 deterministic canonical JSON + HMAC-SHA256 JWS verification for `/.well-known/agent-card.json` and the stateful A2A Task Lifecycle FSM with caller-bound `contextId` protection (A2ABreak defense).
- [ ] **Part 3 — Data & Payload Specialist (`progressive_skill_router.py`):** Implement Tier 1 Progressive Disclosure routing across the 60-skill starship catalog, detect Skill Collisions, and verify >94% token compression + Precision/Recall >= 0.85.
- [ ] **Part 4 — Security & Ethics Sentinel (`skillscan_interop_sentinel.py`):** Implement the 4-stage SkillScan & A2A Quarantine Gate (`G1` static/script exfiltration, `G2` Authoritative Context injection / consent carryover, `G3` `allowed-tools` least privilege, `G4` JWS attestation) with signed certificates and UTC audit logs.
- [ ] **Part 5 — All 4 Squadron Officers (`mission-13-doc.md` -> `mission-13-doc.pdf`):** Complete the squadron report + **Council Activity IV** peer protocol audit section, export to **`mission-13-doc.pdf`**, and upload to **Moodle** before `2027-01-24`.

---

## Quick-Start Verification

Run all four station modules from inside `mission-13/`:

```bash
python skill_package_loader.py
python a2a_card_and_task_hub.py
python progressive_skill_router.py
python skillscan_interop_sentinel.py
```

You can also run the bundled Tier 3 skill script directly:

```bash
python skills/sombrero-astrometry/scripts/parallax_calc.py --cluster M104-GC-042 --distance-mly 31.0 --radial-vel-kms 1024.0
```

---

## Post-Implementation Documentation & Moodle Submission Workflow

1. **Complete [`mission-13-doc.md`](./mission-13-doc.md)** with Squadron Roster, Architecture Summary, Experimental Reports (Sections A–D), exact `[PASS]` terminal traces, Council Activity IV Peer Audit notes, and Dialectic Seminar Reflection.
2. **Export to PDF (`mission-13-doc.pdf`)** via VS Code *Markdown PDF* or `pandoc mission-13-doc.md -o mission-13-doc.pdf --pdf-engine=typst`.
3. **Upload `mission-13-doc.pdf`** to the **Week 13 Assignment Drop-box in Moodle** before `2027-01-24` and transmit your GitHub URL under **Week 13 -> Mission** in the USSE Noosphere portal.
