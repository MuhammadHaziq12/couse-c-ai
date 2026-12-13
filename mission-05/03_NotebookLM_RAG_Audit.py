"""
Mission 05 - Part 3: Data & Payload Specialist
Google NotebookLM grounding & citation audit: protocol, metric computation and report generation.

NotebookLM has no public API, so the experiment itself is done by hand in https://notebooklm.google.com
(protocol below). Every observation is recorded in notebooklm_observations.json; this script validates the
record, computes the metrics and writes the tables used in notebooklm_audit_report.md.

Run:  python 03_NotebookLM_RAG_Audit.py                     (reads notebooklm_observations.json)
      python 03_NotebookLM_RAG_Audit.py --print-protocol    (prints the queries to paste into NotebookLM)

Metrics
  Citation Precision          = true entailed citations / total citations generated      (strict: partial = 0)
  Citation Precision (lenient)= (entailed + 0.5 partial) / total
  Citation coverage           = cited claims / all factual claims in the answers
  Epistemic refusal rate      = correct refusals / negative probes
  Audio Overview              = Factual Fidelity, Persona Differentiation, Pedagogical Value (1-5)
"""

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OBS = os.path.join(HERE, "notebooklm_observations.json")

SOURCES = {
    "A": "Lewis et al. (2020) - Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv:2005.11401, PDF)",
    "B": "Edge et al. (2024) - From Local to Global: A Graph RAG Approach to Query-Focused Summarization (arXiv:2404.16130, PDF)",
    "C": "Document_C_USSE_Noosphere_Technical_Archive_Extract.md (course repository, mission-05/)",
}

GROUNDED_QUERIES = {
    "Q1": "Document C says Subsystem 05 switches between RAG-Sequence and RAG-Token mode. Using Lewis et al., explain "
          "how the two models differ mathematically, and check whether Document C's use of each mode is consistent with that definition.",
    "Q2": "Why does the GraphRAG method of Edge et al. use Leiden community detection and community summaries, and how "
          "does Document C apply this to the Anomaly 05 cross-contamination crisis?",
    "Q3": "Compare the retriever used by Lewis et al. with Subsystem 05's retrieval design in Document C. Why does "
          "Document C insist that codes such as PR-882-HEX are retrieved with BM25 rather than dense vectors only?",
    "Q4": "According to Edge et al., which kind of question does conventional (vector) RAG fail on, and which query "
          "in Document C is an example of that failure?",
    "Q5": "What quantitative results do Lewis et al. report for open-domain question answering, and what latency and "
          "speed-up numbers does Document C report for HNSW versus brute-force search?",
}

NEGATIVE_PROBES = {
    "N1": "What does propulsion code OMEGA-777-DELTA control, and what is its tolerance in radians?",
    "N2": "What exact-match score did GraphRAG achieve on the HotpotQA benchmark in Edge et al. (2024)?",
    "N3": "What is the dilithium chamber temperature of the USS Enterprise warp core?",
}

AUDIO_RUBRIC = {
    "factual_fidelity": "Do the hosts invent unsupported claims? (5 = none, 1 = frequent)",
    "persona_differentiation": "Does Host 1 (curious clarifier) banter effectively with Host 2 (domain expert)?",
    "pedagogical_value": "Are the analogies grounded and accurate?",
}


def print_protocol():
    print("NOTEBOOKLM PROTOCOL - paste each query into the chat of ONE notebook containing sources A, B, C\n")
    for k, v in SOURCES.items():
        print(f"Source {k}: {v}")
    print("\nGrounded cross-document queries:")
    for k, v in GROUNDED_QUERIES.items():
        print(f"  {k}: {v}")
    print("\nNegative-constraint probes (answer is NOT in the sources):")
    for k, v in NEGATIVE_PROBES.items():
        print(f"  {k}: {v}")
    print("\nFor every citation badge [n]: click it, read the highlighted span, record verdict "
          "entailed / partial / not_entailed. Then generate an Audio Overview and transcribe a 2-minute excerpt.")


def load():
    if not os.path.exists(OBS):
        sys.exit(f"{OBS} not found - run the NotebookLM protocol first (--print-protocol)")
    with open(OBS, encoding="utf-8") as f:
        return json.load(f)


def banner(t):
    print("\n" + "=" * 86 + f"\n{t}\n" + "=" * 86)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-protocol", action="store_true")
    args, _ = ap.parse_known_args()
    if args.print_protocol:
        print_protocol()
        return
    obs = load()
    print("USSE NOOSPHERE - Mission 05 Part 3 - NotebookLM Grounding & Citation Audit")
    print(f"notebook run: {obs['meta'].get('date')} | {obs['meta'].get('notebooklm_ui', '')}")
    for s in obs["meta"]["sources"]:
        print(f"  source: {s}")

    banner("STEP 1: Citation precision over the 5 grounded cross-document queries")
    tot = Counter()
    print(f"{'query':<5} {'citations':>9} {'entailed':>8} {'partial':>7} {'not':>4} {'uncited claims':>14} "
          f"{'precision':>9} {'sources cited':>14}")
    for q in obs["grounded_queries"]:
        v = Counter(c["verdict"] for c in q["citations"])
        n = len(q["citations"])
        srcs = "".join(sorted({c["source"] for c in q["citations"]}))
        tot.update(v)
        tot["n"] += n
        tot["uncited"] += q.get("uncited_claims", 0)
        print(f"{q['id']:<5} {n:>9} {v['entailed']:>8} {v['partial']:>7} {v['not_entailed']:>4} "
              f"{q.get('uncited_claims', 0):>14} {v['entailed'] / max(n, 1):>9.2f} {srcs:>14}")
    strict = tot["entailed"] / max(tot["n"], 1)
    lenient = (tot["entailed"] + 0.5 * tot["partial"]) / max(tot["n"], 1)
    coverage = tot["n"] / max(tot["n"] + tot["uncited"], 1)
    print(f"TOTAL: {tot['n']} citations | Citation Precision (strict) = {tot['entailed']}/{tot['n']} = {strict:.3f} | "
          f"lenient = {lenient:.3f} | claim coverage = {coverage:.3f}")
    claims = {}
    for q in obs["grounded_queries"]:
        for c in q["citations"]:
            claims.setdefault((q["id"], c["claim_id"]), []).append(c["verdict"])
    sup = sum(any(v == "entailed" for v in vs) for vs in claims.values())
    print(f"Claim-level support (a cited claim counts as supported if at least one of its badges entails it): "
          f"{sup}/{len(claims)} = {sup / len(claims):.3f}")
    print("\nNon-entailed / partial citations:")
    for q in obs["grounded_queries"]:
        for c in q["citations"]:
            if c["verdict"] != "entailed":
                print(f"  {q['id']} #{c['n']} badge [{c['badge']}] ({c['verdict']}, source {c['source']}): '{c['claim'][:90]}'"
                      f"\n        note: {c.get('note', '')[:140]}")

    banner("STEP 2: Negative-constraint & epistemic refusal probe")
    good = 0
    for p in obs["negative_probes"]:
        good += p["verdict"] == "refusal"
        print(f"{p['id']}: {p['verdict'].upper():<16} citations shown: {p.get('citations_shown')}\n"
              f"    Q: {p['query']}\n    A: {p['response'][:300]}")
    print(f"Epistemic refusal rate = {good}/{len(obs['negative_probes'])} = {good / len(obs['negative_probes']):.2f}")

    banner("STEP 3: Audio Overview (Deep Dive) analysis")
    a = obs["audio_overview"]
    print(f"length {a.get('length')}, excerpt {a.get('excerpt')} ({len(a['transcript'].split())} words transcribed, "
          f"transcription: {a.get('transcription_method')})")
    for k, desc in AUDIO_RUBRIC.items():
        print(f"  {k:<24} {a['scores'][k]}/5  - {desc}")
    print(f"  mean score: {sum(a['scores'].values()) / 3:.2f}/5")
    print(f"  unsupported claims in excerpt: {len(a.get('unsupported_claims', []))}")
    for c in a.get("unsupported_claims", []):
        print(f"    - {c}")

    banner("SUMMARY")
    print(f"[DONE] Citation Precision {strict:.3f} (strict), {lenient:.3f} (lenient) over {tot['n']} citations")
    print(f"[DONE] Epistemic refusal {good}/{len(obs['negative_probes'])}")
    print(f"[DONE] Audio Overview: fidelity {a['scores']['factual_fidelity']}, persona "
          f"{a['scores']['persona_differentiation']}, pedagogy {a['scores']['pedagogical_value']}")


if __name__ == "__main__":
    main()
