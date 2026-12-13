"""
Mission 05 - Part 2: Communications & Protocol Officer
Okapi BM25 lexical retrieval + Reciprocal Rank Fusion (k = 60) with dense HNSW retrieval.

Run:  python 02_BM25_and_RRF_Combiner.py                 (dense model: BAAI/bge-base-en-v1.5, 768-d, if
                                                          sentence-transformers is installed, e.g. Colab)
      python 02_BM25_and_RRF_Combiner.py --dense lsa     (offline fallback: TF-IDF + truncated SVD)

Corpus: Document C (USSE Noosphere Technical Archive Extract, chunked) + 22 shipboard log chunks written as
hard distractors (near-miss serial codes such as VALVE-CRYO-404-Y / PR-828-HEX / ALPHA-7, and paraphrase
neighbours such as nitrogen-cooled power cables). 20 labelled queries in three groups:
  conceptual (paraphrases with no exact keyword), exact serial codes, and mixed (code + concept).
Metrics per group and method: Hit@1, Recall@3, MRR.
"""

import argparse
import importlib
import math
import os
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOC_C = os.path.join(HERE, "Document_C_USSE_Noosphere_Technical_Archive_Extract.md")

# ----------------------------------------------------------------------------- tokenisation
STOP = set("a an the of to in on at for and or is are was were be by with from as that this it its into "
           "what which who how why when where does do did can must should will would there their our we you "
           "i me my your".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-+_.][a-z0-9]+)*")     # keeps serial codes such as valve-cryo-404-z whole


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


# ----------------------------------------------------------------------------- 1. BM25
class BM25Okapi:
    """BM25(D, Q) = sum_i IDF(q_i) * f(q_i, D)(k1 + 1) / ( f(q_i, D) + k1 (1 - b + b |D| / avgdl) )
    IDF(q) = ln(1 + (N - n(q) + 0.5) / (n(q) + 0.5))   (non-negative Lucene variant)."""

    def __init__(self, corpus: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in corpus]
        self.N = len(self.docs)
        self.doc_len = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.doc_len.mean())
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.postings: Dict[str, List[int]] = {}               # inverted index: term -> doc ids
        for i, d in enumerate(self.docs):
            for t in set(d):
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.N)
        for t in tokenize(query):
            for i in self.postings.get(t, ()):                  # only documents containing the term
                f = self.tf[i][t]
                s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl))
        return s

    def rank(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")
        return [(int(i), float(s[i])) for i in order[:top_k] if s[i] > 0]


# ----------------------------------------------------------------------------- 2. RRF
def reciprocal_rank_fusion(rankings: Dict[str, List[int]], k: int = 60) -> List[Tuple[int, float]]:
    """RRF(d) = sum_m 1 / (k + r_m(d)), ranks starting at 1; documents missing from a list get nothing from it."""
    fused: Dict[int, float] = {}
    for ranked in rankings.values():
        for r, d in enumerate(ranked, start=1):
            fused[d] = fused.get(d, 0.0) + 1.0 / (k + r)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


# ----------------------------------------------------------------------------- dense encoders
class DenseEncoder:
    def __init__(self, kind: str, corpus: List[str]):
        self.kind, self.name = kind, ""
        if kind in ("auto", "bge"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")
                self.kind, self.name = "bge", "BAAI/bge-base-en-v1.5 (768-d bi-encoder)"
                return
            except Exception as e:                               # no package or no network
                if kind == "bge":
                    raise
                print(f"[info] sentence-transformers unavailable ({type(e).__name__}); using the LSA fallback")
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, sublinear_tf=True, token_pattern=None)
        X = self.vec.fit_transform(corpus)
        self.svd = TruncatedSVD(n_components=min(48, X.shape[0] - 1), random_state=0).fit(X)
        self.kind, self.name = "lsa", f"LSA (TF-IDF + SVD, {self.svd.n_components}-d) fallback"

    def encode(self, texts: List[str], query: bool = False) -> np.ndarray:
        if self.kind == "bge":
            if query:   # BGE retrieval instruction for short queries
                texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
            return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return self.svd.transform(self.vec.transform(texts))


# ----------------------------------------------------------------------------- corpus
def clean(md: str) -> str:
    md = re.sub(r"\\text\{([^}]*)\}", r"\1", md)
    md = re.sub(r"```\w*", " ", md)
    md = re.sub(r"[*`$#>|]", " ", md).replace("\\pm", "±").replace("\\times", "x").replace("\\approx", "~")
    return re.sub(r"\s+", " ", md).strip()


def chunk_document_c(path: str) -> List[str]:
    text = open(path, encoding="utf-8").read()
    chunks: List[str] = []
    for block in [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]:
        lines = block.split("\n")
        if lines[0].startswith("|"):                             # one chunk per table row
            for l in lines[2:]:
                chunks.append("Sector SEC-05-M01 verified telemetry: " + l)
            continue
        cur: List[str] = []
        for l in lines:                                          # split numbered items, bullets, transcript turns
            if cur and (re.match(r"^\d\. ", l) or re.match(r"^> \*\*\[", l) or (lines[0].startswith("* ") and l.startswith("* "))):
                chunks.append("\n".join(cur))
                cur = []
            cur.append(l)
        chunks.append("\n".join(cur))
    return [clean(c) for c in chunks if len(c.split()) >= 8 and not c.startswith("---")]


DISTRACTORS = [
    "Maintenance log 07: valve VALVE-CRYO-404-Y on Deck 5 regulates nitrogen flow to the galley freezers; gasket replaced.",
    "Engineering log 12: alignment drill PR-828-HEX completed on the auxiliary fusion reactor; tolerances nominal.",
    "Protocol ALPHA-7 schedules routine coolant flushing of the deuterium feed lines every 48 hours.",
    "Shield maintenance: code MAG-SHIELD-71A calibrates the aft deflector grid against micrometeoroid impacts.",
    "Hydroponics report: kimchi fermentation tanks in Community Cluster 03 held at 18 C; tomato yield up 4 percent.",
    "Galley note: the Automated Ramen Dispenser on Deck 3 was refilled with miso broth and spring onions.",
    "Navigation log: warp trajectory recalculated after leaving the Pleiades cluster; course locked toward Taurus.",
    "Medical bay: crew radiation dosimeters stayed within limits during the transit of the nebula filaments.",
    "Library archive: index cards from the Luhmann slip-box collection were digitised for crew reading.",
    "Life support: oxygen scrubbers on Deck 2 operate at 97 percent efficiency after the filter change.",
    "Communications: the deep-space antenna array was realigned toward the Earth relay beacon.",
    "AI operations: AURA's model weights were checkpointed to the backup crystal store before the jump.",
    "Thermal control: radiator panels on the starboard hull dump waste heat from the reactor into space.",
    "Security drill: crew practiced dual-officer authentication for the armoury lockers.",
    "Astrophysics log 19: the Vela pulsar spins at 11.2 Hz, far slower than younger pulsars.",
    "Computer core: the ship knowledge graph links 50 expedition logs through entity relations.",
    "Power distribution: superconducting cables to the bridge are cooled with liquid nitrogen at 77 K.",
    "Propulsion: antimatter injectors require weekly recalibration of their magnetic bottles.",
    "Crew roster: Lt. Sora Chen holds the helm on alpha shift; Cadet Specialist covers communications.",
    "Archive policy: all bridge reports must cite the log entry they are based on.",
    "Sensor bay: the forward optical array was recalibrated after exposure to X-ray bursts.",
    "Data centre: GPU tensor racks were rebalanced to spread inference load across both server halls.",
]

# queries: (group, text, list of substrings - a chunk containing any of them is relevant)
QUERIES = [
    ("conceptual", "How is the hardware holding the AI's neural network weights kept extremely cold?", ["Cryo-Coolant Valve Serial"]),
    ("conceptual", "Why did the ship's assistant start making things up right after leaving hyperspace?", ["completely decoupled", "UNGROUNDED PARAMETRIC MODE", "confabulating telemetry"]),
    ("conceptual", "Which algorithm splits the knowledge graph into separate groups to stop cross-contamination?", ["Leiden Community Detection Algorithm"]),
    ("conceptual", "How fast does the collapsed star at the centre of the nebula rotate?", ["Pulsar Rotational Frequency", "30.22 rotations per second"]),
    ("conceptual", "What must the assistant reply when an answer cannot be found in the stored documents?", ["Epistemic Refusal Protocol"]),
    ("conceptual", "How do we keep the deflectors from resonating with the spinning neutron star?", ["Shield Harmonic Code"]),
    ("conceptual", "When does the generator switch to a different source document for every word it writes?", ["RAG-Token"]),
    ("conceptual", "How much quicker is the layered graph index than checking every log one by one?", ["130x speedup", "130 x speedup", "speedup"]),
    ("exact", "PR-882-HEX", ["Plasma Manifold Alignment Code"]),
    ("exact", "VALVE-CRYO-404-Z", ["Cryo-Coolant Valve Serial"]),
    ("exact", "ZK-LUHMANN-89", ["Slip-Box Synchronizer Key"]),
    ("exact", "ALPHA-9", ["Emergency Plasma Containment & Venting Protocol"]),
    ("exact", "MAG-SHIELD-77B", ["Shield Harmonic Code"]),
    ("exact", "BUOY-TAURUS-DEAD-09", ["BUOY-TAURUS-DEAD-09"]),
    ("exact", "TRANSCRIPT-SEC05-1054-A", ["TRANSCRIPT-SEC05-1054-A"]),
    ("exact", "NOOSPHERE-TECH-SEC05-REV4.2", ["NOOSPHERE-TECH-SEC05-REV4.2"]),
    ("mixed", "What happens when core temperature exceeds the ALPHA-9 limit?", ["Emergency Plasma Containment & Venting Protocol"]),
    ("mixed", "Where is VALVE-CRYO-404-Z physically located on the ship?", ["Cryo-Coolant Valve Serial"]),
    ("mixed", "Why must PR-882-HEX never be replaced by the hallucinated flight code?", ["Plasma Manifold Alignment Code"]),
    ("mixed", "What does ZK-LUHMANN-89 re-index in the long-term archive?", ["Slip-Box Synchronizer Key"]),
]


def build_corpus() -> Tuple[List[str], List[str]]:
    doc_c = chunk_document_c(DOC_C)
    return doc_c + DISTRACTORS, ["DocC"] * len(doc_c) + ["log"] * len(DISTRACTORS)


def relevant_ids(corpus: List[str], needles: List[str]) -> set:
    return {i for i, c in enumerate(corpus) if any(n in c for n in needles)}


# ----------------------------------------------------------------------------- evaluation
def metrics(ranked: List[int], rel: set) -> Tuple[float, float, float]:
    hit1 = float(bool(ranked) and ranked[0] in rel)
    rec3 = len(set(ranked[:3]) & rel) / min(len(rel), 3)
    mrr = next((1.0 / r for r, d in enumerate(ranked, 1) if d in rel), 0.0)
    return hit1, rec3, mrr


def first_rank(ranked: List[int], rel: set) -> str:
    return next((str(r) for r, d in enumerate(ranked, 1) if d in rel), "-")


def banner(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="auto", choices=["auto", "bge", "lsa"])
    args, _ = ap.parse_known_args()
    print("USSE NOOSPHERE - Mission 05 Part 2 - BM25 + Reciprocal Rank Fusion")
    corpus, src = build_corpus()
    print(f"corpus: {len(corpus)} chunks ({src.count('DocC')} from Document C, {src.count('log')} distractor logs)")

    banner("TEST 1: BM25 scoring engine (k1 = 1.5, b = 0.75)")
    toy = ["plasma containment protocol ALPHA-9 plasma", "routine coolant flushing protocol ALPHA-7",
           "plasma shield calibration log with many extra words to make this document long"]
    bm = BM25Okapi(toy)
    q = "plasma ALPHA-9"
    N, avgdl = 3, bm.avgdl
    f, dl = 2, len(tokenize(toy[0]))
    idf_p, idf_a = math.log(1 + (N - 2 + .5) / (2 + .5)), math.log(1 + (N - 1 + .5) / (1 + .5))
    manual = (idf_p * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * dl / avgdl)) + idf_a * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * dl / avgdl)))
    print(f"tokens doc0: {tokenize(toy[0])}  (codes stay whole: 'alpha-9' != 'alpha-7')")
    print(f"BM25(doc0, '{q}') = {bm.scores(q)[0]:.6f}; hand calculation = {manual:.6f}")
    sat = [BM25Okapi(["x " * 0 + "warp " * n + "filler"] + ["other words"] * 3).scores("warp")[0] for n in (1, 2, 4, 8, 32)]
    print("term-frequency saturation, score for tf = 1, 2, 4, 8, 32: " + ", ".join(f"{s:.3f}" for s in sat)
          + f"  (bounded by IDF x (k1 + 1))")
    short = BM25Okapi(["warp core", "warp " + "padding " * 30, "x y", "y z"]).scores("warp")
    print(f"length normalisation: same tf = 1, short doc {short[0]:.3f} > long doc {short[1]:.3f}")
    assert abs(bm.scores(q)[0] - manual) < 1e-9 and all(a < b for a, b in zip(sat, sat[1:])) and short[0] > short[1]
    print("[PASS] BM25 matches the formula, saturates in tf and penalises long documents.")

    banner("TEST 2: Reciprocal Rank Fusion (k = 60)")
    demo = reciprocal_rank_fusion({"dense": [7, 3, 5, 1], "sparse": [9, 5, 3, 8]})
    print("dense = [7, 3, 5, 1], sparse = [9, 5, 3, 8] -> " + ", ".join(f"d{d}:{s:.5f}" for d, s in demo))
    print(f"top-1 in one list only: 1/61 = {1 / 61:.5f}; rank 2 + rank 3 in both: 1/62 + 1/63 = {1 / 62 + 1 / 63:.5f}")
    assert demo[0][0] in (3, 5)
    print("[PASS] Documents both retrievers agree on beat a single first place: k = 60 damps the head of each list.")

    banner("TEST 3: Building the dual-path index")
    enc = DenseEncoder(args.dense, corpus)
    hnsw_mod = importlib.import_module("01_HNSW_Vector_Index")
    E = enc.encode(corpus).astype(np.float32)
    index = hnsw_mod.HNSWIndex(E.shape[1], len(corpus), M=16, ef_construction=100, ef_search=64, seed=0)
    for e in E:
        index.insert(e)
    bm25 = BM25Okapi(corpus)
    print(f"dense path : {enc.name} -> our HNSW index (Part 1), {len(corpus)} vectors")
    print(f"sparse path: BM25 inverted index, {len(bm25.postings)} distinct terms, avgdl = {bm25.avgdl:.1f} tokens")

    banner("TEST 4: Evaluation benchmark - conceptual vs exact-code vs mixed queries")
    TOP = 20
    per_group: Dict[str, Dict[str, List[Tuple[float, float, float]]]] = {}
    print(f"{'#':>2} {'group':<10} {'query':<62} {'dense':>5} {'BM25':>5} {'RRF':>5}")
    for qi, (group, text, needles) in enumerate(QUERIES, 1):
        rel = relevant_ids(corpus, needles)
        assert rel, f"no relevant chunk for {text}"
        qv = enc.encode([text], query=True)[0].astype(np.float32)
        dense = [i for i, _ in index.knn_search(qv, TOP, ef=64)]
        sparse = [i for i, _ in bm25.rank(text, TOP)]
        fused = [d for d, _ in reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, k=60)]
        for name, ranked in (("dense", dense), ("BM25", sparse), ("RRF", fused)):
            per_group.setdefault(group, {}).setdefault(name, []).append(metrics(ranked, rel))
        print(f"{qi:>2} {group:<10} {text[:62]:<62} {first_rank(dense, rel):>5} {first_rank(sparse, rel):>5} "
              f"{first_rank(fused, rel):>5}")
    print("(numbers = rank of the first relevant chunk, '-' = not in the top 20)")

    print(f"\n{'group':<11}{'method':<7}{'Hit@1':>7}{'Recall@3':>10}{'MRR':>7}")
    summary = {}
    for group in ("conceptual", "exact", "mixed", "ALL"):
        for name in ("dense", "BM25", "RRF"):
            rows = ([r for g in per_group.values() for r in g[name]] if group == "ALL" else per_group[group][name])
            h, r3, m = np.mean(rows, axis=0)
            summary[(group, name)] = (h, r3, m)
            print(f"{group:<11}{name:<7}{h:7.2f}{r3:10.2f}{m:7.2f}")

    banner("TEST 5: Why the exact codes need the sparse path - near-miss serial numbers")
    for code, near in (("VALVE-CRYO-404-Z", "VALVE-CRYO-404-Y"), ("PR-882-HEX", "PR-828-HEX"), ("ALPHA-9", "ALPHA-7")):
        qv = enc.encode([code], query=True)[0]
        right = next(i for i, c in enumerate(corpus) if code in c and "log" != src[i])
        wrong = next(i for i, c in enumerate(corpus) if near in c)
        sims = E @ qv / (np.linalg.norm(E, axis=1) * np.linalg.norm(qv) + 1e-12)
        s = bm25.scores(code)
        print(f"query {code:<17} dense cos: correct {sims[right]:+.3f} vs near-miss {near} {sims[wrong]:+.3f} | "
              f"BM25: correct {s[right]:.2f} vs near-miss {s[wrong]:.2f}")

    banner("SUMMARY")
    c, e = summary[("conceptual", "dense")][2], summary[("conceptual", "BM25")][2]
    x, y = summary[("exact", "dense")][2], summary[("exact", "BM25")][2]
    print(f"[INFO] dense model: {enc.name}")
    print(f"[{'PASS' if c >= e else 'INFO'}] conceptual queries: dense MRR {c:.2f} vs BM25 {e:.2f}")
    print(f"[{'PASS' if y >= x else 'INFO'}] exact serial codes: BM25 MRR {y:.2f} vs dense {x:.2f}")
    r = summary[("ALL", "RRF")]
    best_single = max(summary[("ALL", "dense")][2], summary[("ALL", "BM25")][2])
    print(f"[{'PASS' if r[2] >= best_single - 1e-9 else 'INFO'}] hybrid RRF over all 20 queries: Hit@1 {r[0]:.2f}, "
          f"Recall@3 {r[1]:.2f}, MRR {r[2]:.2f} (best single retriever MRR {best_single:.2f})")


if __name__ == "__main__":
    main()
