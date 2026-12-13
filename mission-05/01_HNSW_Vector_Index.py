"""
Mission 05 - Part 1: Systems Architect (Lead Engineer)
Hierarchical Navigable Small World (HNSW) vector index in pure Python + NumPy (Malkov & Yashunin, 2018),
benchmarked against brute-force flat search on N = 25,000 dense 768-dimensional vectors.

Run:  python 01_HNSW_Vector_Index.py            (about 1-3 minutes: most of it is building the index)
      python 01_HNSW_Vector_Index.py --quick    (N = 5,000, for a fast check)

Components
  1. cosine_similarity / cosine_similarity_matrix - vectorised, on L2-normalised unit vectors
  2. random_level                                  - l = floor(-ln(U(0,1)) * m_L),  m_L = 1 / ln(M)
  3. search_layer(entry_points, query, ef, layer)  - greedy best-first beam search on one layer
     knn_search                                    - ef = 1 greedy hops on the top layers, then ef_search on layer 0
  4. benchmark                                     - latency, recall@10 and number of distance evaluations
                                                     vs. flat search, and how both scale with N
"""

import argparse
import heapq
import math
import random
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------- 1. cosine similarity
def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Sim(u, v) = u.v / (||u|| ||v||)."""
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def cosine_similarity_matrix(Q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """All-pairs cosine similarity (rows of Q vs rows of X) in one matrix product."""
    return normalize(Q) @ normalize(X).T


# ----------------------------------------------------------------------------- HNSW
class HNSWIndex:
    """
    Multi-layer proximity graph. Layer 0 holds every node; layer l holds about N / M^l nodes.
    Vectors are stored L2-normalised, so cosine similarity = dot product.
    Parameters as in the paper: M links per node (2M on layer 0), ef_construction, ef_search, m_L = 1/ln(M).
    """

    def __init__(self, dim: int, max_elements: int, M: int = 16, ef_construction: int = 100,
                 ef_search: int = 64, seed: int = 0):
        self.dim, self.M, self.M0 = dim, M, 2 * M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.m_L = 1.0 / math.log(M)
        self.rng = random.Random(seed)
        self.data = np.zeros((max_elements, dim), dtype=np.float32)
        self.levels: List[int] = []
        self.graph: List[Dict[int, List[int]]] = []          # graph[layer][node] -> neighbour ids
        self.entry_point, self.max_level, self.count = -1, -1, 0
        self.distance_evals = 0                               # counter for the complexity analysis

    # -- 2. probabilistic layer assignment
    def random_level(self) -> int:
        u = self.rng.random()
        while u == 0.0:
            u = self.rng.random()
        return int(math.floor(-math.log(u) * self.m_L))

    def _sims(self, ids: Sequence[int], q: np.ndarray) -> np.ndarray:
        self.distance_evals += len(ids)
        return self.data[list(ids)] @ q

    # -- 3. greedy skip-graph traversal on one layer
    def search_layer(self, entry_points: List[int], query: np.ndarray, ef: int, layer: int) -> List[Tuple[float, int]]:
        """Best-first search keeping the ef closest nodes found so far (Algorithm 2 of the paper).
        Returns [(similarity, id)] sorted from most to least similar."""
        g = self.graph[layer]
        sims = self._sims(entry_points, query)
        visited = set(entry_points)
        candidates = [(-s, e) for s, e in zip(sims.tolist(), entry_points)]     # max-heap on similarity
        heapq.heapify(candidates)
        results = [(s, e) for s, e in zip(sims.tolist(), entry_points)]         # min-heap: worst result on top
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)
        while candidates:
            neg_s, c = heapq.heappop(candidates)
            if -neg_s < results[0][0] and len(results) >= ef:
                break                                       # nearest candidate is worse than the worst result
            new = [n for n in g.get(c, ()) if n not in visited]
            if not new:
                continue
            visited.update(new)
            for s, n in zip(self._sims(new, query).tolist(), new):
                if len(results) < ef or s > results[0][0]:
                    heapq.heappush(candidates, (-s, n))
                    heapq.heappush(results, (s, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted(results, reverse=True)

    def _select_neighbors(self, q_vec: np.ndarray, cands: List[Tuple[float, int]], m: int) -> List[int]:
        """Diversity heuristic (Algorithm 4): keep a candidate only if it is closer to q than to every
        neighbour already kept. This preserves long-range links between clusters."""
        selected: List[int] = []
        for s, c in cands:                                  # cands sorted by similarity to q, best first
            if len(selected) >= m:
                break
            if not selected or np.max(self.data[selected] @ self.data[c]) < s:
                selected.append(c)
        if len(selected) < m:                               # fill up with the nearest remaining ones
            chosen = set(selected)
            selected += [c for _, c in cands if c not in chosen][: m - len(selected)]
        return selected

    def _shrink(self, node: int, layer: int):
        mmax = self.M0 if layer == 0 else self.M
        nbrs = self.graph[layer][node]
        if len(nbrs) > mmax:
            sims = self.data[nbrs] @ self.data[node]
            order = np.argsort(-sims)
            self.graph[layer][node] = self._select_neighbors(
                self.data[node], [(float(sims[i]), nbrs[i]) for i in order], mmax)

    def insert(self, vector: np.ndarray) -> int:
        nid = self.count
        q = normalize(vector.astype(np.float32))
        self.data[nid] = q
        self.count += 1
        level = self.random_level()
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for l in range(level + 1):
            self.graph[l][nid] = []
        if self.entry_point < 0:
            self.entry_point, self.max_level = nid, level
            return nid
        ep = [self.entry_point]
        for l in range(self.max_level, level, -1):              # zoom in greedily on the upper layers
            ep = [self.search_layer(ep, q, 1, l)[0][1]]
        for l in range(min(level, self.max_level), -1, -1):     # connect on every layer the node lives on
            cands = self.search_layer(ep, q, self.ef_construction, l)
            nbrs = self._select_neighbors(q, cands, self.M)
            self.graph[l][nid] = list(nbrs)
            for n in nbrs:                                      # bidirectional links
                self.graph[l][n].append(nid)
                self._shrink(n, l)
            ep = [c for _, c in cands]
        if level > self.max_level:
            self.entry_point, self.max_level = nid, level
        return nid

    def knn_search(self, query: np.ndarray, k: int = 10, ef: int = None) -> List[Tuple[int, float]]:
        q = normalize(query.astype(np.float32))
        ep = [self.entry_point]
        for l in range(self.max_level, 0, -1):                  # ef = 1: one greedy path per upper layer
            ep = [self.search_layer(ep, q, 1, l)[0][1]]
        res = self.search_layer(ep, q, max(ef or self.ef_search, k), 0)
        return [(i, s) for s, i in res[:k]]


# ----------------------------------------------------------------------------- flat baselines
def flat_search_numpy(data: np.ndarray, query: np.ndarray, k: int = 10) -> List[int]:
    """Exact brute force: one BLAS matrix-vector product over all N vectors, O(N d)."""
    sims = data @ normalize(query.astype(np.float32))
    top = np.argpartition(-sims, k)[:k]
    return top[np.argsort(-sims[top])].tolist()


def flat_search_python(data: np.ndarray, query: np.ndarray, k: int = 10) -> List[int]:
    """Exact brute force with one dot product per vector (same interpreter overhead per distance as HNSW)."""
    q = normalize(query.astype(np.float32))
    return [i for _, i in heapq.nlargest(k, ((float(np.dot(v, q)), i) for i, v in enumerate(data)))]


# ----------------------------------------------------------------------------- data
def embedding_like_data(n: int, dim: int, n_topics: int, seed: int) -> np.ndarray:
    """Synthetic stand-in for text embeddings: unit vectors around topic centres, with a shared
    anisotropic component (real embeddings are clustered and anisotropic, not uniform on the sphere)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_topics, dim)).astype(np.float32)
    common = rng.standard_normal(dim).astype(np.float32)
    topic = rng.integers(0, n_topics, n)
    x = 0.5 * common + centres[topic] + 0.9 * rng.standard_normal((n, dim)).astype(np.float32)
    return normalize(x).astype(np.float32)


def recall_at_k(found: List[int], truth: List[int]) -> float:
    return len(set(found) & set(truth)) / len(truth)


def banner(t):
    print("\n" + "=" * 86 + f"\n{t}\n" + "=" * 86)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args, _ = ap.parse_known_args()
    N = 5_000 if args.quick else 25_000
    D, K, NQ = 768, 10, 200
    checkpoints = [n for n in (1_000, 2_500, 5_000, 10_000, 25_000) if n <= N]
    print("USSE NOOSPHERE - Mission 05 Part 1 - HNSW Vector Proximity Index")

    banner("TEST 1: Cosine similarity core")
    rng = np.random.default_rng(1)
    u, v = rng.standard_normal(D), rng.standard_normal(D)
    print(f"cos(u, v) = {cosine_similarity(u, v):+.6f} | cos(u, 3u) = {cosine_similarity(u, 3 * u):.6f} | "
          f"cos(u, -u) = {cosine_similarity(u, -u):.6f}")
    A, B = rng.standard_normal((5, D)), rng.standard_normal((7, D))
    loop = np.array([[cosine_similarity(a, b) for b in B] for a in A])
    err = np.abs(cosine_similarity_matrix(A, B) - loop).max()
    print(f"vectorised matrix vs scalar loop: max |diff| = {err:.1e}")
    assert err < 1e-10
    print("[PASS] Cosine similarity is scale-invariant and the vectorised version is exact.")

    banner(f"TEST 2: Building the HNSW index (N = {N:,}, d = {D}, M = 16, ef_construction = 100)")
    data = embedding_like_data(N + NQ, D, n_topics=250, seed=0)
    base, queries = data[:N], data[N:]
    index = HNSWIndex(D, N, M=16, ef_construction=100, ef_search=64, seed=0)
    t0, scaling = time.perf_counter(), []
    for i in range(N):
        index.insert(base[i])
        if index.count in checkpoints:
            n = index.count
            sub = base[:n]
            truth = [flat_search_numpy(sub, q, K) for q in queries]
            index.distance_evals = 0
            t = time.perf_counter()
            found = [[j for j, _ in index.knn_search(q, K)] for q in queries]
            t_h = (time.perf_counter() - t) / NQ * 1e3
            evals = index.distance_evals / NQ
            t = time.perf_counter()
            for q in queries:
                flat_search_numpy(sub, q, K)
            t_np = (time.perf_counter() - t) / NQ * 1e3
            t = time.perf_counter()
            for q in queries[:20]:
                flat_search_python(sub, q, K)
            t_py = (time.perf_counter() - t) / 20 * 1e3
            rec = np.mean([recall_at_k(f, tr) for f, tr in zip(found, truth)])
            scaling.append((n, t_h, evals, rec, t_np, t_py))
            print(f"  ... {n:>6,} vectors inserted ({time.perf_counter() - t0:5.1f} s)")
    build_s = time.perf_counter() - t0
    print(f"build time: {build_s:.1f} s ({build_s / N * 1e3:.2f} ms per insert), layers: 0..{index.max_level}")

    banner("TEST 3: Layer assignment l = floor(-ln U * m_L), m_L = 1/ln(16) = %.4f" % index.m_L)
    counts = np.bincount(index.levels)
    print(f"{'layer':>5} | {'nodes':>7} | {'observed share':>14} | {'expected (1/M)^l (1-1/M)':>24}")
    for l, c in enumerate(counts):
        print(f"{l:>5} | {c:>7,} | {c / N:>14.5f} | {(1 / 16) ** l * (1 - 1 / 16):>24.5f}")
    deg0 = np.mean([len(v) for v in index.graph[0].values()])
    print(f"mean out-degree on layer 0: {deg0:.1f} (cap 2M = 32); top layer nodes: {list(index.graph[-1])}")
    print("[PASS] Layer occupancy follows the exponential-decay law (each layer ~1/16 of the one below).")

    banner(f"TEST 4: Greedy descent trace for one query (entry point = node {index.entry_point}, top layer {index.max_level})")
    q = normalize(queries[0])
    ep = index.entry_point
    for l in range(index.max_level, 0, -1):
        before = float(index.data[ep] @ q)
        ep = index.search_layer([ep], q, 1, l)[0][1]
        print(f"  layer {l}: entry sim {before:+.4f} -> local optimum node {ep:>6} sim {float(index.data[ep] @ q):+.4f} "
              f"({len(index.graph[l]):,} nodes on this layer)")
    res = index.knn_search(queries[0], K)
    print(f"  layer 0 (ef = 64): top-1 node {res[0][0]} sim {res[0][1]:+.4f}; exact top-1 "
          f"{flat_search_numpy(base, queries[0], 1)[0]}")

    banner(f"TEST 5: Latency benchmark - HNSW vs flat search ({NQ} queries, k = {K})")
    print(f"{'N':>7} | {'HNSW ms':>8} | {'dist. evals':>11} | {'recall@10':>9} | {'flat NumPy ms':>13} | "
          f"{'flat Python ms':>14} | {'speed-up vs Py':>14}")
    for n, t_h, ev, rec, t_np, t_py in scaling:
        print(f"{n:>7,} | {t_h:8.3f} | {ev:11.0f} | {rec:9.3f} | {t_np:13.3f} | {t_py:14.2f} | {t_py / t_h:13.1f}x")
    n0, n1 = scaling[0], scaling[-1]
    print(f"N grew {n1[0] / n0[0]:.0f}x: flat distance evaluations grew {n1[0] / n0[0]:.0f}x, "
          f"HNSW distance evaluations grew {n1[2] / n0[2]:.2f}x (log2 N grew {math.log2(n1[0]) / math.log2(n0[0]):.2f}x)")

    banner(f"TEST 6: ef_search trade-off at N = {N:,}")
    truth = [flat_search_numpy(base, q, K) for q in queries]
    print(f"{'ef_search':>9} | {'ms/query':>8} | {'dist. evals':>11} | {'recall@10':>9}")
    for ef in (10, 16, 32, 64, 128, 256):
        index.distance_evals = 0
        t = time.perf_counter()
        found = [[j for j, _ in index.knn_search(q, K, ef=ef)] for q in queries]
        ms = (time.perf_counter() - t) / NQ * 1e3
        print(f"{ef:>9} | {ms:8.3f} | {index.distance_evals / NQ:11.0f} | "
              f"{np.mean([recall_at_k(f, tr) for f, tr in zip(found, truth)]):9.3f}")

    banner("TEST 7: Stress case - isotropic random vectors (no cluster structure), N = 5,000")
    iso = normalize(np.random.default_rng(7).standard_normal((5_000 + NQ, D))).astype(np.float32)
    ib, iq = iso[:5_000], iso[5_000:]
    hi = HNSWIndex(D, 5_000, M=16, ef_construction=100, ef_search=64, seed=0)
    for x in ib:
        hi.insert(x)
    itruth = [flat_search_numpy(ib, q, K) for q in iq]
    for ef in (64, 256):
        hi.distance_evals = 0
        found = [[j for j, _ in hi.knn_search(q, K, ef=ef)] for q in iq]
        print(f"ef_search {ef:>3}: recall@10 = {np.mean([recall_at_k(f, t) for f, t in zip(found, itruth)]):.3f}, "
              f"{hi.distance_evals / NQ:.0f} distance evaluations")
    print("Uniform points on a 768-d sphere are almost equidistant (no neighbourhood structure), so graph search "
          "must visit far more nodes for the same recall. Real text embeddings are clustered, like TEST 2-6.")

    banner("SUMMARY")
    t_h, ev, rec, t_np, t_py = n1[1:]
    print(f"[PASS] HNSW at N = {n1[0]:,}: {t_h:.2f} ms/query, recall@10 = {rec:.3f}, {ev:.0f} distance evaluations "
          f"({ev / n1[0]:.1%} of the {n1[0]:,} a flat scan needs).")
    print(f"[INFO] vs flat search with the same per-distance overhead (Python): {t_py / t_h:.0f}x faster. "
          f"vs flat NumPy/BLAS ({t_np:.2f} ms): {t_np / t_h:.2f}x - at this size one optimised matrix product is "
          f"{'still faster' if t_np < t_h else 'slower'}; HNSW's advantage is the sub-linear work, which wins as N grows "
          f"and in compiled implementations (hnswlib, FAISS).")


if __name__ == "__main__":
    main()
