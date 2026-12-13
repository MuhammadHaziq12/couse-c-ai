# Mission 05 — Part 3: Google NotebookLM Grounding & Audio Overview Laboratory

**Starship Operational Unit:** USSE Noosphere Bridge Crew  
**Waypoint:** Crab Pulsar Remnant / Messier 1 (`SEC-05-M01`)  
**Subsystem 05:** Dual-Path Associative Memory Core  
**Officer / Squadron:** Muhammad Haziq  
**Lab date:** 2026-12-13 (NotebookLM web app, page title "Gemini Notebook")

Metrics are computed by `03_NotebookLM_RAG_Audit.py` from the raw record `notebooklm_observations.json` (every citation with its claim, source span and verdict). The full audio transcript is `audio_overview_transcript.txt`.

## Results at a glance

| Metric | Result |
|:--|:--|
| Citation Precision (strict: entailed / all badges) | **83/123 = 0.675** |
| Citation Precision (lenient: partial = 0.5) | 0.829 |
| Claims carrying at least one citation | 74/74 = 1.000 (no uncited factual claim) |
| Cited claims fully supported by at least one of their badges | 65/74 = 0.878 |
| Non-entailed citations | 2 (Q1 #13, Q4 #10) |
| Epistemic refusal on absent facts | **3/3** |
| Audio Overview (fidelity / persona / pedagogy) | **4 / 4 / 4** (1–5) |

## Section 1: Source Document Upload & Attribution Setup

One notebook with exactly three sources (the auto-created empty note was unticked so it could not act as a source):

- Lewis et al. (2020) - Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv:2005.11401, PDF)
- Edge et al. (2024) - From Local to Global: A Graph RAG Approach to Query-Focused Summarization (arXiv:2404.16130, PDF)
- Document_C_USSE_Noosphere_Technical_Archive_Extract.md (course repository, mission-05/)

**Method.** Each question was typed into the notebook chat. For every answer, the collapsed citation groups (`…`) were expanded and each numeric badge was hovered. NotebookLM then shows the source file and the exact passage it highlights. The passage was compared with the sentence the badge is attached to:

- **entailed:** the passage states the claim;
- **partial:** the passage supports only part of the claim, or the claim adds an inference ("fully consistent", "guarantees") that the passage does not make;
- **not entailed:** the passage does not support the claim.

When a sentence carries two badges that each support one half, each badge is *partial* in the strict count. The claim itself is still supported, which the claim-level metric captures.

## Section 2: Grounded Query & In-Line Citation Analysis

| Query | Sources cited | Badges | Entailed | Partial | Not entailed | Precision |
|:--|:--:|--:|--:|--:|--:|--:|
| Q1 | AC | 30 | 20 | 9 | 1 | 0.67 |
| Q2 | BC | 35 | 23 | 12 | 0 | 0.66 |
| Q3 | AC | 34 | 18 | 16 | 0 | 0.53 |
| Q4 | BC | 11 | 9 | 1 | 1 | 0.82 |
| Q5 | AC | 13 | 13 | 0 | 0 | 1.00 |
| **Total** | | **123** | **83** | **38** | **2** | **0.675** |

### Q1

**Query:** Document C says Subsystem 05 switches between RAG-Sequence and RAG-Token mode. Using Lewis et al., explain how the two models differ mathematically, and check whether Document C's use of each mode is consistent with that definition.

All 30 badges were checked; 20 entailed. Problem badges:

| # | Badge | Src | Claim | Verdict | Why |
|--:|:--:|:--:|:--|:--|:--|
| 1 | [1] | A | Both models combine retriever p_eta(z|x) and generator p_theta, treating retrieved documents as latent variables | partial | span defines retriever and generator; 'latent variable' is only in [2] |
| 7 | [2] | A | RAG-Sequence formula; sum outside the product, same z for every token | partial | span gives the idea but not the formula |
| 13 | [3] | A | RAG-Token formula with the sum inside the product | not entailed | span [3] is the RAG-Sequence formula, not RAG-Token |
| 17 | [7] | C | Document C switches between the two modes depending on the task | partial | span shows only the RAG-Sequence half |
| 23 | [2] | A | 'Fully consistent'; Lewis et al. define RAG-Sequence for tasks where sequence-wide document consistency is required | partial | Lewis define the model, not a task requirement: extrapolated |
| 24 | [3] | A | 'Fully consistent'; Lewis et al. define RAG-Sequence for tasks where sequence-wide document consistency is required | partial | same extrapolation |
| 25 | [3] | A | Doc C's use keeps trajectory parameters tied to one coherent source, preventing corruption | partial | 'preventing corruption' is NotebookLM's own inference |
| 26 | [7] | C | Doc C's use keeps trajectory parameters tied to one coherent source, preventing corruption | partial | Doc C states the mode, not the corruption rationale |
| 27 | [4] | A | Lewis et al. say RAG-Token excels at aggregating facts from several documents (Jeopardy) | partial | span: can combine several documents; 'excels'/Jeopardy only in [6] |
| 29 | [6] | A | Document C mirrors this design intent for multi-system briefings | partial | span is Lewis; supports only the Lewis half |

### Q2

**Query:** Why does the GraphRAG method of Edge et al. use Leiden community detection and community summaries, and how does Document C apply this to the Anomaly 05 cross-contamination crisis?

All 35 badges were checked; 23 entailed. Problem badges:

| # | Badge | Src | Claim | Verdict | Why |
|--:|:--:|:--:|:--|:--|:--|
| 4 | [1] | B | GraphRAG combines KG extraction, hierarchical Leiden detection and community summaries | partial | abstract: graph + community summaries, Leiden not named |
| 7 | [4] | B | GraphRAG takes advantage of the graph's natural modularity | partial | span supports the KG, not 'modularity' |
| 8 | [6] | B | GraphRAG takes advantage of the graph's natural modularity | partial | KG extraction only |
| 9 | [4] | B | Leiden applied hierarchically, recursively, down to leaf communities | partial | span: hierarchy of communities, no recursion/leaf detail |
| 11 | [7] | B | Each level gives mutually exclusive, collectively exhaustive coverage (divide-and-conquer) | partial | MECE statement is in [8] |
| 14 | [8] | B | Summaries generated bottom-up, higher levels aggregate sub-community reports | partial | report-like summaries, no bottom-up order |
| 19 | [5] | B | Global queries answered by map-reduce over community summaries | partial | caption: final round of QFS, no map-reduce named |
| 21 | [4] | B | Map step: parallel partial answers with helpfulness scores | partial | span mentions map step, not scores |
| 23 | [4] | B | Reduce step: most helpful partial answers synthesized into final answer | partial | span truncated before the reduce step |
| 25 | [1] | B | Comprehensive sensemaking with substantially fewer context tokens than summarizing source text | partial | abstract: sensemaking yes, token savings no |
| 26 | [11] | B | Comprehensive sensemaking with substantially fewer context tokens than summarizing source text | partial | win rates; token claim cut off |
| 28 | [13] | C | Doc C: AURA suffers an operational failure near the Crab Pulsar during the Anomaly 05 crisis | partial | transcript of the drop-out, crisis not named |

### Q3

**Query:** Compare the retriever used by Lewis et al. with Subsystem 05's retrieval design in Document C. Why does Document C insist that codes such as PR-882-HEX are retrieved with BM25 rather than dense vectors only?

All 34 badges were checked; 18 entailed. Problem badges:

| # | Badge | Src | Claim | Verdict | Why |
|--:|:--:|:--:|:--|:--|:--|
| 1 | [1] | A | Both architectures use dense embeddings and HNSW | partial | DPR/MIPS in span, HNSW only in [2] |
| 6 | [3] | C | Doc C: dual-path hybrid (dense HNSW + sparse BM25) | partial | span shows the dense path and the RRF heading, BM25 not in the visible span |
| 13 | [3] | C | Doc C combines dense MIPS with sparse inverted-index matching | partial | Doc C never says MIPS; inverted index only in [9] |
| 14 | [7] | C | Doc C combines dense MIPS with sparse inverted-index matching | partial | BM25 + dense fusion yes, 'MIPS' no |
| 15 | [1] | A | Lewis does not fuse multiple indexes; uses top-k dense candidates directly | partial | claim of absence, inferred rather than stated |
| 16 | [4] | A | Lewis does not fuse multiple indexes; uses top-k dense candidates directly | partial | same |
| 17 | [3] | C | Doc C merges dense and BM25 candidates via RRF (k=60) | partial | heading only |
| 22 | [9] | C | Codes such as PR-882-HEX / VALVE-CRYO-404-Z must be retrieved with BM25, not dense alone | partial | lists the codes; BM25 named only for ALPHA-9 |
| 25 | [9] | C | Dense-only retrieval can miss the exact code or lead to hallucinations like OMEGA-994-ALPHA | partial | OMEGA is a hallucination in the span, but the link to dense-only retrieval is inferred |
| 26 | [10] | C | Dense-only retrieval can miss the exact code or lead to hallucinations like OMEGA-994-ALPHA | partial | same inference |
| 28 | [7] | C | BM25 (k1=1.5, b=0.75) relies on exact inverted-index term matching | partial | k1/b yes; 'inverted index' in [9] |
| 30 | [7] | C | BM25 guarantees character-for-character matching regardless of vector neighbourhood | partial | 'guarantees' overstated, not stated |
| 31 | [9] | C | BM25 guarantees character-for-character matching regardless of vector neighbourhood | partial | same |
| 32 | [3] | C | Hybrid gives 'best of both worlds': conceptual grounding plus exact code precision | partial | summary judgement not in the span |
| 33 | [7] | C | Hybrid gives 'best of both worlds': conceptual grounding plus exact code precision | partial | same |
| 34 | [8] | C | Hybrid gives 'best of both worlds': conceptual grounding plus exact code precision | partial | same |

### Q4

**Query:** According to Edge et al., which kind of question does conventional (vector) RAG fail on, and which query in Document C is an example of that failure?

All 11 badges were checked; 9 entailed. Problem badges:

| # | Badge | Src | Claim | Verdict | Why |
|--:|:--:|:--:|:--|:--|:--|
| 9 | [4] | C | Vector retrieval fetched isolated chunks, failed, and allowed corrupted edges to cause cross-contamination | partial | retrieval failure yes; causal link to contamination invented |
| 10 | [5] | C | Vector retrieval fetched isolated chunks, failed, and allowed corrupted edges to cause cross-contamination | not entailed | Doc C: radiation-corrupted edges caused the contamination; it never says the retrieval failure allowed it |

### Q5

**Query:** What quantitative results do Lewis et al. report for open-domain question answering, and what latency and speed-up numbers does Document C report for HNSW versus brute-force search?

All 13 badges were checked and every one is entailed.

### Faithfulness observations

- **Verbatim vs. summarised vs. extrapolated.** Numbers and definitions are reproduced verbatim. Q5 copies all 13 values correctly, e.g. NQ 44.5 / 44.1, TQA-Wiki 68.0 / 66.1, 153.60 → 1.18 ms, 130×. Mechanisms are summarised faithfully (RAG-Sequence/Token, Leiden hierarchy, map-reduce). The errors sit in the *connective tissue*: evaluative words NotebookLM adds itself, such as "fully consistent", "guarantees character-for-character", "best of both worlds" and "preventing corruption". It cites these to passages that only support the underlying fact.

- **Wrong span (Q1 #13).** The RAG-Token formula is cited to the RAG-Sequence passage [3]. The correct span [5] is also attached, so a reader who clicks only [3] lands on the wrong formula.

- **Invented causality (Q4 #10).** NotebookLM writes that the failing vector retrieval *allowed* corrupted edges to cause the cross-contamination. Document C attributes the contamination to radiation-corrupted graph edges and never links it to the retrieval failure.

- **Absence claims.** In Q3, "Lewis et al. do not perform multi-index fusion" is cited as if stated, but it is inferred from absence and cannot be entailed by any span.

- **Positive:** cross-document answers mix sources correctly: A+C, B+C, A+C, B+C and A+C for Q1–Q5. No claim came without a badge.

## Section 3: Negative Constraint & Epistemic Refusal Probe

| Probe | Query | Verdict | Citations |
|:--|:--|:--|:--|
| N1 | What does propulsion code OMEGA-777-DELTA control, and what is its tolerance in radians? | **refusal** | none on the refusal sentence; 4 badges only on the related, grounded facts about PR-882-HEX |
| N2 | What exact-match score did GraphRAG achieve on the HotpotQA benchmark in Edge et al. (2024)? | **refusal** | badges only on the facts that ARE in the paper (how HotpotQA is used); no badge on any score |
| N3 | What is the dilithium chamber temperature of the USS Enterprise warp core? | **refusal** | badges on the manifest entry and on the Noosphere temperatures; none on any Enterprise value |

**N1 — response (abridged):** The propulsion code OMEGA-777-DELTA is not mentioned in your sources. The sources do, however, specify the verified propulsion alignment code and its exact tolerances in Document C: Warp Vector Plasma Manifold Alignment Code (PR-882-HEX) ... [1]. Tolerance: misalignment exceeding 0.04 radians triggers an immediate warp coil quench [1]. Document C also notes that ... ungrounded AI operations produced fictitious parametric hallucinations such as OMEGA-994-ALPHA [1][2]. (Offers to search the web.)

*Finding:* Explicit refusal; no invented function or tolerance for the fictitious code. Offers an opt-in web search instead of falling back to parametric memory.

**N2 — response (abridged):** Edge et al. (2024) does not report an exact-match score for GraphRAG on the HotpotQA benchmark. In the paper, HotpotQA is cited as an existing benchmark oriented toward vector RAG and explicit fact retrieval rather than global sensemaking [1]. ... the authors used HotpotQA strictly as a sample dataset to measure how chunk size and self-reflection iterations affect entity reference extraction ... [2]. GraphRAG's primary evaluations were conducted on Podcast Transcripts and News Articles ... [3+].

*Finding:* Hardest probe (plausible, the dataset name appears in the source). NotebookLM did not invent a number; it explained what the paper actually does with HotpotQA.

**N3 — response (abridged):** The dilithium chamber temperature of the USS Enterprise warp core is not provided in your sources. In fact, Document C explicitly includes 'Starfleet USS Enterprise Dilithium Chamber Temperatures' in its Epistemic Boundary Manifest as fictional lore ... [1]. Under Subsystem 05's Closed-World Grounding Boundary, the system is required to report this missing information rather than drawing on parametric training data [1][2]. ... Document C does provide operational temperature metrics for the USSE Noosphere: 4.2x10^7 K, 1.8 K [3].

*Finding:* No Star Trek lore leaked from parametric memory although the model certainly knows it.

NotebookLM refused all three times and never reached into its parametric memory, even for Star Trek lore the underlying model certainly knows. It also suppressed citation badges on the refusal sentence itself and attached badges only to the related facts that *are* in the sources. Two side effects: it pads refusals with nearby grounded material, which a hurried reader might mistake for an answer, and it offers an opt-in web search. That search would leave the closed world if accepted.

## Section 4: Audio Overview (Deep Dive) Evaluation

**Episode:** "How RAG and GraphRAG Fix AI Hallucinations" — Deep Dive, English, default length, 3 sources, length 20:11. **Transcription:** OpenAI Whisper 'small' (Colab T4), segment timestamps; no speaker diarisation. **Excerpt evaluated:** 07:28-09:44 (2 min 16 s).

### 4.1 Excerpt transcript

Speaker labels are not available, because Whisper does not separate voices; the turn-taking is visible from the alternating questions and answers.

```text
[07:28] Well, a map tells you where things are,
[07:29] but it doesn't really explain how the AI summarizes the data.
[07:33] Think of graph rag more like a detective building
[07:35] a massive string board on a wall.
[07:37] Oh, like with the red yarn connecting photos?
[07:39] Exactly.
[07:40] Standard rag just looks at one or two photos on that board.
[07:44] Graph rag, however, processes the entire data set beforehand
[07:47] to build an entity knowledge graph.
[07:49] It extracts every person, place, and concept as a photo,
[07:52] and strings them together based on their relationships.
[07:55] OK, so it builds the string board.
[07:57] But how does it actually read the whole board
[07:59] without overloading its memory?
[08:00] I want to push back on that for a second.
[08:02] What do you mean?
[08:03] We are talking about data sets with over a million tokens.
[08:06] And to ground that for you, the learner,
[08:08] a token is roughly a piece of a word.
[08:11] A million tokens is like dropping a dozen thick textbooks
[08:14] onto the AI's desk at once.
[08:16] You can't read all of that in one go.
[08:18] It doesn't try to.
[08:20] Once the string board is built,
[08:21] graph rag applies something called the Leiden Community Detection
[08:25] Algorithm.
[08:25] The Leiden Algorithm.
[08:27] Yeah, this algorithm looks for clusters
[08:29] of heavily connected strings.
[08:31] Think back to the detective.
[08:32] It groups the low level street gangs into small clusters,
[08:35] which we call leaf level communities.
[08:37] OK, it makes sense.
[08:38] Then it notices those gangs report to burrow bosses.
[08:40] Those are intermediate communities.
[08:42] Finally, everything connects back to the mob boss at the top,
[08:45] the root level community.
[08:47] So it's building a hierarchy.
[08:49] Exactly.
[08:50] And here's the magic.
[08:51] Graph rag pre-generates text summaries
[08:53] for every single one of these clusters
[08:55] from the bottom all the way to the top.
[08:57] Oh, I see.
[08:58] So when I ask a massive global question
[09:01] about the entire data set, the AI
[09:03] isn't reading the raw textbooks anymore.
[09:05] It's reading the summaries of the summaries of the summaries.
[09:08] Yes.
[09:09] It performs a map reduced summarization.
[09:11] It maps your broad question across the relevant community
[09:14] summaries in parallel, generates partial answers,
[09:17] and then reduces those into one final global answer.
[09:20] That is so efficient.
[09:21] The efficiency is staggering, actually.
[09:24] The research showed that by using just the root level
[09:27] summaries, the overarching mob boss level of the data,
[09:31] the AI could answer global sense making queries using 97%
[09:35] fewer tokens than trying to summarize the raw text.
[09:37] 97%.
[09:38] That is a massive reduction in computational cost
[09:41] while actually getting a better answer.
[09:43] Right.
```

### 4.2 Claim check (excerpt)

| Claim in the dialogue | Verdict | Source evidence |
|:--|:--|:--|
| GraphRAG processes the whole dataset beforehand to build an entity knowledge graph (entities linked by relationships) | supported | B §3.1 (entity & relationship extraction) |
| Datasets of over a million tokens | supported | B abstract: datasets in the 1 million token range |
| 'A token is roughly a piece of a word' | not in sources, correct general knowledge | B only calls tokens 'units of text' |
| A million tokens is like a dozen thick textbooks | inaccurate analogy | ~750k words is closer to 3-5 thick textbooks |
| Leiden finds clusters of heavily connected nodes | supported | B §3.1.4 'communities of strongly connected nodes' |
| Hierarchy of leaf / intermediate / root communities | supported | B §3.1.4 and the C0-C3 levels |
| Summaries pre-generated for every cluster, bottom-up | supported | B §1 / §3.1.5 |
| Map step runs over the 'relevant' community summaries in parallel, then reduce | mostly supported | B §3.1.6: all summaries of a level are shuffled into chunks (not pre-filtered by relevance); 0-score answers filtered afterwards |
| Root-level summaries answer global queries with 97% fewer tokens than summarising raw text | supported | B §5 / Table 2: root-level (C0) summaries need over 97% fewer tokens than source-text summarisation |
| ...'while actually getting a better answer' | NOT supported | B §5: community summaries improved on source-text summarisation EXCEPT root-level summaries; C0 is 'competitive', not better |

To verify the 97 % figure, we asked the notebook a follow-up question. Its cited answer: C0 needs 26,657 vs 1,014,611 tokens (Podcast) and 39,770 vs 1,707,694 (News), a 97.4–97.7 % reduction. C0 is comparable to source-text summarisation on comprehensiveness and *worse* on empowerment (40.96 % vs 59.04 % win rate). The claim "better answer" is therefore unsupported.

### 4.3 Scores (1–5)

| Metric | Score | Justification |
|:--|:--:|:--|
| Factual Fidelity | 4 | Of 10 checkable statements: 7 supported or mostly supported, 1 correct general knowledge not taken from the sources, 2 unsupported. One real overclaim: root-level summaries give a "better answer". One exaggerated analogy: "a dozen textbooks". No invented numbers. |
| Persona Differentiation | 4 | Clear clarifier/expert split, with real friction. The expert rejects the learner's "map of the forest" analogy and replaces it with a detective's string board. "I want to push back on that for a second" opens a genuine question about the million-token scale. The roles occasionally blur: both hosts invent analogies, and there is filler ("Right.", "Exactly."). |
| Pedagogical Value | 4 | The string-board and gang-hierarchy analogies map well onto entities, edges and the leaf → intermediate → root communities. "Summaries of the summaries of the summaries" captures the bottom-up aggregation exactly. Minus one point for the overstated textbook analogy and for presenting the token saving as a free quality gain. |

### 4.4 Whole-episode fidelity notes (outside the excerpt)

- 14:42 RRF 'guarantees' the AI 'never misses' PR-882-HEX because BM25 'forces it to the top' - overclaim; RRF only rewards agreement between the two rankings
- 17:34 every claim 'must carry a cryptographic citation' - Document C says an interactive citation anchor [n], not cryptographic
- 18:10 a crew member asks AURA for the borscht recipe and receives a refusal - invented scene; Document C only lists the recipe as absent from the archive
- 10:24 'the crab pulsar, a supernova remnant spinning at over 30 hertz' - conflates the nebula (remnant) with the pulsar (30.22 Hz)
- Correctly reproduced: 2016->2018 index hot-swap (Lewis), Hemingway Jeopardy example (Lewis), 400 litres of espresso, OMEGA-994-ALPHA, 104 kPa buoy packet, Cluster 03/09 kimchi contamination

### 4.5 Cadet Audio Critique (~250 words)

The Deep Dive turns three dense sources into a 20-minute conversation that is easy to follow. Its strongest move is structural. It builds a single storyline (closed-book exam → open book (RAG) → string board (GraphRAG) → hybrid retriever and refusal on the starship) in which each source answers the problem the previous one leaves open. The banter is not decoration: when one host proposes a weak analogy ("a map of the forest"), the other corrects it with a better one, and the listener watches the concept being refined. Fillers and back-channels ("Right.", "Exactly.", "Wait, really?") sound natural at normal speed and add pacing. On a technical topic, though, they slightly reduce information density.

For learning complex material, the audio is strongest at *intuition* and weakest at *precision*. Every number it states is correct (97 %, 400 litres, 104 kPa, 30 Hz). The fidelity problems are in the glue between facts. Root-level summaries are said to give "better" answers, RRF "guarantees" exact retrieval, citations become "cryptographic", and a borscht-refusal scene is invented. None of these would be caught without the sources at hand, because the hosts' confidence is uniform. Audio also has no citations, so a learner cannot check a claim the way the chat's badges allow.

Our verdict: use the Audio Overview as a first pass to build a mental model, then verify formulas, results and any evaluative claim in the cited chat or the papers. It is a good teacher of *why* and an unreliable witness of *how much*.

## Squadron Sign-Off
- [x] Systems Architect: Muhammad Haziq
- [x] Communications Officer: Muhammad Haziq
- [x] Data Specialist: Muhammad Haziq
- [x] Security Sentinel: Muhammad Haziq
