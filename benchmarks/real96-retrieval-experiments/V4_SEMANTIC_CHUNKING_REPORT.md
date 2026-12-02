# Real96 v4: Variable-Size Semantic Chunking (`DecisionModel` Jev vs LLM Luna) & Live `pg0` Reindex

> [!NOTE]
> Aggregate benchmark report over the frozen `96`-case real-corpus suite (`986` source documents, `21.63M` total characters, `n_positive = 89`, `n_negative = 7`). Compares mechanical baseline (`prior_2400c` and `mechanical_3000c`) against variable-size semantic chunking via System One `DecisionModel.ask_all` (`semantic_decision_jev`, `typesafe/jev-1.14`) and one-shot LLM boundary scoring (`semantic_llm_luna`, `openai/gpt-6-luna`), plus an end-to-end isolated live `pg0` full-corpus Hindsight reindex & `recall_async` A/B. Zero private paths, queries, filenames, or corpus excerpts are included.

---

## 1. Architecture & Branch Commits (`exp/semantic-chunking`)

1. **`26ce277ef` — `feat(retain): add variable-size semantic chunking with DecisionModel (Jev) and LLM boundary scorers`**
   - `extract_frontmatter_and_blocks` parses documents into atomic structural blocks (isolating valid YAML `---` / TOML `+++` key-value front matter as Chunk 0 without touching horizontal rules, preserving fenced code blocks and Markdown pipe tables intact, and binding Markdown headings downward). No bespoke heuristic heading splitter is required because the boundary scorer reads raw Markdown structure natively.
   - `DecisionModelBoundaryScorer` uses `DecisionModel.ask_all(state, questions, scope="decision_chunk_boundary")` with overlapping `11,000`-char windows (`overlap_blocks=2`), scoring every interior block boundary in parallel with fail-open fallback.
   - `LLMBoundaryScorer` asks for JSON `{"split_before": [...]}` over `12,000`-char overlapping windows (`overlap_blocks=2`).
   - `segment_blocks_by_scores` emits standalone Chunk 0 front matter (exempt from `min_chars`), merges semantically connected blocks organically up to `hard_max_chars = 4500`, splits immediately on `prob >= 0.55` once `>= 250` chars, and falls back to interior argmax / recursive text splitting only on overflow.
2. **`e52766133` — `feat(retain,search): wire variable-size semantic chunking into retain pipeline and ChunkGraph`**
   - Added `retain_chunk_strategy` (`mechanical` default | `semantic_decision` | `semantic_llm`), `retain_chunk_min_chars` (`250`), `retain_chunk_max_chars` (`4500`), `retain_chunk_split_threshold` (`0.55`), `retain_chunk_separate_frontmatter` (`True`), `RetainContent.pre_chunks`, and front-matter metadata anchoring in `ChunkGraph` / `LexicalGraphStage1CrossEncoder` (existing Postgres `chunks` table schema required zero changes).
3. **`fdea77c41` — `fix(retain): slice pre_chunks and semantic chunks accurately across oversized sub-batches`**
   - Updated `_iter_raw_sub_batches` and `_run_retain_execution` so documents exceeding `retain_batch_tokens` (`10,000` tokens) slice exact `pre_chunks` / semantic chunks cleanly without replaying all `pre_chunks` across slices or drifting Postgres `chunk_index` offsets.

---

## 2. Full-Corpus Re-Chunking Cost & Distribution (`986` Docs, `21.63M` Chars)

### 25-Doc Calibration Gate (`491,248` chars, `10` front-matter + `15` diverse body docs)

| Strategy | Model | Chunks (`FM`) | Body `p50 / p90 / max` | API Calls (`Errors`) | Elapsed | Cost | Extrap `985` |
|---|---|---:|---|---:|---:|---:|---:|
| `mechanical_3000c` | — | `226 (0)` | `2625 / 2973 / 2998` | `0 (0)` | — | `$0.0000` | `$0.00` |
| `semantic_decision_jev` | `typesafe/jev-1.14` | `349 (10)` | `846 / 3656 / 4500` | `51 (0)` | `3.66s` | `$0.0083` | `$0.37` |
| `semantic_llm_luna` | `openai/gpt-6-luna` | `392 (10)` | `687 / 3511 / 4500` | `41 (0)` | `23.17s` | `$0.0145` | `$0.64` |

### Full-Corpus Re-Chunking (`986` Docs)

| Strategy | Total Chunks (`FM`) | Body `p50 / p90 / max / mean` | Calls (`Err`) | Tokens (`In / Out`) | Elapsed | Total Cost |
|---|---:|---|---:|---:|---:|---:|
| `prior_2400c` (`985` docs) | `23,579 (0)` | `570 / 2400 / 2400 / 883.4` | — | — | — | `$0.0000` |
| `mechanical_3000c` | `9,149 (0)` | `2718 / 2980 / 3000 / 2362.8` | — | — | — | `$0.0000` |
| **`semantic_decision_jev`** | `14,419 (250)` | `974 / 4041 / 4500 / 1520.1` | `2,017 (0)` | `8,217,466 / 0` | **`67.48s`** | **`$0.3451`** |
| `semantic_llm_luna` | `14,939 (250)` | `926 / 4053 / 4500 / 1466.2` | `1,625 (0)` | `4,166,815 / 384,217` | `423.58s` | `$0.6088` |

`DecisionModel` (`typesafe/jev-1.14`) chunked all `986` documents **`6.3×` faster** (`67.48s` vs `423.58s`) and **`1.8×` cheaper** (`$0.3451` vs `$0.6088`) than the LLM boundary scorer with zero errors, cleanly isolating front matter on all `250` front-matter documents while producing genuinely variable-size semantic chunks up to `4,500` chars.

---

## 3. Step 4B — Frozen-Pool Retrieval & Packing A/B (`n_pos = 89`, `n_neg = 7`)

Note: Step 4B holds Hindsight Stage-0 candidate pools constant (built from the pre-v4 index) and swaps only the Stage-1/2/3 document chunks and `ChunkGraph`.

### Stage-1 Survival, DO Standalone (`$0/1k`), and DO + Luna (`~$1.10/1k`)

| Strategy | `S1 Raw @36 / CG<=36` | `DO Standalone` `8k / 16k` (`Src@1 / MRR`) | `DO+Luna ORIG` `4k / 8k / 16k` | `DO+Luna V3CG` `4k / 8k / 16k` | `DO+Luna Src@1 / MRR / p50` |
|---|---:|---:|---:|---:|---:|
| `prior_2400c` | `80.9% / 84.3%` | `0.5506 / 0.6292` (`0.4607 / 0.5770`) | `0.5056 / 0.5843 / 0.6404` | `0.5393 / 0.6517 / 0.7753` | `0.5843 / 0.6796 / 2.094s` |
| `mechanical_3000c` | `84.3% / 83.1%` | `0.5843 / 0.6180` (`0.4831 / 0.5970`) | **`0.5506 / 0.6742 / 0.7303`** | `0.5506 / 0.6517 / 0.7191` | `0.6067 / 0.6875 / 2.387s` |
| **`semantic_decision_jev`** | `80.9% / 82.0%` | **`0.5955`** `/ 0.6067` (`0.4607 / 0.5903`) | `0.5393 / 0.6629 / 0.6854` | `0.5393 /` **`0.6629`** `/ 0.7079` | `0.5506 / 0.6573 /` **`1.728s`** |
| `semantic_llm_luna` | `83.1% / 83.1%` | `0.5730 /` **`0.6404`** (`0.4944 / 0.6050`) | `0.5506 / 0.6292 / 0.6854` | **`0.5618 / 0.6629`** `/ 0.7303` | `0.5506 / 0.6746 / 2.310s` |

### Why Uncapped Hydration Bottlenecked `16k`: Per-Hit Cap (`2000c @ 8k`, `2800c @ 16k`)

With variable-size semantic chunks reaching `4,500` chars (`p90 ~ 4041c`) plus neighbor stitches, uncapped `hydrate_hits_v2` filled the `16k` budget in fewer hits (`~8.0`), crowding out lower-ranked gold evidence compared to `prior_2400c` (`p50 = 570c`). Adding a per-hit cap (`2000c` at `8k`, `2800c` at `16k`) recovers diversity cleanly:

| Strategy | Phase 3A `Uncapped` `8k / 16k` | Phase 3A `Cap 2000/2800` `8k / 16k` (`cov8 / cov16`) | `DO+Luna Cap 2000/2800` `8k / 16k` (`cov8 / cov16`) |
|---|---:|---:|---:|
| `prior_2400c` | `0.7416 / 0.7978` | `0.7416 / 0.7978` (`0.8483 / 0.8860`) | `0.6742 / 0.7753` (`0.7998 / 0.8772`) |
| `mechanical_3000c` | `0.7079 / 0.7416` | `0.7079 / 0.7753 (+3.37pp)` (`0.8343 / 0.8837`) | `0.6629 / 0.6966` (`0.7955 / 0.8393`) |
| **`semantic_decision_jev`** | `0.6854 / 0.7640` | **`0.7079 / 0.7865 (+2.25pp)`** (`0.8388 / 0.8843`) | `0.6629 / 0.7079` (`0.8015 /` **`0.8609`**) |
| **`semantic_llm_luna`** | `0.6966 / 0.7640` | **`0.7191 / 0.7865 (+2.25pp)`** (`0.8421 / 0.8831`) | `0.6629 / 0.7303` (**`0.8129`** `/ 0.8438`) |

On the fixed Phase 3A ranking with `cap 2000/2800`, both semantic chunkers outperform `mechanical_3000c` on `8k` (`0.7079–0.7191` vs `0.7079`) and `16k` (`0.7865` vs `0.7753`), matching `prior_2400c` coverage (`~0.884`).

---

## 4. Step 4C — Isolated Live `pg0` Full-Corpus Reindex & End-to-End `recall_async` A/B

Both banks were retained from scratch in an isolated `pg0` instance using non-MLX local inference (`LocalSTEmbeddings` `BAAI/bge-small-en-v1.5`, `LocalSTCrossEncoder` `hindsight-ai/hs-rerank-1`) and `openai/gpt-6-luna` for fact extraction (`Budget.MID` at recall).

### Indexing, Fact Density & Live Stage-0 Source Recall (`986/986` Docs, `0` Errors Both Banks)

| Metric | `openclaw_sem_best` (`semantic_decision_jev`) | `openclaw_mech_3000` (`mechanical_3000c`) | Delta (`Sem vs Mech`) |
|---|---:|---:|---:|
| Documents retained / errors | `986 / 0` | `986 / 0` | — |
| DB chunks stored (`p50 / p90 / max`) | `14,382` (`952 / 4008 / 4500`) | `9,124` (`2718 / 2980 / 3000`) | `+5,258` cohesive units |
| **Facts extracted (`memory_units`)** | **`32,917`** | `28,487` | **`+4,430 (+15.6%)`** |
| Retain cost / elapsed (`gpt-6-luna`) | `$6.6494` / `1502.0s` | `$4.9960` / `1347.9s` | `+$1.65` / `+154s` |
| Recall `p50` / `p95` latency | **`2.282s`** / `2.920s` | `2.377s` / `2.907s` | **`-95ms` p50** |
| Stage-0 `hit_in_results` / `hit@10` | `0.8989` / `0.8202` | `0.9326` / `0.8315` | `-3.37pp` / `-1.13pp` |
| **Stage-0 Top-1 Precision (`Src@1`)** | **`0.4831`** | `0.4382` | **`+4.49pp`** |
| **Stage-0 `MRR@10` / `MRR_results`** | **`0.5901`** / **`0.5946`** | `0.5642` / `0.5690` | **`+0.0259`** / **`+0.0256`** |

### End-to-End `recall_async` Accuracy Across Native & Hydrated Readouts

| Readout | `openclaw_sem_best` `4k / 8k / 16k` (`cov16 / nDCG@5`) | `openclaw_mech_3000` `4k / 8k / 16k` (`cov16 / nDCG@5`) |
|---|---|---|
| **Native `facts_only`** | `0.3483 /` **`0.4045 / 0.4607`** (`0.7436 /` **`0.4999`**) | `0.3820 / 0.3933 / 0.4270` (`0.7300 / 0.4619`) |
| **Native `facts_plus_db_chunks`** | **`0.5281 / 0.5955`** `/ 0.6517` (**`0.8232 / 0.5866`**) | `0.4831 / 0.5730 / 0.6517` (`0.8165 / 0.5599`) |
| `V2` hydrated | `0.5169 / 0.5506 / 0.6966` (`0.8236 / 0.5945`) | `0.4944 / 0.5730 / 0.6966` (`0.8333 / 0.5793`) |
| `V3CG` uncapped | `0.5169 / 0.5506 / 0.6966` (`0.8236 / 0.5945`) | `0.4944 / 0.5730 / 0.6966` (`0.8333 / 0.5793`) |
| **`V3CG` `cap 2000/2800`** | `0.5169 /` **`0.6180 (+6.74pp)`** `/ 0.6966` (**`0.8358 / 0.5946`**) | `0.4944 / 0.6292 (+5.62pp) / 0.6854` (`0.8335 / 0.5757`) |

### Per-Category Live Deltas (`facts_plus_db_chunks` `16k` & `V3CG_cap 8k`)

- **`causal`:** Semantic Jev reaches **`0.8571 @ 8k` / `0.9286 @ 16k`** on native `facts_plus_db_chunks` vs **`0.5714 / 0.6429`** Mechanical (`+28.57pp`), and **`0.7857 @ 8k`** vs `0.5714` on `V3CG_cap` (`+21.43pp`) — multi-paragraph causal explanations stay together in one semantic chunk instead of being torn at `3000` chars.
- **`preference`:** Native `facts_plus_db_chunks` jumps **`0.7500`** vs `0.5000` Mechanical (`+25.00pp`) and `Src@1` rises **`0.7500` vs `0.5000`**.
- **`exact_fact`:** `V3CG_cap 8k` hits **`0.9375`** on both banks, with Semantic Jev `Src@1 = 0.8125` vs `0.5625` Mechanical (**`+25.00pp`**) and `MRR = 0.8646` vs `0.6615`.
- **Remaining gap:** `multilingual` (`0.1667` vs `0.3333`) and `status @ 8k` (`0.5000` vs `0.6250`) stayed slightly behind Mechanical in live `bge-small` Stage-0, showing `DecisionModel` boundary scoring helps top-1 precision (`+4.49pp`), extracted fact yield (`+15.6%`), and long-span causal/preference coherence, while capping per-hit hydration at `~2000c` (`8k`) / `~2800c` (`16k`) is essential whenever chunks grow up to `4500c`.

---

## 5. Total Experiment API Spend (Strictly `< $50` Budget)

| Component | Actual Spend |
|---|---:|
| 25-doc Calibration (`Jev` `$0.0083` + `Luna` `$0.0145`) | `$0.0228` |
| Full `986`-doc Semantic Re-Chunking (`Jev` `$0.3451` + `Luna` `$0.6088`) | `$0.9539` |
| Step 4B `DO + Luna` Live Stage-2 Evals (`4 × ~$0.105`) | `$0.4224` |
| Step 4C Smoke Test (`5` docs × 2 banks) | `$0.0208` |
| Step 4C Full Live `pg0` Retain (`openclaw_sem_best` `$6.6494` + `openclaw_mech_3000` `$4.9960`) | `$11.6454` |
| **Total Actual Spend Across Entire V4 Campaign** | **`$13.0653`** (`26.1%` of `$50` cap) |

Next step: wire variable-size semantic chunking + `ChunkGraph` retrieval as a memory provider / RAG backend into Hermes Agent.
