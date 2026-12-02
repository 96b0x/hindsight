# Real96 v5: OpenRouter-Only Stack (`google/gemini-embedding-2` 1536d + `typesafe/jev-1.14` + `openai/gpt-6-luna`) & Variable-Chunk Retrieval Fixes

> [!NOTE]
> Aggregate benchmark report over the frozen `96`-case real-corpus suite (`986` source documents, `21.63M` total characters, `n_positive = 89`, `n_negative = 7`). Runs **100% on OpenRouter** (`google/gemini-embedding-2` at `dimensions=1536` for pgvector HNSW `<=2000d`, `typesafe/jev-1.14` for chunk boundary scoring & `DecisionModelReranker`, and `openai/gpt-6-luna` for fact extraction & Stage-2 comparison) with **zero local embedding or cross-encoder models**. Zero private paths, queries, filenames, or corpus excerpts are included.

---

## 1. Architecture Changes Implemented (`exp/semantic-chunking`)

1. **`284a0c1fc` — `feat(retain): add character-budgeted boundary windows, soft length decay, orphan merge, and front-matter context header`**
   - **Larger boundary windows + explicit character budget pressure:** Upgraded `DecisionModelBoundaryScorer` (`max_window_chars=24000`, `max_block_chars=1800`, `default_max_chunk_chars=4500`) and `LLMBoundaryScorer` (`max_window_chars=28000`, `max_block_chars=900`, `default_max_chunk_chars=4500`) to display per-block and running cumulative char counts plus explicit `NO MORE THAN {limit} characters` instructions.
   - **Soft length-decaying threshold + trailing orphan merge:** Past `0.55 * hard_max_chars`, `segment_blocks_by_scores` gradually relaxes the split threshold to split long stretches at semantic boundaries before hitting `4500` chars; trailing tiny body chunks (`< min_chars`) merge back into the previous body chunk when the pair fits `<= hard_max_chars`.
   - **Front-matter context-header propagation:** `orchestrator.py` injects `format_frontmatter_context_header` (prioritizing `title`, `date`, `created`, `updated`, `status`, `tags`, `type`, `category`) into body chunks' extraction `context` without altering stored `chunks.chunk_text`.
2. **`ac083417b` — `feat(search): normalize variable-chunk BM25, collapse chunk fact fan-out, and cap per-chunk recall packing`**
   - **Length-normalized `chunk_bm25`:** Updated `pg/recall.py` (`retrieve_raw_chunk_fts_sql`) from `ts_rank_cd(...)` to `ts_rank_cd(..., 33)` (dividing rank by `1 + log(unique_words)` and document length) so longer semantic chunks do not distort term-density scoring.
   - **Per-chunk fact fan-out collapse (`collapse_chunk_duplicates`):** Added in `search/fusion.py` and wired into `memory_engine.py` before `trim_merged_candidates`: caps sibling memory units sharing a `chunk_id` at `max_per_chunk=2` when `len(merged_candidates) > max_candidates` so fact-dense semantic chunks cannot crowd out distinct chunks, while applying a gentle bounded log corroboration multiplier (`0.08 * log1p(hits - 1)`) to the top unit.
   - **Length-aware stitching & adaptive chunk token cap:** In `memory_engine.py` `recall_async`, gated `stitch_adjacent_chunk_window` on `len(chunk_text) < 1800` (avoiding redundant neighbor bloat on already multi-KB semantic chunks) and added `per_chunk_token_cap = min(650, max(256, request.max_chunk_tokens // 4))` when `len(chunk_ids_ordered) >= 4 and request.max_chunk_tokens >= 1024`, using `extract_head_and_query_window` + `truncate_to_tokens`.

---

## 2. Chunker & Schema Verification (`vector(1536)`, `0` Errors)

- **Isolated `pg0` schema:** Migrated via `run_migrations_for_schemas(db_url, ["public"], embedding_dimension=1536)`. Verified `memory_units.embedding == vector(1536)` with active per-bank pgvector HNSW indexes (`has_hnsw_index: true`).

### 25-Doc Calibration (`491,248` chars, `10` front-matter + `15` diverse body docs)

| Strategy | Model | Chunks (`FM`) | All Chars `min / p50 / p90 / p95 / max` | `> 4500c` | Body `< 250c` | Calls (`Err`) | Elapsed | Cost |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `mechanical_3000c` | — | `226 (0)` | `43 / 2625 / 2973 / 2978 / 2998` | `0` | `7` | — | — | `$0.0000` |
| `v5_jev_24k` | `typesafe/jev-1.14` | `334 (10)` | `94 / 919 / 3649 / 3873 / 4500` | `0` | `5` | `33 (0)` | `3.04s` | `$0.0104` |
| `v5_luna_28k` | `openai/gpt-6-luna` | `295 (10)` | `94 / 1255 / 3670 / 4060 / 4500` | `0` | `5` | `29 (0)` | `21.32s` | `$0.0158` |

### Full-Corpus Re-Chunking (`986` Docs, `21.63M` Chars): V4 Jev vs V5 Jev vs Mechanical

| Metric | V4 Jev (`11k`, prior run) | V5 Jev (`24k` + char budget/decay/orphan) | V5 Mechanical `3000c` |
|---|---:|---:|---:|
| Corpus chunks (`FM`) | `14,419 (250)` | `13,870 (250)` (`-549` fragments) | `9,149 (0)` |
| Stored DB chunks (`chunks` table) | `14,382` | `13,833` | `9,104` |
| DB Chunk Chars (`min / p50 / p90 / max / mean`) | `1 / 952 / 4008 / 4500 / 1496.3` | `1 / 1046 / 4024 / 4500 / 1556.3` | `3 / 2718 / 2980 / 3000 / 2363.4` |
| Body orphans `< 250c` / `> 4500c` (`corpus`) | — / `0` | `96` (`0.70%` of body) / `0` | `168` / `0` |
| API calls (`errors`) / elapsed / cost | `2,017 (0)` / `67.48s` / `$0.3451` | **`1,287 (0)`** / **`60.89s`** / `$0.4225` | `$0.0000` |

Enlarging Jev's window from `11k` to `24k` reduced total chunk boundary API calls by **`36.2%`** (`2,017 -> 1,287`), raised median stored chunk size by **`+9.9%`** (`952 -> 1046`), kept hard overflows at **`0`**, and trimmed tiny body fragments below `250` chars down to `96` (`0.70%`) across 13,620 body chunks.

---

## 3. Live `pg0` End-to-End `real96` Retrieval A/B (`Budget.MID`, `986` Docs)

### Stage-0/1 Operational & Source-Recall Comparison

| Metric | V4 Sem (`bge-small` + `hs-rerank-1`) | V5 Mech `3000c` (`gemini-2` + `Jev`) | **V5 Sem Jev (`gemini-2` + `Jev` + fixes)** | **V5 Sem + Stage-2 `Luna`** |
|---|---:|---:|---:|---:|
| Documents / errors | `986 / 0` | `986 / 0` | **`986 / 0`** | `986 / 0` |
| Extracted facts (`memory_units`) | `32,917` | `28,054` | **`32,600` (`+16.2%` vs Mech)** | `32,600` |
| Recall latency `p50 / p95` | `2.282s / 2.920s` | `1.365s / 1.994s` | **`1.409s / 2.314s`** (`-38%` p50 vs V4) | `+45.95s` batch (`96q`) |
| `hit_in_results` (`n=89`) | `0.8989` | `0.9775` | **`0.9775`** (`+7.86pp` vs V4) | `0.9775` |
| **`hit_at_10_rate`** | `0.8202` | `0.8876` | **`0.9213`** (`+10.11pp` vs V4, `+3.37pp` vs Mech) | **`0.9101 @ 5`** |
| **`Src@1`** | `0.4831` | `0.5056` | `0.4719` | **`0.5955`** (`+12.36pp`) |
| **`MRR@10`** | `0.5901` | `0.6355` | **`0.6158`** (`+0.0257` vs V4) | **`0.7167`** |

### Completeness Across Native & Hydrated Readouts (`4k / 8k / 16k` chars)

| Readout | V4 Sem (`bge-small` + `hs-rerank-1`) | V5 Mech `3000c` (`gemini-2` + `Jev`) | **V5 Sem Jev (`gemini-2` + `Jev` + fixes)** | **Delta V5 Sem vs V4 / V5 Mech (`16k`)** |
|---|---|---|---|---|
| **Native `facts_only`** | `0.3483 / 0.4045 / 0.4607` (`cov16=0.7436, nDCG5=0.4999`) | `0.3820 / 0.4157 / 0.4719` (`cov16=0.7404, nDCG5=0.5377`) | **`0.3933 / 0.4494 / 0.4831`** (`cov16=0.7738, nDCG5=0.5410`) | `+2.24pp` / `+1.12pp` |
| **Native `facts_plus_db_chunks`** | `0.5281 / 0.5955 / 0.6517` (`cov16=0.8232, nDCG5=0.5866`) | `0.5056 / 0.6404 / 0.7528` (`cov16=0.8669, nDCG5=0.6479`) | **`0.5955 / 0.7191 / 0.7978`** (**`cov16=0.8989`**, `nDCG5=0.6174`) | **`+14.61pp` / `+4.50pp`** |
| `V2` hydrated | `0.5169 / 0.5506 / 0.6966` | `0.5281 / 0.6404 / 0.6854` | **`0.5955 / 0.7079 / 0.7640`** | `+6.74pp` / `+7.86pp` |
| `V3CG` uncapped | `0.5169 / 0.5506 / 0.6966` | `0.5281 / 0.6404 / 0.6854` | **`0.5955 / 0.7079 / 0.7640`** | `+6.74pp` / `+7.86pp` |
| **`V3CG` `cap 2000/2800`** | `0.5169 / 0.6180 / 0.6966` (`cov16=0.8358, nDCG5=0.5946`) | `0.5281 / 0.6404 / 0.7528` (`cov16=0.8652, nDCG5=0.6541`) | **`0.5955 / 0.7416 / 0.7753`** (`cov16=0.8938, nDCG5=0.6223`) | **`+7.87pp` / `+2.25pp`** |
| **V5 Sem + Stage-2 `Luna` (`V3CG cap`)** | — | — | **`0.6742 / 0.7640 / 0.8427`** (**`cov16=0.9292, nDCG5=0.7203`**) | **`+14.61pp` vs V4** |

### Per-Category Gains (`metrics_facts_plus_db_chunks` unless noted)

- **`multilingual` (`n=6`):** Jumped from V4 Semantic `0.1667 / 0.1667 / 0.1667` (`Src@1 = 0.0000, MRR = 0.0370`) to **`0.6667 / 0.8333 / 1.0000`** (`Src@1 = 0.3333, MRR = 0.5333`) with `gemini-embedding-2` + `Jev`, and **`0.8333 / 1.0000 / 1.0000`** (`V3CG cap`, `Src@1 = 0.5000, MRR = 0.6042`) with Stage-2 `Luna`.
- **`causal` (`n=14`):** V5 Sem reached **`0.7143 / 0.9286 / 0.9286`** on native `facts_plus_db_chunks` vs **`0.5000 / 0.7143 / 0.8571`** on V5 Mech (`+21.43pp @ 4k/8k`), and **`1.0000 @ 16k`** with Stage-2 `Luna`.
- **`exact_fact` (`n=16`):** V5 Sem reached **`0.8125 / 1.0000 / 1.0000`** on native `facts_plus_db_chunks`, and **`1.0000 / 1.0000 / 1.0000`** across `4k/8k/16k` with Stage-2 `Luna`.
- **`preference` (`n=8`):** V5 Sem jumped to **`0.8750 / 0.8750 / 1.0000`** on native `facts_plus_db_chunks` (`Src@1 = 0.8750, MRR = 0.9375`) vs V5 Mech `0.3750 / 0.6250 / 0.7500` (`Src@1 = 0.5000`).
- **`status` (`n=16`):** V5 Sem improved native `facts_plus_db_chunks` to **`0.5000 / 0.6250 / 0.6875`** vs V5 Mech `0.3125 / 0.3750 / 0.5625`.
- **`temporal` (`n=14`):** `V3CG cap 8k/16k` hit `0.9286 / 1.0000` (V5 Sem) and `1.0000 / 1.0000` (with Stage-2 `Luna`).
- **Remaining gap:** `cross_topic` (`n=14`) remained lowest on native `facts_plus_db_chunks` (`0.2143 @ 16k`), though Stage-2 `Luna` raised `cross_topic` `Src@1` from `0.1429 -> 0.6429` (`MRR = 0.7381`) and `V3CG cap 16k` to `0.3571`.

---

## 4. OpenRouter Spend Breakdown (Zero Local Models)

| Component | Usage | Spend (`USD`) |
|---|---|---:|
| 25-doc Calibration (`V5 Jev` + `V5 Luna`) | `33 + 29` calls (`0` errors) | `$0.0262` |
| Full `986`-doc V5 Jev Semantic Chunking | `1,287` calls, `10,059,431` in tokens (`0` errors) | `$0.4225` |
| Retain LLM (`v5_sem_jev_gemini2`, `openai/gpt-6-luna`) | `42.03M` in / `4.62M` out (`986` docs, `0` errors) | `$6.5122` |
| Embeddings (`v5_sem_jev_gemini2`, `gemini-embedding-2` `1536d`) | `32,600` facts (`~3.64M` est. tokens, `0` errors) | `~$0.7272` |
| Retain LLM (`v5_mech_3000_gemini2`, `openai/gpt-6-luna`) | `29.68M` in / `4.02M` out (`986` docs, `0` errors) | `$4.9786` |
| Embeddings (`v5_mech_3000_gemini2`, `gemini-embedding-2` `1536d`) | `28,054` facts (`~3.25M` est. tokens, `0` errors) | `~$0.6509` |
| Live Recall `DecisionModelReranker` (`Jev`, `96q × 2` banks) | `304 + 303` calls (`11.66M` in tokens, `0` errors) | `$0.4898` |
| Live Query Embeddings (`gemini-embedding-2`, `96q × 2` banks) | `192` texts (`~6,050` est. tokens, `0` errors) | `~$0.0012` |
| **Accounted V5 Total** | **All live 2-bank stages** | **`$13.8086`** |

*(Note: `stage2_luna_on_live` executed `96` top-25 calls cleanly in `45.95s` with `0` errors, though the benchmark wrapper read `0` for `input_tokens/output_tokens/cost_usd` because `LLMProvider.call` returns the completion object rather than a `(res, usage)` tuple when `return_usage=False`. Combined V4 `$13.0653` + V5 `$13.8086` + Stage-2 telemetry delta remains well under the `$50` campaign cap.)*
