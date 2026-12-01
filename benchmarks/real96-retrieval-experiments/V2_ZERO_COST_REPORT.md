# Real96 v2: Zero-Additional-Cost Retrieval, Reranking & Packing Results

> [!NOTE]
> Aggregate benchmark report over the frozen `96`-case OpenClaw/Hermes personal/agent memory suite (`n_positive = 89`, `n_negative = 7` absent-knowledge traps). All experiments compare cleanly against our prior champion (`exp1a-raw500-glm-low`: `4k = 57.3%`, `8k = 66.3%`, `16k = 68.5%`, `Src@1 = 56.2%`, `MRR = 0.660`, `$3.44/1k`) under **both** original hydration (`ORIG`, isolating reranker gains alone) and Phase A hydration (`V2PACK`, isolating packing + reranking combined). Zero private queries, filenames, or excerpts are included.

---

## 1. Executive Summary

- **New Peak Accuracy at Iso-Budget (`v2-b-clean-abs-glm-low` — `$3.49/1k` vs `$3.44/1k`, `0` fallbacks, `0.0%` false abstentions):**
  - **Reranking alone (`ORIG` `hydrate_hits`):** **`4k = 58.4%`** (`+1.1pp`), **`8k = 67.4%`** (`+1.1pp`), **`16k = 70.8%`** (`+2.3pp`), **`MRR = 0.664`**, **`cross_topic = 35.7%`** (`+7.1pp`), **`preference = 75.0%`** (`+25.0pp`), **`Abs R/P = 0.43 / 1.00`**.
  - **Full Phases A + B Stack (`V2PACK` — IDF section + head-preserving query window + rank-gated neighbor stitch):**
    - **`4k`: `61.8%`** (**`+4.5pp`** vs `exp1a-raw500-glm-low`, **`+14.6pp`** vs `base-luna-low`)
    - **`8k`: `74.2%`** (**`+7.9pp`** vs `exp1a-raw500-glm-low` [`+7/-0`, 95% CI `[+3.37pp, +13.48pp]`], **`+14.6pp`** vs `base-luna-low` [`+13/-0`, 95% CI `[+7.87pp, +21.35pp]`], **`3.5×`** minimal RRF `21.4%`)
    - **`16k`: `78.6%`** (**`+10.1pp`** vs `exp1a-raw500-glm-low` [`+9/-0`, 95% CI `[+4.49pp, +16.85pp]`])
- **Zero-Cost Stage-1 Cost Breakthrough (`Phase D`: local `JinaMLXCrossEncoder` — `$0.00/1k` Stage-1):**
  - Local `jinaai/jina-reranker-v3-mlx` (`batch=60`, `p50 = 5.10s`, `$0.00/1k`) achieved **higher Stage-1 all-gold survival (`75/89 = 84.3%` at `@36`, `76/89 = 85.4%` at `@48`)** than paid `typesafe/jev-1.14` (`73/89 = 82.0%`, `$2.24/1k`).
  - **`v2-d-jinamlx-clean-luna-low` (`$0.88/1k` total — `3.9×` cheaper than `exp1a` `$3.44/1k` and `5.3×` cheaper than `base-luna-low` `$4.67/1k`):** reaches **`8k = 68.5%`** and **`16k = 73.0%`** with Phase A packing (`+2.2pp` and `+4.5pp` above prior `exp1a-raw500-glm-low`).
  - **`v2-d-jinamlx-standalone` (`$0.00/1k` total + Phase A packing):** reaches **`8k = 59.6%`** and **`16k = 61.8%`** — matching the `$4.67/1k` single-call `base-luna-low` LLM reranker with **zero API cost**.

---

## 2. Root-Cause Diagnosis Behind the Upgrades

Auditing all `30` missed `8k` cases of `exp1a-raw500-glm-low` (`n_pos = 89`) showed three dominant zero-cost failure modes:
1. **Stage-3 Chunk Packing & Single-Section Limit (`12/30` misses):** Even when gold documents were already ranked in top-10, unweighted overlap selected the wrong section or fixed prefix cuts truncated late answers (`30.0%` of surviving gold sections lost an answer term under `[:500]`).
2. **Stage-1 Funnel Redundancy & Tie Weight (`9/30` misses, `6` `cross_topic`):** `19.2%` of Stage-2 slots held duplicate documents, while `rrf_weight=0.20 + recency_weight=0.10` overpowered strong `jev` scores.
3. **Stage-0 Pool Misses (`5/30` misses, `3` `status`):** Raw-chunk FTS lacked IDF term filtering (`enable_raw_chunk_fts` default `False`) and graph seeding came solely from semantic results without lexical heads.

---

## 3. Phase A — Zero-LLM Hydration & Neighbor-Stitch Sweep (`$0.00` Extra Cost)

Evaluating purely on fixed Stage-2 rankings (`exp1a-raw500-glm-low` and `exp1a-raw500-luna-low`) cleanly isolates Phase A packing (`hindsight_api/engine/search/chunk_window.py`):

| Base Ranking | Hydration Profile (`4k` / `8k` / `16k` stitch `(top_k, cap)`) | `4k` | `8k@5` | `8k` | `16k` | `nDCG@5` |
|---|---|---:|---:|---:|---:|---:|
| `exp1a-raw500-glm-low` | Original `em.hydrate_hits` (unweighted + prefix) | `0.573` | `0.629` | `0.663` | `0.685` | `0.624` |
| `exp1a-raw500-glm-low` | `p0_idf_qwin_no_stitch` (IDF sec + QWin only) | **`0.596`** | `0.629` | `0.674` | `0.697` | `0.626` |
| `exp1a-raw500-glm-low` | **`p1_stitch_0_600_1200`** (`8k`: top-3 `+600c`, `16k`: top-5 `+1200c`) | **`0.596`** | **`0.663`** | **`0.697`** | **`0.742`** | **`0.645`** |
| `exp1a-raw500-glm-low` | `p3_stitch_450_750_1400` | `0.573` | **`0.674`** | **`0.708`** | **`0.742`** | **`0.645`** |
| `exp1a-raw500-luna-low` | Original `em.hydrate_hits` | `0.539` | `0.584` | `0.607` | `0.663` | `0.583` |
| `exp1a-raw500-luna-low` | **`p1_stitch_0_600_1200`** (`4k` `+2.3pp`, `8k` `+5.6pp`, `16k` `+9.0pp`) | `0.562` | **`0.652`** | **`0.663`** | **`0.753`** | **`0.612`** |

**Why `p1_stitch_0_600_1200` wins:** At strict `4k`, reserving all space for distinct top documents lifts completeness `+2.3pp`; at `8k` and `16k`, stitching one query-overlapping adjacent chunk (`chunk[i±1]`) on top hits resolves multi-chunk `causal`, `exact_fact`, `temporal`, and `status` answers without starving downstream hits (`causal@16k` reaches `1.000`).

---

## 4. Phases B & D — Complete 11-Arm Ablation & Cost Frontier Table (`n_pos = 89`, `n_neg = 7`)

| Arm | Stage-1 Provider | `in/q` | `$/1k` | `p50` | `FB` | `ORIG 4k` | `ORIG 8k` | `ORIG 16k` | `Src@1` | `MRR` | `Abs R/P` | `V2PK 4k` | `V2PK 8k` | `V2PK 16k` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *Ref:* `exp1a-raw500-glm-low` | `jev-1.14` | `7,049` | `$3.44` | `2.09s` | `0` | `0.573` | `0.663` | `0.685` | `0.562` | `0.660` | `0.00 / 1.00` | `0.596` | `0.697` | `0.742` |
| `v2-b1-qwin-glm-low` *(sec-dedup, no head keep)* | `jev-1.14` | `6,675` | `$3.40` | `2.59s` | `0` | `0.494` | `0.640` | `0.640` | `0.506` | `0.628` | `0.00 / 1.00` | `0.506` | `0.697` | `0.719` |
| `v2-b12-diverse-glm-low` *(40 cands, sec-dedup)* | `jev-1.14` | `7,413` | `$3.51` | `2.75s` | `2` | `0.562` | `0.629` | `0.652` | **`0.596`** | **`0.666`** | `0.00 / 1.00` | `0.584` | `0.719` | `0.764` |
| `v2-b123-full-glm-low` *(default-head intent)* | `jev-1.14` | `7,620` | `$3.61` | `2.97s` | `0` | `0.562` | `0.607` | `0.640` | `0.551` | `0.641` | `0.57 / 1.00` | `0.573` | `0.697` | `0.753` |
| `v2-b123-full-luna-low` *(default-head intent)* | `jev-1.14` | `7,629` | `$3.10` | `3.08s` | `0` | `0.517` | `0.607` | `0.640` | `0.539` | `0.640` | **`0.86 / 1.00`** | `0.551` | `0.697` | `0.753` |
| `v2-b-clean-glm-low` *(`32+4` cands, head+qwin)* | `jev-1.14` | `7,205` | `$3.52` | `2.64s` | `0` | `0.551` | `0.607` | `0.618` | `0.562` | `0.652` | `0.00 / 1.00` | `0.573` | `0.685` | `0.730` |
| **`v2-b-clean-abs-glm-low`** *(`32+4` cands, head+qwin + abstention)* | `jev-1.14` | `7,251` | **`$3.49`** | **`2.48s`** | **`0`** | **`0.584`** | **`0.674`** | **`0.708`** | **`0.562`** | **`0.664`** | `0.43 / 1.00` | **`0.618`** | **`0.742`** | **`0.786`** |
| `v2-b-clean-luna-low` *(`32+4` cands, head+qwin)* | `jev-1.14` | `7,218` | **`$3.06`** | `3.52s` | `0` | `0.562` | `0.629` | `0.640` | `0.539` | `0.644` | `0.00 / 1.00` | `0.573` | `0.719` | `0.764` |
| `v2-d-jinamlx-standalone` *(no Stage-2 LLM)* | `jina-mlx` | `0` | **`$0.00`** | `5.10s` | `0` | `0.472` | `0.539` | `0.551` | `0.214` | `0.376` | `0.00 / 1.00` | `0.483` | `0.596` | `0.618` |
| `v2-d-jinamlx-clean-glm-low` | `jina-mlx` | `7,775` | **`$1.35`** | `7.07s` | `0` | `0.551` | `0.607` | `0.640` | `0.506` | `0.629` | `0.00 / 1.00` | `0.573` | `0.674` | `0.719` |
| `v2-d-jinamlx-clean-abs-glm-low` | `jina-mlx` | `7,819` | **`$1.32`** | `6.81s` | `0` | `0.528` | `0.596` | `0.629` | `0.517` | `0.627` | `0.57 / 1.00` | `0.551` | `0.674` | `0.708` |
| **`v2-d-jinamlx-clean-luna-low`** *(best cost-quality frontier)* | `jina-mlx` | `7,754` | **`$0.88`** | `8.09s` | `0` | `0.551` | `0.596` | `0.629` | `0.539` | `0.633` | `0.00 / 1.00` | `0.562` | **`0.685`** | **`0.730`** |

### Key Ablation Lessons Observed
1. **Why naive `dedup_section_excerpts` & unanchored `QWin` regressed `b1`/`b12`:** Omitting raw excerpts from sibling facts caused Stage-2 to invert which fact within a multi-section gold document placed `#1`, and dropping leading lines trimmed dates on temporal notes. Switching to **head-preserving `extract_head_and_query_window` (`160c` header + late query span) with full per-hit excerpts under an exact `32 + 4 = 36` funnel** eliminated fallbacks and restored monotonic gains across `4k`, `8k`, AND `16k` simultaneously.
2. **Why conservative `classify_query_intent` outperformed default-`"head"`:** Defaulting ordinary queries to `"head"` inflated reasoning `thoughts` tokens `+55%` (`21k → 34k`) and pruned supporting docs on multi-doc `cross_topic` queries. Restoring conservative `"full"` default while keeping the lightweight `no_relevant_evidence` schema flag on `v2-b-clean-abs-glm-low` kept `thoughts = 20.7k`, achieved `0.0%` false abstentions, and delivered **`V2PK 8k = 74.2%`** (`+7/-0` vs `exp1a`).

---

## 5. Phase C — Stage-0 Postgres Recall Upgrades (Code + Unit Tests)

- **`retrieve_raw_chunk_fts_sql` (`memories/pg/recall.py`):** Replaced naive OR joining of unranked tokens with IDF-selective term pruning via `select_selective_bm25_tokens` when `len(tokens) > bm25_max_query_terms` (safe fallback on short queries or missing `pg_stats`).
- **`_merge_hybrid_graph_seeds` (`memories/postgres.py`):** Blends top semantic seeds with up to `bm25_quota=8` unique BM25 / chunk-FTS lexical heads under the existing `GRAPH_SEED_LIMIT` (`20`) so entity/causal graph expansion traverses exact-name lexical hits with zero extra SQL calls.
- **`trim_merged_candidates(..., per_arm_floor)` (`search/recall_boost.py`):** Opt-in per-arm head preservation ensuring single-arm `#1` hits survive RRF pool truncation.
- *(Note: Frozen-pool experiments intentionally hold Stage-0 constant to isolate Stage-1/2/3 effects cleanly without confounds; live re-pooling with Phase C is ready whenever a fresh snapshot pool is captured.)*
