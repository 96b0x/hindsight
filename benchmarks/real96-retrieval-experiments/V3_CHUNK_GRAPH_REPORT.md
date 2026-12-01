# Real96 v3: Chunk-Graph Retrieval, Selective Bridges & Non-MLX / Durable-Object Results

> [!NOTE]
> Aggregate benchmark report over the frozen `96`-case OpenClaw/Hermes real-corpus suite (`n_positive = 89`, `n_negative = 7` absent-knowledge traps). All experiments run zero-GPU pure-Python `ChunkGraph` + non-MLX Stage-1 tracks (`Durable Obj / Serverless` `LexicalGraphStage1`, `CPU ONNX` `FlashRank`, and `Cloud HTTP` `jev-1.14`) alongside optional `Apple MLX` (`jina-reranker-v3-mlx`), reporting **`ORIG`**, **`V2PK`**, and **`V3CG`** (`v3_adj_plus_bridge`) side by side. Zero private queries, filenames, case IDs, or excerpts are included.

---

## 1. Executive Summary

- **Chunk-Graph Index Built in `2.22s` (Pure Python, Zero GPU):**
  - Over `985` documents / `23,579` chunks: **`22,594` adjacent**, **`2,996` explicit markdown/wikilink/file-path cross-doc edges**, and **`5,092` bounded shared-entity edges**.
- **New All-Time `16k` Peak (`79.8%` = `71/89`, `$0.00` Added Cost) via `V3CG` (`v3_adj_plus_bridge`):**
  - Adding `1-hop` `explicit_ref` Chunk-Graph bridges strictly into leftover budget atop `v2-b-clean-abs-glm-low` (`ORIG 67.4%`, `V2PK 74.2%`) lifts **`16k` from `78.6% → 79.8%` (`+1.2pp`, `71/89`)** with **zero regressions** on `4k` (`61.8%`) or `8k` (`74.2%`).
  - **`v3-cloud-cg-luna-low`** (`Cloud HTTP`, zero GPU/MLX, **`$3.09/1k`**, `p50 = 3.99s`, `0` fallbacks) ties the **`74.2%` `8k` peak** (`+7/-2` vs `exp1a`, 95% CI `[+1.1pp, +14.6pp]`, `+13/-2` vs `base-luna`) and reaches **`77.5%` at `16k`** (`cross_topic 16k = 42.9%`, `status 8k/16k = 56.2%/62.5%`).
  - **`v3-cloud-cg-glm-low`** (`Cloud HTTP`, `$3.53/1k`, `p50 = 2.47s`, `0` fallbacks) sets a new **`Src@1 = 60.7%`** (`+4.5pp` vs `v2`), **`MRR = 0.691`**, **`status@16k = 68.8%`**, and **`Abs R/P = 0.57 / 1.00`** (`0%` false abstentions).
- **Non-MLX / Zero-GPU Durable-Object Breakthrough (`v3-do-lexgraph-*`, Pure Python `15.9ms` Stage-1):**
  - `LexicalGraphStage1CrossEncoder` (`lexical-raw`, zero GPU, zero MLX, zero ONNX binary, **`$0.00/1k` Stage-1**) achieves **`84.3% @36`** (`85.4% CG<=36`) in **`15.9ms`** — matching paid `$2.24/1k` `jev-1.14` and running **`162×` faster** than CPU `FlashRank` ONNX (`2.592s`, `74.2%`).
  - **`v3-do-lexgraph-cg-luna-low`** (`$1.08/1k`, **`p50 = 2.63s`**, `0` fallbacks): ties all-time highest **`Src@1 = 60.7%`**, hits new overall records on **`Src@3 = 79.8%`** and **`MRR = 0.707`**, and reaches **`69.7%` at `8k` / `76.4%` at `16k`** (`cross_topic@16k = 57.1%`, `exact_fact = 100%`, `causal@16k = 100%`) — beating CPU ONNX `FlashRank` (`66.3% / 69.7%`, `5.52s`) and Apple MLX `16k` (`71.9%`, `8.39s`) without any ML accelerator!
  - **`v3-do-lexgraph-standalone`** (`$0.00/1k`, **`p50 = 16ms`**): **`Src@1 = 46.1%`**, `MRR = 0.573`, **`55.1%` at `8k` / `61.8%` at `16k`** — matching paid `$2.24/1k` `jev-standalone` at `$0.00` in `16ms`.

---

## 2. Phase 3A — Stage-3 Chunk-Graph Hydration Sweep (`$0.00` Extra Cost)

Evaluating on fixed `v2` rankings cleanly isolates `V3CG` (`hydrate_hits_v2` `adjacent-first` + up to `2` `1-hop` `explicit_ref` Chunk-Graph bridges in unused `8k`/`16k` budget):

| Base Ranking | Stage-3 Packing Profile | `4k` | `8k` | `16k` | `ctr8` |
|---|---|---:|---:|---:|---:|
| `v2-b-clean-abs-glm-low` | `v2_pack` (`p1_stitch_0_600_1200`) | `0.6180` | `0.7416` | `0.7865` | `0.1236` |
| `v2-b-clean-abs-glm-low` | **`g1_samedoc_explicit_bridge` (`V3CG`)** | `0.6180` | **`0.7416`** | **`0.7978 (+1.13pp)`** | `0.1236` |
| `v2-b-clean-luna-low` | `v2_pack` (`p1_stitch_0_600_1200`) | `0.5730` | `0.7191` | `0.7640` | `0.1236` |
| `v2-b-clean-luna-low` | **`g1_samedoc_explicit_bridge` (`V3CG`)** | `0.5730` | **`0.7191`** | **`0.7753 (+1.13pp)`** | `0.1236` |

**Design Guard Verified:** Unconstrained jumping to non-adjacent sections or per-hit `1500c` `8k` caps hurt `8k` (`-2.25pp` to `-3.37pp`), whereas keeping `adjacent-first` primary hydration and appending `explicit_ref` bridges strictly into unspent budget yields pure monotonic `16k` gains (`+1.13pp`) with zero `4k`/`8k` regressions and zero contradiction increase.

---

## 3. Phase 3B — Stage-1 Provider Speed & Gold Survival (`n = 89` Positive)

| Stage-1 Provider | Runtime Environment | `$/1k` S1 | `p50` S1 | Raw `@36` | Raw `@48` | `CG<=36` (`31+3+2`) |
|---|---|---:|---:|---:|---:|---:|
| `rrf` (fusion baseline) | Pure Python | `$0.00` | `0.000s` | `65/89 (73.0%)` | `67/89 (75.3%)` | `66/89 (74.2%)` |
| `flashrank` (`MiniLM-L-12-v2`) | CPU ONNX (`21.6MB`, zero GPU) | `$0.00` | `2.592s` | `66/89 (74.2%)` | `70/89 (78.6%)` | `66/89 (74.2%)` |
| `lexical-fact` (`LexicalGraph`) | Durable Obj / Serverless (zero ML) | `$0.00` | `0.012s` | `68/89 (76.4%)` | `72/89 (80.9%)` | `72/89 (80.9%)` |
| **`lexical-raw` (`LexicalGraph`)** | **Durable Obj / Serverless (zero ML)** | **`$0.00`** | **`0.016s`** | **`75/89 (84.3%)`** | **`76/89 (85.4%)`** | **`76/89 (85.4%)`** |
| `jev-1.14` (`TypeSafe`) | Cloud HTTP API (zero local GPU) | `$2.24` | `0.490s` | `73/89 (82.0%)` | `76/89 (85.4%)` | **`76/89 (85.4%)`** |
| `jina-mlx` (`v3-mlx`) | Apple Silicon Metal (optional GPU) | `$0.00` | `5.103s` | `73/89 (82.0%)` | `74/89 (83.2%)` | `74/89 (83.1%)` |

---

## 4. Phase 3C — Complete 9-Arm Real96 v3 Scoreboard (`n_pos = 89`, `n_neg = 7`)

All Stage-2 arms ran under a unified `31 + 3 + 2 <= 36` funnel with uniform `500c` `head+qwin` Stage-2 excerpts and `0` fallbacks:

| Arm | Tier / Runtime | `$/1k` | `p50` | `FB` | `ORIG 8k` | `Src@1` | `MRR` | `Abs R/P` | `V2PK 8k` | `V3CG 4k` | `V3CG 8k` | `V3CG 16k` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`v3-cloud-cg-glm-low`** | Cloud HTTP (`no MLX`) | `$3.53` | `2.47s` | `0` | `64.0%` | **`60.7%`** | `0.691` | `0.57 / 1.00` | `70.8%` | **`60.7%`** | `71.9%` | **`78.6%`** |
| **`v3-cloud-cg-luna-low`** | Cloud HTTP (`no MLX`) | `$3.09` | `3.99s` | `0` | **`65.2%`** | `49.4%` | `0.626` | `0.00 / 1.00` | **`74.2%`** | `57.3%` | **`74.2%`** | `77.5%` |
| `v3-do-lexgraph-standalone` | **Durable Obj** (`$0`) | **`$0.00`** | **`0.02s`** | `0` | `51.7%` | `46.1%` | `0.573` | `0.00 / 1.00` | `55.1%` | `46.1%` | `55.1%` | `61.8%` |
| **`v3-do-lexgraph-cg-luna-low`** | **Durable Obj** (`no ML`) | **`$1.08`** | **`2.63s`** | `0` | `60.7%` | **`60.7%`** | **`0.707`** | `0.00 / 1.00` | **`69.7%`** | `53.9%` | **`69.7%`** | **`76.4%`** |
| `v3-do-lexgraph-cg-glm-low` | **Durable Obj** (`no ML`) | `$1.67` | **`2.31s`** | `0` | `59.6%` | `55.1%` | `0.668` | **`0.71 / 1.00`** | `66.3%` | `53.9%` | `66.3%` | `76.4%` |
| `v3-cpu-flashrank-cg-luna-low` | CPU ONNX (`no MLX`) | `$0.83` | `5.52s` | `0` | `57.3%` | `48.3%` | `0.593` | `0.00 / 1.00` | `66.3%` | `53.9%` | `66.3%` | `69.7%` |
| `v3-cpu-flashrank-cg-glm-low` | CPU ONNX (`no MLX`) | `$1.31` | `4.91s` | `0` | `58.4%` | `55.1%` | `0.639` | `0.57 / 1.00` | `64.0%` | `53.9%` | `64.0%` | `67.4%` |
| `v3-mlx-cg-luna-low` | Apple MLX (optional) | **`$0.81`** | `8.39s` | `0` | `59.6%` | `48.3%` | `0.606` | `0.00 / 1.00` | `69.7%` | `58.4%` | `69.7%` | `71.9%` |
| `v3-mlx-cg-glm-low` | Apple MLX (optional) | `$1.26` | `7.53s` | `0` | `60.7%` | `51.7%` | `0.633` | `0.57 / 1.00` | `68.5%` | `56.2%` | `68.5%` | `75.3%` |

*(Reference ceiling from Phase 3A: `v2-b-clean-abs-glm-low` + `V3CG` = `61.8%` 4k / `74.2%` 8k / **`79.8%` 16k** at `$3.49/1k`.)*

---

## 5. Non-MLX Infrastructure Guide (Servers & Durable Objects)

| Deployment Environment | Recommended Profile | End-to-End Cost | `p50` | `8k / 16k` | Why Choose It |
|---|---|---:|---:|---:|---|
| **Cloudflare Durable Object / Serverless Edge** *(zero GPU, zero ONNX, zero MLX)* | `v3-do-lexgraph-cg-luna-low` *(or `standalone` at `$0`)* | **`$1.08/1k`** *(`$0.00`)* | **`2.63s`** *(`16ms`)* | **`69.7% / 76.4%`** *(`55.1% / 61.8%`)* | Pure-Python `LexicalGraphStage1` (`16ms`), tied-#1 `Src@1 = 60.7%`, highest `MRR = 0.707`, beats CPU FlashRank & paid v1 `exp1a` |
| **Standard CPU Linux / Container Server** *(no GPU, no MLX)* | `LexicalGraph` Stage-1 + `V3CG` *(beats `FlashRank` ONNX)* | **`$1.08–$1.67/1k`** | **`2.31–2.63s`** | **`66.3–69.7% / 76.4%`** | `2×–3×` faster and `+3.4pp` to `+6.7pp` higher `8k/16k` than CPU ONNX `FlashRank` without shipping ONNX runtimes |
| **Cloud HTTP Peak** *(zero local CPU/GPU compute)* | `v2-b-clean-abs-glm + V3CG` *(or `v3-cloud-cg-luna` at `$3.09`)* | `$3.49/1k` *(`$3.09`)* | `2.48s` *(`3.99s`)* | **`74.2% / 79.8%`** *(`74.2% / 77.5%`)* | Highest absolute accuracy (`+7/-0` at `8k`, `+1.2pp` at `16k` from Chunk-Graph bridges, `0%` false abstentions) |
| **Apple Silicon Workstation (Optional MLX)** | `v3-mlx-cg-luna-low` | `$0.81/1k` | `8.39s` | `69.7% / 71.9%` | Lowest Stage-2 API cost (`$0.81/1k`) when local Metal GPU is available and `8.4s` latency is acceptable |
