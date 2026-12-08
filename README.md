# Maya-P100

GLM-5.3-Flash on Tesla P100s with **tensor parallel**: every layer is split across all the cards, so they work on each
token at the same time instead of taking turns. Built on [Project Maya](https://github.com/mw00/project-maya) v1.1.90
with KaneQuah's Pascal kernels ([mw00/project-maya#952](https://github.com/mw00/project-maya/pull/952)).

**In short:** one conversation writes 7-18% faster than stock Maya + PR #952, prompts read 26-145% faster, and with
several conversations at once it is now within 2-5% of stock on three cards and level on two.

![Maya-P100 against stock Project Maya + PR #952 on 3x Tesla P100](docs/images/p100-tp-3card.png)

## Results

GLM-5.3-Flash Maya-S24 (89 GB of experts) on one server: i9-7900X (10 cores / 20 threads), 92 GB DDR4, Tesla P100 16 GB
cards on PCIe 3.0. Stock is Project Maya v1.1.90 with PR #952 on the same server, with its default settings (MTP
drafting). Means of two interleaved rounds with a fresh server each: 400-token answers at temperature 0.7, prompts of 2K
and 8K tokens. One conversation runs on a one-slot server (each engine's best); two and four run on a four-slot server.
8 December 2026.

### 3x Tesla P100 (PCIe 3.0 x16 / x16 / x8)

| tok/s | stock + PR #952 | Maya-P100 | |
| --- | ---: | ---: | ---: |
| decode, 1 conversation | 25.4 | **27.3** | +7% |
| decode, 2 conversations (total) | **27.4** | 26.8 | -2% |
| decode, 4 conversations (total) | **29.8** | 28.3 | -5% |
| 2K-token prompt | 182, first token 11.3 s | **293, first token 7.0 s** | +61% |
| 8K-token prompt | 260, first token 31.5 s | **328, first token 25.0 s** | +26% |

### 2x Tesla P100 (PCIe 3.0 x16 / x16)

![Maya-P100 against stock Project Maya + PR #952 on 2x Tesla P100](docs/images/p100-tp-2card.png)

| tok/s | stock + PR #952 | Maya-P100 | |
| --- | ---: | ---: | ---: |
| decode, 1 conversation | 17.1 | **20.1** | +18% |
| decode, 2 conversations (total) | 18.8 | **19.1** | +2% |
| decode, 4 conversations (total) | 18.8 | **19.3** | +3% |
| 2K-token prompt | 137, first token 15.0 s | **336, first token 6.1 s** | +145% |
| 8K-token prompt | 193, first token 42.4 s | **368, first token 22.3 s** | +91% |

Two cards read prompts faster than three here: the third card sits on a PCIe x8 link and every card waits for the
slowest. All answers were coherent; quality checks are described under "How it was checked".

## Settings

Full settings for 2, 3 and 4 cards, the build steps, the benchmark used above and what to report back are in
**[docs/P100-SETTINGS.md](docs/P100-SETTINGS.md)**. The short version:

```sh
# 3 cards, one conversation (one-slot server, --max-context 32768)
MAYA_GLM_TP=3 MAYA_GLM_TP_WEIGHTS=355,355,290 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 \
./maya.sh --config <one-slot>.json

# 3 cards, several conversations (four-slot server, --max-context 131072 --kv int8 --parallel 4)
MAYA_GLM_TP=3 MAYA_GLM_TP_WEIGHTS=355,355,290 MAYA_GLM_NO_MTP=1 MAYA_GLM_WIN_BATCH=0 \
MAYA_GLM_CPU_LANE=5 MAYA_GLM_TP_LANE_SCALE=1.5 \
MAYA_GLM_ROWS_BATCH=1 MAYA_GLM_ROWS_ATTN=1 MAYA_GLM_ROWS_SMALL=1 MAYA_GLM_SKIP_EMPTY=1 \
./maya.sh --config <four-slot>.json

# 2 cards, one or several conversations
MAYA_GLM_TP=2 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 ./maya.sh --config <config>.json
```

`355,355,290` gives the x8 card a smaller share; with equal links leave `MAYA_GLM_TP_WEIGHTS` unset. **Four cards:**
the code supports 2-8, and docs/P100-SETTINGS.md gives derived settings and a dry-run check (`MAYA_GLM_TP_PLAN_ONLY=1`),
but four cards have not been run here. Results from four-card machines are very welcome.

You need a CUDA 12.x toolkit, which still targets `sm_60`; CUDA 13 dropped Pascal. Build and install as Project Maya
does (see [docs/PROJECT_MAYA_README.md](docs/PROJECT_MAYA_README.md)).

| setting | what it does |
| --- | --- |
| `MAYA_GLM_TP=<n>` | tensor parallel over the first n cards of the config |
| `MAYA_GLM_TP_WEIGHTS=a,b,...` | each card's share of the heads and expert slices (default: equal) |
| `MAYA_GLM_NO_MTP=1` | leave the NextN drafting block out (drafting does not pay under tensor parallel; its VRAM goes to experts) |
| `MAYA_GLM_CPU_LANE=<threads>` | CPU threads per card for experts not in VRAM (about three quarters of the CPU's threads in total, divided by the card count) |
| `MAYA_GLM_TP_LANE_SCALE=1.5` | with several conversations, plan the CPU/PCIe split as if the CPU were this much slower (every card's CPU lane runs at once); a lone conversation keeps the measured split |
| `MAYA_GLM_ROWS_BATCH`, `ROWS_ATTN`, `ROWS_SMALL`, `SKIP_EMPTY` | upstream switches that batch the per-conversation work of a step; identical answers in our checks |
| `MAYA_GLM_WIN_BATCH=0` | the faster verify-window path on NVIDIA |
| `MAYA_GLM_TP_PLAN_ONLY=1` | print how the model would be split across the cards, load nothing |
| `MAYA_GLM_TP_SHARED_WARM=0` | load each card on its own, as before (slower) |
| `MAYA_GLM_TP_PREFILL=0` | read prompts through the verify window instead of the batched path |

## How it works

- **Tensor parallel decode.** Each card holds a share of every layer: its attention heads (20 / 22 / 22 of 64 on three
  cards) and a slice of every expert's FFN. Each layer ends in two sums of the cards' partial results, done on the host
  over mapped pinned memory in a fixed card order, so every card gets the same bits.
- **Expert tiers per card.** Each card caches its slices of the most used experts in VRAM; the rest sit in a pinned RAM
  tier, and a miss is pulled over PCIe or computed by a CPU lane.
- **Batched prompt reading.** All cards run the batched prompt path on their own heads and FFN slices at once; the
  partial sums cross between the cards by peer copies and are added in card order.
- **Several conversations.** Each step serves every active conversation; the CPU/PCIe split is planned for a shared
  CPU, and the per-conversation attention and mixing run batched.
- **Shared warm-up.** Each expert is read from disk once and every card's slice is cut from that read.
- **Uneven shares.** A card on a slower link gets a smaller share and keeps more of its experts in VRAM.

## What limits it

Decode on these cards is limited by the experts that are **not** in VRAM, not by the GPUs' math. With one conversation
on three cards a token takes about 40 ms: about 11 ms pulling missing experts over PCIe, 4-7 ms at the cross-card sums
(mostly cards finishing at different times), 4-5 ms waiting on the CPU lane and about 15 ms of GPU work. With four
conversations a step went from 187 ms to 145 ms in this version; pulling missed experts over PCIe (about 54 ms) is now the
largest part. Stock keeps about 4.7 GB more VRAM for experts with four slots, because under tensor parallel every card
holds a full copy of the attention cache; that is most of the remaining gap at four conversations.

Measured and left off by default (no gain on this machine, answers checked): prefetching the next layer's experts,
overlapping fetches with the experts already in VRAM, the same experts on every card, an AVX-512BW CPU kernel for
IQ2_XXS without VBMI, MTP drafting under tensor parallel, grouped experts across conversations, and overlapping each
conversation's CPU wait with the next one's GPU work.

## How it was checked

- At temperature 0, the batched-step switches give answers identical to running without them.
- The CPU/PCIe split change moves some experts between the CPU lane (q8_K activations) and the GPUs (q8_1); both sum
  in fp32. Its answers were coherent and scored the same as the default on two 24-question answer sets (facts and
  harder arithmetic, four at once).
- Several conversations at once are not bit-repeatable even in stock form (the conversations start at different
  times), so those were judged per answer and on the answer sets.

## Credits and licence

[Project Maya](https://github.com/mw00/project-maya) by Peasant Smith and its contributors. The Pascal kernels this
builds on are KaneQuah's ([mw00/project-maya#952](https://github.com/mw00/project-maya/pull/952)). MIT, as upstream:
see [LICENSE](LICENSE). Upstream's own README is kept at [docs/PROJECT_MAYA_README.md](docs/PROJECT_MAYA_README.md).
