# Maya-p100

GLM-5.3-Flash on Tesla P100s, with **tensor parallel**: every layer is split over all the cards, so the cards work on
each token at the same time instead of taking turns. Built on [Project Maya](https://github.com/mw00/project-maya)
v1.1.90 with KaneQuah's Pascal kernels ([mw00/project-maya#952](https://github.com/mw00/project-maya/pull/952)).

![Maya-p100 against stock Project Maya + PR #952 on 3x Tesla P100](docs/images/p100-tp-3card.png)

## Results

GLM-5.3-Flash Maya-S24 (89 GB of experts), i9-7900X, 92 GB DDR4. Stock is Project Maya v1.1.90 with PR #952 on the same
server, with its default settings (MTP drafting). Means of two interleaved rounds with a fresh server each: 400-token
answers at temperature 0.7, prompts of 2K and 8K tokens. One conversation runs on a one-slot server (each engine's
best); two and four run on a server with four slots.

### 3x Tesla P100 (PCIe 3.0 x16 / x16 / x8)

| | stock + PR #952 | Maya-p100 | |
| --- | ---: | ---: | ---: |
| decode, 1 conversation | 24.1 tok/s | **26.1 tok/s** | +8% |
| decode, 2 conversations (total) | **27.3 tok/s** | 24.6 tok/s | -10% |
| decode, 4 conversations (total) | **29.8 tok/s** | 25.3 tok/s | -15% |
| 2K-token prompt | 180 tok/s, first token 11.5 s | **283 tok/s, 7.3 s** | +57% |
| 8K-token prompt | 257 tok/s, first token 32.0 s | **322 tok/s, 25.5 s** | +25% |
| load | 222 s | 264 s | |

### 2x Tesla P100 (PCIe 3.0 x16 / x16)

![Maya-p100 against stock Project Maya + PR #952 on 2x Tesla P100](docs/images/p100-tp-2card.png)

| | stock + PR #952 | Maya-p100 | |
| --- | ---: | ---: | ---: |
| decode, 1 conversation | 17.0 tok/s | **20.1 tok/s** | +18% |
| decode, 2 conversations (total) | **18.4 tok/s** | 17.6 tok/s | -4% |
| decode, 4 conversations (total) | **18.4 tok/s** | 17.7 tok/s | -4% |
| 2K-token prompt | 135 tok/s, first token 15.4 s | **327 tok/s, 6.3 s** | +142% |
| 8K-token prompt | 190 tok/s, first token 43.2 s | **364 tok/s, 22.6 s** | +92% |
| load | 234 s | 261 s | |

Two cards read prompts faster than three: the third card sits on a PCIe x8 link and every card waits for the slowest.

### Run details

| | 3 cards | 2 cards |
| --- | --- | --- |
| Drafting | off (stock: MTP, about 70% of drafts accepted) | off (stock: MTP, about 71%) |
| Context, K/V | 32K, int8 latent (131K with streaming on the four-slot server) | the same |
| VRAM hit rate of the routed experts | 80% (stock 82%) | 66-67% (stock 67%) |
| VRAM free a card after the run | 0.5 / 0.5 / 0.6 GiB | 0.5 / 0.5 GiB |
| System RAM, peak | engine 68 GiB with a 62 GB pinned expert tier; machine 72 of 92 GiB | engine 75 GiB (71 GB tier); machine 78 of 92 GiB |
| Four-slot server | engine 83 GiB, machine 87 of 92 GiB | engine 85 GiB, machine 88 of 92 GiB |

## What limits it

Decode on these cards is limited by the experts that are **not** in VRAM, not by the GPUs' math. About 39% of the
experts fit in three cards' VRAM (an 80% hit rate). A token takes about 40 ms with three cards, of which:

- **about 11 ms** pulling the missing experts over PCIe (about 11 GB/s on an x16 card, half that on the x8 one);
- **4-7 ms** at the cross-card sums, almost all of it cards finishing at different times (which card misses most changes
  layer by layer); the sums themselves cost 6-12 µs each, 2-3 ms for the 90 a token;
- **4-5 ms** waiting on the CPU lane, which computes some RAM-tier experts on the CPU; it decodes the IQ2_XXS experts at
  about 17-18 GB/s in total, short of the memory's 59 GB/s;
- **about 15 ms** of actual GPU work.

What was tried against it, measured with the answers checked (all of it in the code, off by default):

| idea | result |
| --- | --- |
| fetch the next layer's predicted experts during this layer | the prediction covers 48% of the misses with half the copies wasted; 23.0-23.4 tok/s against 24.1 |
| run the experts already in VRAM while the missing ones are fetched (`MAYA_GLM_TP_OVERLAP=1`) | exact, slower: the fetch kernel takes the SMs (22.3-22.7) |
| the same with the copy engine and a host thread (`MAYA_GLM_TP_OVERLAP=2`) | exact, no gain: 45 hand-offs a token cost what they hide (24.2-24.5 against 24.6-24.9) |
| the same experts in every card's VRAM (`MAYA_GLM_TP_SLOT_CAP`) | joint hit 73% -> 75.5%, but the x8 card loses its extra slots: slower (22.9-23.5) |
| an AVX-512BW CPU kernel for IQ2_XXS without VBMI (`MAYA_IQ512_BW=1`) | exact, 2-9% slower than AVX2 on Skylake-X |
| drafting (MTP) under tensor parallel | a draft's tokens pick different experts, so a window costs nearly as much as the tokens one by one: off is faster |
| several conversations at once (the row path, `--parallel 4`) | works; each row's misses come one after another on every card, so stock's pipeline wins (25.3 against 29.8 for four) |

What did pay:

| change | gain |
| --- | --- |
| tensor parallel itself | decode 15.5 -> 21.4 tok/s without drafting on the first build, now 26.1 against stock's best of 24.1 |
| batched prompt reading under tensor parallel | prompts from 26 tok/s to 283-327 at 2K |
| one shared read of the experts at load | load 671 s -> 262 s |
| leaving the NextN block out when not drafting (`MAYA_GLM_NO_MTP=1`) | about 150 more expert slots a card, +0.5 tok/s |

A fourth card would add a third more VRAM for experts and another PCIe link, which is where the time goes.

## How it works

- **Tensor parallel decode.** Each card holds a share of every layer: its attention heads (20 / 22 / 22 of 64 on three
  cards) and a slice of every expert's FFN. Each layer ends in two sums of the cards' partial results, done on the host
  over mapped pinned memory in a fixed card order, so every card gets the same bits.
- **Expert tiers per card.** Each card caches its slices of the most used experts in VRAM; the rest sit in a pinned RAM
  tier, and a miss is pulled over PCIe or computed by a CPU lane (four threads a card).
- **Batched prompt reading.** All cards run the batched prompt path on their own heads and FFN slices at once; the
  partial sums cross between the cards by peer copies (256-row blocks) and are added in card order.
- **Shared warm-up.** Each expert is read from disk once and every card's slice is cut from that read.
- **Uneven shares.** `MAYA_GLM_TP_WEIGHTS` sets each card's share; the x8 card gets less (290 of 1000) and so keeps more
  experts in VRAM, which makes up for its slower link.

## Running it

Build as Project Maya does (see [docs/PROJECT_MAYA_README.md](docs/PROJECT_MAYA_README.md)), with a CUDA toolkit that
still targets `sm_60` (CUDA 12.x; CUDA 13 dropped Pascal). Then start Maya with your GLM-5.3-Flash config listing the
cards and these settings:

```sh
# three cards ("gpu": [0, 1, 2])
MAYA_GLM_TP=3 MAYA_GLM_TP_WEIGHTS=355,355,290 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 \
./maya.sh --config <your-config>.json

# two cards ("gpu": [0, 1]): equal shares
MAYA_GLM_TP=2 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 \
./maya.sh --config <your-config>.json
```

| setting | what it does |
| --- | --- |
| `MAYA_GLM_TP=<n>` | tensor parallel over the first n cards of the config |
| `MAYA_GLM_TP_WEIGHTS=a,b,c` | each card's share of the heads and expert slices (default: equal) |
| `MAYA_GLM_NO_MTP=1` | leave the NextN drafting block out (drafting does not pay under tensor parallel; its VRAM goes to experts) |
| `MAYA_GLM_CPU_LANE=4` | CPU threads per card for experts not in VRAM |
| `MAYA_GLM_WIN_BATCH=0` | the faster verify-window path on NVIDIA |
| `--parallel 4` | several conversations at once (the row path; `MAYA_GLM_TP_ROWS=0` turns it off) |
| `MAYA_GLM_TP_SHARED_WARM=0` | load each card on its own, as before (slower) |
| `MAYA_GLM_TP_PREFILL=0` | read prompts through the verify window instead of the batched path |
| `MAYA_GLM_TP_PREFILL_MIN=32` | prompts shorter than this use the window path |
| `MAYA_BENCH_PROMPT_SIZES=512,2048,8192` | the prompt sizes `./maya.sh --bench` measures |

Off by default (measured, no gain on this machine): `MAYA_GLM_TP_OVERLAP=1|2`, `MAYA_GLM_TP_SLOT_CAP`,
`MAYA_GLM_GROUP_EXPERTS`, `MAYA_IQ512_BW=1`, and the stats `MAYA_GLM_TP_PROF`, `MAYA_GLM_JOINT_STAT`,
`MAYA_GLM_PRED_STAT`.

## Credits and licence

[Project Maya](https://github.com/mw00/project-maya) by Peasant Smith and its contributors; the Pascal kernels by
KaneQuah ([#952](https://github.com/mw00/project-maya/pull/952)). MIT, as upstream: see [LICENSE](LICENSE).
