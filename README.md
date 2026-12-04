# Maya-p100

GLM-5.3-Flash on Tesla P100s, with **tensor parallel**: every layer is split over all the cards, so the cards work on
each token at the same time instead of taking turns. Built on [Project Maya](https://github.com/mw00/project-maya)
v1.1.90 with KaneQuah's Pascal kernels ([mw00/project-maya#952](https://github.com/mw00/project-maya/pull/952)).

![Maya-p100 against stock Project Maya + PR #952 on 3x Tesla P100](docs/images/p100-tp-3card.png)

## Results on 3x Tesla P100

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), i9-7900X, 92 GB DDR4, GLM-5.3-Flash Maya-S24 (89 GB of experts).
Stock is Project Maya v1.1.90 with PR #952 on the same server. Means of two interleaved rounds with a fresh server
each (temperature 0.7, 400-token answers), plus `./maya.sh --bench` medians for the 8K prompt.

| | stock + PR #952 | Maya-p100 | |
| --- | ---: | ---: | ---: |
| decode, one conversation | 23.5 tok/s | **26.1 tok/s** | +11% |
| 2.7K-token prompt, time to first token | 13.8 s | **9.4 s** | -32% |
| 2.4K-token prompt after other work | 13.2 s | **8.6 s** | -35% |
| 210-token follow-up turn | 5.0 s | **3.0 s** | -41% |
| 8K-token prompt read | 313 tok/s | **328 tok/s** | +5% |
| 4 conversations at once, total | 31.0 tok/s | one at a time for now | |
| load (weights onto all cards) | | 259 s | |

## Results on 2x Tesla P100

![Maya-p100 against stock Project Maya + PR #952 on 2x Tesla P100](docs/images/p100-tp-2card.png)

The two x16 cards of the same server, `./maya.sh --bench` (greedy 256-token answers; 512, 2K and 8K prompts), two
rounds each:

| | stock + PR #952 | Maya-p100 | |
| --- | ---: | ---: | ---: |
| decode, one conversation | 19.9 / 18.9 tok/s | 19.3 / 19.3 tok/s | even |
| 512-token prompt | 85 / 86 tok/s | **145 / 145 tok/s** | +70% |
| 2K-token prompt | 166 / 165 tok/s | **348 / 348 tok/s** | +110% |
| 8K-token prompt | 201 / 202 tok/s | **372 / 370 tok/s** | +84% |
| load | 220 / 219 s | 258 / 258 s | |

Settings: `MAYA_GLM_TP=2 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0`, equal shares. Two cards read
prompts faster than three here: the third card sits on a PCIe x8 link, and the prompt path's cards wait for the
slowest one.

## Several conversations

Several conversations at once under tensor parallel is in progress. Until then the server answers one conversation
at a time; stock Project Maya serves several at once.

## How it works

- **Tensor parallel decode.** Each card holds a share of every layer: its attention heads (20 / 22 / 22 of 64) and a
  slice of every expert's FFN. Each layer ends in two sums of the cards' partial results, done on the host over
  mapped pinned memory in a fixed card order, so every card gets the same bits.
- **Expert tiers per card.** Each card caches its slices of the most used experts in VRAM, the rest sit in a pinned RAM
  tier; a miss is pulled over PCIe or computed by a CPU lane (four threads per card).
- **Batched prompt reading.** All cards run the batched prompt path on their own heads and FFN slices at once; the
  partial sums cross between the cards by peer copies (256-row blocks) and are added in card order.
- **Shared warm-up.** Each expert is read from disk once and every card's slice is cut from that read, which took the
  load from 671 s to 259 s.
- **Uneven shares.** `MAYA_GLM_TP_WEIGHTS` sets each card's share; the x8 card gets less (290 of 1000) and so keeps more
  experts in VRAM, which makes up for its slower link.

## Running it

Build as Project Maya does (see [docs/PROJECT_MAYA_README.md](docs/PROJECT_MAYA_README.md)), with a CUDA toolkit that
still targets `sm_60` (CUDA 12.x; CUDA 13 dropped Pascal). Then start Maya with your GLM-5.3-Flash config listing all
the cards (`"gpu": [0, 1, 2]`) and these settings:

```sh
MAYA_GLM_TP=3 \
MAYA_GLM_TP_WEIGHTS=355,355,290 \
MAYA_GLM_NO_MTP=1 \
MAYA_GLM_CPU_LANE=4 \
MAYA_GLM_WIN_BATCH=0 \
./maya.sh --config <your-config>.json
```

| setting | what it does |
| --- | --- |
| `MAYA_GLM_TP=<n>` | tensor parallel over the first n cards of the config |
| `MAYA_GLM_TP_WEIGHTS=a,b,c` | each card's share of the heads and expert slices (default: equal) |
| `MAYA_GLM_NO_MTP=1` | leave the NextN drafting block out: drafting does not pay under tensor parallel here, and its VRAM goes to experts |
| `MAYA_GLM_CPU_LANE=4` | CPU threads per card for experts not in VRAM |
| `MAYA_GLM_WIN_BATCH=0` | the faster verify-window path on NVIDIA |
| `MAYA_GLM_TP_SHARED_WARM=0` | load each card on its own, as before (slower) |
| `MAYA_GLM_TP_PREFILL=0` | read prompts through the verify window instead of the batched path |
| `MAYA_GLM_TP_PREFILL_MIN=32` | prompts shorter than this use the window path |
| `MAYA_BENCH_PROMPT_SIZES=512,2048,8192` | the prompt sizes `./maya.sh --bench` measures |

Off by default (measured, no gain on this machine, kept for other hardware): `MAYA_GLM_TP_OVERLAP=1|2` (expert compute
beside the miss fetch), `MAYA_GLM_TP_SLOT_CAP` (aligned expert caches), `MAYA_IQ512_BW=1` (an AVX-512BW IQ2_XXS kernel
for CPUs without VBMI), and the stats `MAYA_GLM_TP_PROF`, `MAYA_GLM_JOINT_STAT`, `MAYA_GLM_PRED_STAT`.

## What limits it

Decode on these cards is limited by the experts that are not in VRAM, not by the GPUs' math. About 39% of the
experts fit in the cards' VRAM (a 71-77% hit rate), and each miss either crosses PCIe (about 11 GB/s per x16 card,
half that on the x8 one) or is computed by the CPU, which decodes the IQ2_XXS experts at about 17-18 GB/s in total.
Notes on what was tried and measured are in [docs/P100.md](docs/P100.md).

## Credits and licence

[Project Maya](https://github.com/mw00/project-maya) by Peasant Smith and its contributors; the Pascal kernels by
KaneQuah ([#952](https://github.com/mw00/project-maya/pull/952)). MIT, as upstream: see [LICENSE](LICENSE).
