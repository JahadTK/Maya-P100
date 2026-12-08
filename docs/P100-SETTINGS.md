# Maya-p100 on Tesla P100s: settings for 2, 3 and 4 cards

GLM-5.3-Flash (Maya-S24 pack) with tensor parallel (TP) on Tesla P100 16 GB cards. The branch is `p100-tp-mc`. It is
Project Maya v1.1.90 + KaneQuah's Pascal kernels (mw00/project-maya#952) + the TP work.

The 2- and 3-card settings are measured (Gup-Server: i9-7900X with 10 cores / 20 threads, 92 GB DDR4, PCIe 3.0
x16/x16/x8). The 4-card settings are derived, not measured: see "4 cards" below.

## Build

1. Get the `p100-tp-mc` branch.
2. Run `./maya.sh` once. Its first run sets up Python, fetches llama.cpp and builds, as upstream Maya does
   (docs/PROJECT_MAYA_README.md).
3. You need a CUDA 12.x toolkit, which still targets sm_60. CUDA 13 dropped Pascal.

The engine build Maya runs:

```sh
.venv/bin/cmake -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF \
  -DMAYA_GGML_DIR=$PWD/third_party/llama.cpp
.venv/bin/cmake --build build --target maya -j
```

## Configs

All configs have these in common:
- Your GLM-5.3-Flash config, as the installer writes it (`--glm-pack <pack>`, `--expert-cache auto`,
  `--prefill auto`, `--kv-streaming on`, `--expert-profile <expert-profile-glm.bin>`).
- `"gpu": [0, 1, ...]` listing the cards.
- The environment set before `./maya.sh --config <config>.json`.

There are two server shapes:

| server | config args added | used for |
| --- | --- | --- |
| one slot | `--max-context 32768` | one conversation, prompt reading (the deployed shape) |
| four slots | `--max-context 131072 --kv int8 --parallel 4` | 2-4 conversations at once |

### 3 cards (measured)

```sh
# one slot
MAYA_GLM_TP=3 MAYA_GLM_TP_WEIGHTS=355,355,290 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 \
./maya.sh --config <one-slot>.json

# four slots
MAYA_GLM_TP=3 MAYA_GLM_TP_WEIGHTS=355,355,290 MAYA_GLM_NO_MTP=1 MAYA_GLM_WIN_BATCH=0 \
MAYA_GLM_CPU_LANE=5 MAYA_GLM_TP_LANE_SCALE=1.5 \
MAYA_GLM_ROWS_BATCH=1 MAYA_GLM_ROWS_ATTN=1 MAYA_GLM_ROWS_SMALL=1 MAYA_GLM_SKIP_EMPTY=1 \
./maya.sh --config <four-slot>.json
```

`355,355,290` gives the third card less, because it sits on an x8 link. With three equal links, leave
`MAYA_GLM_TP_WEIGHTS` unset.

### 2 cards (measured)

```sh
# one slot
MAYA_GLM_TP=2 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 ./maya.sh --config <one-slot>.json

# four slots: the same environment (see below)
MAYA_GLM_TP=2 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 ./maya.sh --config <four-slot>.json
```

On 2 cards, the multi-conversation settings did not beat plain TP in the final set:

| 2 cards, four slots | 2 conversations | 4 conversations |
| --- | ---: | ---: |
| plain TP (above) | 19.1 | 19.3 |
| `CPU_LANE=6 TP_LANE_SCALE=1.5` + row batching | 18.7 | 18.6 |

These are means of two rounds at the same prompts. The quick tests had shown +10-20% for the second line, but the
2-card four-slot server uses 88-90 of this machine's 92 GB of RAM, and its runs swing by 15% between rounds.

On a machine with more RAM, try the second line against the first.

### 4 cards (derived, untested)

```sh
# one slot
MAYA_GLM_TP=4 MAYA_GLM_NO_MTP=1 MAYA_GLM_CPU_LANE=4 MAYA_GLM_WIN_BATCH=0 ./maya.sh --config <one-slot>.json

# four slots
MAYA_GLM_TP=4 MAYA_GLM_NO_MTP=1 MAYA_GLM_WIN_BATCH=0 MAYA_GLM_CPU_LANE=4 MAYA_GLM_TP_LANE_SCALE=1.5 \
MAYA_GLM_ROWS_BATCH=1 MAYA_GLM_ROWS_ATTN=1 MAYA_GLM_ROWS_SMALL=1 MAYA_GLM_SKIP_EMPTY=1 \
./maya.sh --config <four-slot>.json
```

Where these come from:
- **MAYA_GLM_TP=4:** the code takes 2 to 8 members (glm_tp.cu, load_pack_tp). GLM-5.3-Flash's 64 heads split
  16/16/16/16, and every FFN width splits into whole blocks (dry plan below). None of the multi-conversation changes
  (steps 14a-f) assume a card count: the CPU-lane split is per member, the batched-step switches are per member, and
  the host all-reduce takes up to 8 members.
- **MAYA_GLM_TP_WEIGHTS:** leave it unset for four equal x16 links (equal shares). If one card is on a slower link,
  give it less: x8 against x16 was best at 290 against 355 here, which is about 0.82x. For example, a 4th card on x8
  would be `340,340,340,280`. Tune it in steps of about 20 and keep the weights that give the best 4-conversation
  decode. The engine prints the split it made ("MAYA_GLM_TP_WEIGHTS ...: units of ... a layer split a/b/c/d").
- **MAYA_GLM_CPU_LANE:** the CPU threads each card's lane uses for experts that are not in VRAM. The best totals
  here were 12 threads with 2 cards (6 each) and 15 with 3 cards (5 each), on 20 hardware threads. 4 each (16 total)
  continues that trend. Scale it to your CPU: about three quarters of its hardware threads in total, divided by the
  card count. More threads than that was slower here (6 a card on 3 cards).
- **MAYA_GLM_TP_LANE_SCALE:** with every card's lane running at once, a CPU expert takes longer than the start-up
  timing says, so the split between the CPU lane and PCIe is planned as if the CPU were this many times slower. It
  applies only to steps with 2 or more conversations; a lone conversation keeps the start-up split. 1.5 was best on
  both 2 and 3 cards (2.0: about 2% lower, 3.0 and 1.25: lower). Four lanes share the CPU more, so try 1.5 first,
  then 2.0.
- **Row batching** (`ROWS_BATCH`, `ROWS_ATTN`, `ROWS_SMALL`, `SKIP_EMPTY`): upstream switches. They gave answers
  identical to running without them in our temperature-0 check, and they help with any card count.

What a 4th card changes: about a third more VRAM for experts (a better hit rate) and a fourth PCIe link for the
misses. These are the two things decode waits on here, so expect more than 3 cards give, but by how much is unknown.

Dry plan for 4 cards (`MAYA_GLM_TP_PLAN_ONLY=1`, which prints the cut and loads nothing; run here with
`MAYA_GLM_DEVS=0,1,2,0` because this machine has 3 cards):

```
glm tp: 4 members - 16 heads, 22.8 GB of experts + the head; 16 heads, 22.3 GB of experts; 16 heads, 22.3 GB of experts; 16 heads, 22.3 GB of experts
glm tp plan: member 0 of 4 - heads [0,16), FFN width 31232 over 46 layers, the output head
glm tp plan: member 1 of 4 - heads [16,32), FFN width 31232 over 46 layers
glm tp plan: member 2 of 4 - heads [32,48), FFN width 31232 over 46 layers
glm tp plan: member 3 of 4 - heads [48,64), FFN width 31232 over 46 layers
```

For comparison, 3 cards: 20/22/22 heads and 30.1/29.8/29.7 GB of experts a member. With 4 cards, each card's share of
the experts falls from about 30 GB to about 22 GB, so a larger fraction of it fits the same VRAM.

Each expert layer's width is 8 units of 256, so with 4 members a layer splits 2/2/2/2. Weights move whole units, and
the shortfall carries over to the next layers: `340,340,340,280` gives 3/2/2/1 on the first layer, and 23.8/23.3/23.3/
19.2 GB over the model.

To check your own 4-card plan without loading:

```sh
MAYA_GLM_TP=4 MAYA_GLM_TP_PLAN_ONLY=1 build/maya --glm-pack <pack> --max-context 32768
```

Look for the `glm tp:` and `glm tp plan:` lines. The run ends with an error by design.

With four slots, also run plain TP (the one-slot environment), because these settings gained 12% on 3 cards but
nothing clear on 2.

What is untested with 4 cards: everything that runs. Loading, VRAM fit per card, decode, prompts, the
multi-conversation path, the best CPU_LANE and LANE_SCALE values, and the weights for unequal links.

## Measured here (README method)

Method:
- Means of two interleaved rounds, a fresh server each round.
- 400-token answers at temperature 0.7, prompts of 2K and 8K tokens.
- One conversation on the one-slot server; 2 and 4 conversations on the four-slot server.
- Stock = v1.1.90 + PR #952 with its defaults (MTP drafting).

Results (tok/s; 2K / 8K are prompt-read rates):

| | 3 cards, stock | 3 cards, TP | 2 cards, stock | 2 cards, TP |
| --- | ---: | ---: | ---: | ---: |
| decode, 1 conversation | 25.4 | 27.3 | 17.1 | 20.1 |
| decode, 2 conversations (total) | 27.4 | 26.8 | 18.8 | 19.1 * |
| decode, 4 conversations (total) | 29.8 | 28.3 | 18.8 | 19.3 * |
| 2K prompt | 182 | 293 | 137 | 336 |
| 8K prompt | 260 | 328 | 193 | 368 |

\* Plain TP, as recommended above. The four-slot settings gave 18.7 / 18.6.

The 3-card four-slot settings against plain TP (same prompts, same session): 2 conversations 25.0 -> 26.8 (+7%),
4 conversations 25.2 -> 28.3 (+12%).

## Benchmark to run and what to send back

`tools/p100_bench.py` is the set used above. It needs only the standard library; `tokenizers` is optional and gives
exact prompt sizes. Start a server, then:

```sh
# one-slot server: warm-up, 2K and 8K prompts (two each), one conversation 400 tokens (twice)
python3 tools/p100_bench.py --url http://127.0.0.1:<port> --tokenizer <pack>/tokenizer --corpus docs \
    --set readme1 --label tp4-s1-r1 --out tp4-s1-r1.json --offset 0
# four-slot server: 1, 2 and 4 conversations at once, 400 tokens each (each twice)
python3 tools/p100_bench.py --url http://127.0.0.1:<port> --tokenizer <pack>/tokenizer --corpus docs \
    --set readme4 --label tp4-s4-r1 --out tp4-s4-r1.json --offset 60000
```

1. Run each server shape twice with a fresh server each time: `--offset 0` / `60000` in round 1, `120000` / `180000`
   in round 2.
2. Ideally run stock (v1.1.90 + #952 with its defaults) the same way, interleaved.
3. Please send back:
   - the JSON files;
   - the engine log of each run: the `glm tp:` lines, `CPU lane` lines, `expert pool` lines, and any error;
   - the card count and PCIe link width of each card;
   - the CPU model with its cores/threads, and the RAM size;
   - the settings used, with any you changed (TP_WEIGHTS, CPU_LANE, LANE_SCALE).
