# P100 performance by card count

What this fork (`main` at `8856b5450`) does on Tesla P100s with one, two and four cards, for the models that fit each tier, and how
layer split, tensor split and expert split compare. The format follows
[wispoffates' PERFORMANCE.md](https://github.com/wispoffates/llama.cpp/blob/p100-series/docs/p100/PERFORMANCE.md), reorganised by
how many cards you have. Everything was measured in one session on 2026-12-04. The MoE model in the 2- and 4-card tiers is now
Qwen4-35B-A3B, replacing Qwen3.6-35B-A3B at the same quant tier (UD-Q5_K_S).

## Setup

- **Hardware:** 4x Tesla P100-PCIE-16GB (150 W cap, PCIe Gen3 x8 each) behind one PEX 8748 switch with P2P enabled (ACS off on the
  downstream ports); the switch uplink is a chipset Gen3 x4 link. Driver 580, CUDA 12.9. No other GPU was on the bus for this run.
  1 card = one P100, 2 cards = the first two, 4 cards = all four.
- **Builds:** "now" is this repo's `main` (`8856b5450`, Qwen4 support cherry-picked from upstream). "prev" is the build it replaced
  (`6f919794b`). The only code difference is the Qwen4 model and tokenizer support, so "vs prev" on the other models is a regression check.
  Prev cannot load Qwen4, so Qwen4 has no prev columns.
- **Command:** `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512,2048 -p 512,2048 -n 128 -r 2`. pp512 is measured at `-ub 512`,
  pp2048 at `-ub 2048`, tg128 at `-ub 512`. Tokens per second, mean of 2 repetitions. GPUs are cooled to 60 C between runs.
- **Splits:** `layer` is `-sm layer`. `tensor` is `-sm tensor` with `LLAMA_SM_TENSOR_EP=0`. `tensor + expert split` is `-sm tensor` with
  `LLAMA_SM_TENSOR_EP=1` and applies to MoE models only (gemma-4 26B-A4B, Qwen4 35B-A3B, Qwen3-Coder-Next); dense models have no experts to split.
  The all-reduce is the default for the tier: our P2P all-reduce on 4 cards, NCCL on 2 cards.
- **Qwen4 file:** unsloth UD-Q5_K_S (24.1 GiB, which also holds a Q6_K MTP head that llama-bench does not run) plus the per-layer n-gram
  table (`per_layer_token_embd`, 128 x 160003584) at full BF16 precision (38.1 GiB) in place of unsloth's Q5_1 copy. The table is an
  input-layer lookup, so it stays in host RAM with `-ngl 99`; only the 24.1 GiB goes to the GPUs.
- **Not measured:** serving (llama-server) numbers, accuracy (KL divergence) and long-context depth. Raw rows are in [`perf-data/`](perf-data/).

## Summary

| cards | best split for dense models | best split for MoE models | what to expect |
|---|---|---|---|
| 1 | single card | single card | 4B at 93 t/s down to a 27B IQ4_XS at 19.5 t/s; 26B-A4B MoE at 63 t/s |
| 2 | tensor (+32-39% decode, +6-7% prefill vs layer on 27B) | layer (tensor is 8-15% slower at decode on both MoE models) | tensor split pays off for dense models only |
| 4 | tensor (2.4-2.6x decode and prefill vs layer on 27B) | tensor + expert split | Qwen4 35B-A3B 1078 t/s prefill, 54 t/s decode; Coder-Next 80B 1005 / 67 t/s |

- **The new build matches the previous one.** Every model that both builds can load is within about 1% at decode and prefill.
- **Tensor split is the right choice for dense models on 2 and 4 cards.** On 4 cards 27B Q8_0 goes from 17.7 t/s decode with layer split to
  46.8 t/s.
- **For MoE models the answer depends on the card count.** On 2 cards layer split is fastest at decode for both gemma-4 26B-A4B (63.2 vs 53.5 t/s) and
  Qwen4 35B-A3B (46.9 vs 43.1 t/s). On 4 cards tensor split beats layer split (Qwen4 +10% decode and +33% prefill at pp2048, Coder-Next +10% and +35%).
  Expert split then adds +7% decode on Qwen4 and +5% on Coder-Next, but no prefill at pp2048 (Qwen4 flat, Coder-Next -6%).
- **Qwen4-35B-A3B is slower than the Qwen3.6-35B-A3B it replaces.** On 4 cards with expert split it decodes at 53.8 t/s and prefills at 1240 t/s
  (pp2048); Qwen3.6 measured 90.1 and 1479 t/s on 2026-11-04. On 2 cards with layer split it is 46.9 t/s against Qwen3.6's 76.1.

## One card (16 GB)

Models up to about 13 GiB of weights fit with a q8_0 KV cache. The 27B IQ4_XS is the largest dense model that fits. Layer, tensor and expert split are all the same thing on one card.

| model | size GiB | split | pp512 | pp2048 | tg128 | tg128 prev | tg vs prev | pp2048 vs prev |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B-Q4_K_M | 2.5 | single card | 1262.4 | 1387.2 | 93.1 | 92.9 | +0.2% | +0.5% |
| Qwen3-8B-Q4_K_M | 4.7 | single card | 693.9 | 702.3 | 65.8 | 65.6 | +0.3% | +0.6% |
| Qwen3-8B-Q8_0 | 8.1 | single card | 736.8 | 712.6 | 53.8 | 53.7 | +0.1% | +0.2% |
| gemma-4-26B-A4B-it-UD-IQ4_XS | 12.6 | single card | 680.1 | 767.1 | 62.9 | 62.8 | +0.1% | +0.1% |
| Qwen3.8-27B-UD-IQ4_XS | 13.3 | single card | 200.7 | 219.9 | 19.5 | 19.3 | +0.6% | +0.1% |

## Two cards (32 GB)

Models up to about 27 GiB of weights. Layer split puts half the layers on each card; tensor split shards every layer across both.

| model | size GiB | split | pp512 | pp2048 | tg128 | tg128 prev | tg vs prev | pp2048 vs prev |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| gemma-4-26B-A4B-it-UD-IQ4_XS | 12.6 | layer | 691.0 | 778.7 | 63.2 | 63.2 | -0.0% | +0.1% |
| gemma-4-26B-A4B-it-UD-IQ4_XS | 12.6 | tensor | 616.3 | 697.0 | 53.5 | 53.4 | +0.2% | -0.1% |
| gemma-4-26B-A4B-it-UD-IQ4_XS | 12.6 | tensor + expert split | 616.2 | 697.2 | 53.5 | 53.4 | +0.2% | -0.1% |
| Qwen3.8-27B-UD-Q6_K | 20.5 | layer | 213.7 | 228.1 | 19.6 | 19.6 | -0.1% | +0.3% |
| Qwen3.8-27B-UD-Q6_K | 20.5 | tensor | 233.7 | 244.1 | 25.9 | 25.9 | +0.2% | +0.0% |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | layer | 761.3 | 960.1 | 46.9 | — | — | — |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | tensor | 711.0 | 871.4 | 43.1 | — | — | — |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | tensor + expert split | 681.2 | 777.2 | 42.7 | — | — | — |
| Qwen3.8-27B-Q8_0 | 27.0 | layer | 223.1 | OOM | 17.6 | 17.6 | +0.0% | OOM |
| Qwen3.8-27B-Q8_0 | 27.0 | tensor | 237.5 | 245.5 | 24.4 | 24.4 | +0.2% | +0.0% |

## Four cards (64 GB)

Models up to about 45 GiB of weights. This is the tier the tensor-split and expert-split work targets.

| model | size GiB | split | pp512 | pp2048 | tg128 | tg128 prev | tg vs prev | pp2048 vs prev |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B-UD-Q6_K | 20.5 | layer | 216.3 | 229.7 | 20.1 | 20.2 | -0.4% | +0.4% |
| Qwen3.8-27B-UD-Q6_K | 20.5 | tensor | 521.0 | 548.1 | 47.3 | 47.4 | -0.3% | -0.2% |
| Qwen3.8-27B-Q8_0 | 27.0 | layer | 223.5 | 230.8 | 17.7 | 17.5 | +1.1% | +0.1% |
| Qwen3.8-27B-Q8_0 | 27.0 | tensor | 534.7 | 552.3 | 46.8 | 46.7 | +0.1% | +0.1% |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | layer | 741.2 | 934.2 | 46.0 | — | — | — |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | tensor | 1030.7 | 1241.8 | 50.4 | — | — | — |
| Qwen4-35B-A3B-UD-Q5_K_S | 24.1 + 38.1 table | tensor + expert split | 1078.3 | 1240.3 | 53.8 | — | — | — |
| Qwen3-Coder-Next-Q4_K_M | 45.2 | layer | 716.2 | 895.0 | 58.1 | 57.5 | +1.0% | +0.0% |
| Qwen3-Coder-Next-Q4_K_M | 45.2 | tensor | 1018.2 | 1205.6 | 63.9 | 63.9 | -0.0% | +0.0% |
| Qwen3-Coder-Next-Q4_K_M | 45.2 | tensor + expert split | 1004.9 | 1136.6 | 67.1 | 63.9 | +5.0% | -5.7% |

Column notes: "tg128 prev" and "pp2048 vs prev" compare with the `6f919794b` build in the same split mode. The expert split rows compare with
the prev tensor row, so their "vs prev" is the expert-split gain, not a build difference. Differences under about 1% are run-to-run noise.
"OOM" is 27B Q8_0 with layer split on 2 cards at `-ub 2048`: the compute buffer does not fit beside 27 GiB of weights on 2x16 GB, on both builds.
The other cells of that row completed.

## Observations

- **Tensor split on 2 cards costs decode speed on MoE models.** gemma-4 26B-A4B: layer 63.2 t/s, tensor 53.5 t/s, single card 62.9 t/s. Qwen4 35B-A3B: layer 46.9, tensor 43.1.
  If a model fits on one card, 2 cards add nothing for it with layer split and lose speed with tensor split; use the second card for something else.
- **Dense models on 2 cards:** tensor split is +32-39% decode over layer split (25.9 vs 19.6 on 27B Q6_K, 24.4 vs 17.6 on Q8_0) with only the 2 cards,
  and on 4 cards that grows to 2.4-2.6x (47 t/s).
- **Layer split prefill on a MoE is flat from 2 to 4 cards** (Qwen4 960 -> 934 t/s at pp2048, Coder-Next only fits on 4):
  layer split runs the cards one after the other, so more cards only add memory.
- **Expert split no longer adds prefill on Coder-Next.** Plain tensor split now reaches 1206 t/s at pp2048 (766 t/s on 2026-11-04), and expert split is
  6% below that; its decode gain (+5%) is unchanged.
- **Quant choice on 4 cards:** the 27B at Q8_0 and at Q6_K decode and prefill within 1% of each other (46.8 vs 47.3 t/s decode), so with four cards the higher quant costs nothing in speed.

## Reproduce

`/scratch/build/perf-tiers-qwen4.sh` (the script is in the maintainer's scratch space, not the repo) runs every cell; the exact command is in Setup above.
The tables here come from the CSVs in `perf-data/`, one file per (tier, build, split, expert-split, model).
