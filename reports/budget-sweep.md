# Improving Mathematical Reasoning via RL with Verifiable Rewards

## Checkpoint budget sensitivity

This is an exploratory analysis of the existing 96 paired greedy outputs from Qwen2.5 0.5B. The four caps are 64, 128, 192, and 256. A prefix that cuts off the saved EOS is counted as truncated even if a parseable answer is already present. The analysis verifies identical ordered question IDs and compatible evaluation metadata. Since the experiment replays token prefixes offline, it does not measure wall time at the lower caps.

| Cap | Base | SFT | SFT + GRPO | GRPO minus SFT, paired 95% interval |
|---:|---:|---:|---:|---:|
| 64 | 1 / 96 | 4 / 96 | 4 / 96 | 0.00 pp [−3.13, +3.13] |
| 128 | 2 / 96 | 16 / 96 | 15 / 96 | −1.04 pp [−4.17, +2.08] |
| 192 | 6 / 96 | 24 / 96 | 27 / 96 | +3.13 pp [−2.08, +8.33] |
| 256 | 8 / 96 | 26 / 96 | 29 / 96 | +3.13 pp [−3.13, +9.38] |

SFT had higher strict accuracy than the base checkpoint at all four caps. The GRPO point estimate switches sign between the 128 and 192 caps. At 128, GRPO left 52 outputs unfinished versus 43 for SFT and solved one fewer problem. At 192 it solved three more, while generating 129.13 tokens per question on average versus 122.79 for SFT. The GRPO checkpoint used more tokens on average at all four caps, and none of the individual accuracy intervals excludes zero. These results do not establish an accuracy gain at a matched generation cost. The four comparisons on shared trajectories are dependent. The intervals are paired bootstrap summaries for individual contrasts and carry no multiplicity adjustment.

The paired counts help explain the cap sensitivity. At 128, only the GRPO checkpoint was truncated on nine questions, and the reverse occurred on none. At 192, each checkpoint was the sole truncated model on one question. At that cap the GRPO checkpoint had five correct responses where SFT failed and two misses where SFT was correct. A single net accuracy difference hides those changes. At 256, replay reproduced all three published accuracies and mean token counts exactly.

See the [budget curves](../evidence/budget-sweep/frontier.png), [numeric summary](../evidence/budget-sweep/summary.json), and [per-question scores](../evidence/budget-sweep/measurements.csv).
