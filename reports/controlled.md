# Improving Mathematical Reasoning via RL with Verifiable Rewards

## Controlled study

The controlled study uses 24 previously unused GSM8K official test questions. They are ranks 113–136 of the sorted question IDs. The analysers reject overlap with the original 96-question pilot and the 16-question timing follow-up. Each method is evaluated on the same question IDs. The published point estimates describe this subset. Paired intervals resample questions and describe item uncertainty conditional on these checkpoints and configurations.

Both branches start from the same LoRA SFT adapter and use the original 500-example GSM8K training pool, seed 42, single RTX 4060 Laptop GPU, and constant learning rate of 1e-5. The SFT branch continues completion-only teacher forcing. The GRPO branch samples four completions per prompt with a 192-token rollout cap and rewards correct final answers. The training loops include data iteration, forward and backward passes, and GRPO rollout and reward computation. Model loading, data preparation and checkpoint saving fall outside the timed loop.

Each loop targets 150 seconds and stops at the first complete optimizer step after the threshold. We report the actual times because the two training loops have different step durations. The branches start with fresh optimizer state and may process different numbers of examples or tokens within the budget. Evaluating the common starting adapter and both continuations verifies which changes are associated with extra training under these settings. Checkpoint SHA-256 hashes tie evaluation to the saved weights. Held-out scoring uses the same 256-token greedy generation setup for all three checkpoints.

The measured loops were 152.28 seconds for continued SFT and 151.69 seconds for GRPO, within 0.60 seconds of each other. Continued SFT completed 76 optimizer steps and logged 123,710 processed tokens. GRPO completed 9 steps covering 36 sampled completions, logged 6,887 tokens including prompts, and had zero reward variance in 5 of 9 rollout groups. Token counters describe different workloads. Wall time is the matching variable in this experiment.

| Checkpoint | Strict correct | Mean output tokens | Parsed | Truncated |
|---|---:|---:|---:|---:|
| Starting SFT | 8 / 24 | 144.83 | 21 / 24 | 2 / 24 |
| Continued SFT | 7 / 24 | 143.25 | 22 / 24 | 2 / 24 |
| GRPO | 6 / 24 | 145.79 | 22 / 24 | 1 / 24 |

Neither continuation improved the starting checkpoint in this run. GRPO scored one question below continued SFT, a difference of −4.17 percentage points with a paired 95% percentile bootstrap interval of [−12.50, 0.00]. Only one pair had a different correctness outcome. With one seed, one short training run per arm, and one discordant pair, the comparison cannot establish an ordering between methods. The earlier 96-question pilot used a different stop rule and did not have a time-matched SFT continuation, so those scores should be kept separate.

Manual review covered both normally terminated outputs rejected by the verifier. They were from the starting checkpoint and GRPO on the same question (`179c56c92d0315a4`). Both stopped at an approximate fraction of a 100-gram portion and omitted the final conversion to the expected gram quantity. Continued SFT produced a parseable but incorrect numeric answer on that item. On the one question that changed the head-to-head score (`15d709c6a1ea1a13`), GRPO returned a parsed wrong number. Continued SFT returned the correct number by summing the two correct price components while giving an incorrect account of the trades. No scoring rules were changed after the audit. These cases illustrate both format sensitivity and why a correct final number cannot validate the derivation.

See the [checkpoint plot](../evidence/controlled/results.png), [training and evaluation summary](../evidence/controlled/summary.json), and [per-question scores](../evidence/controlled/measurements.csv).
