# Improving Mathematical Reasoning via RL with Verifiable Rewards
## Question

Does outcome-based reinforcement learning yield a measurable held-out gain after supervised fine-tuning on a small pretrained model, and what fraction of rollout groups supply a reward signal? The measured effect includes extra updates after SFT. A training efficiency comparison would also require a continuation of SFT at matched compute.

## Related work

DeepSeekMath introduced GRPO as a policy optimization approach that uses sampled responses from the same question to estimate a relative advantage. For a correctness reward, a group contains useful ordering information when at least one completion is correct and at least one fails. All-correct and all-wrong groups both provide zero relative signal when the reference penalty is disabled. See [DeepSeekMath](https://arxiv.org/abs/2402.03300).

## Design

The base model is Qwen2.5 0.5B. The SFT stage exposes the model to the reference reasoning traces and final answers from a fixed 500-question subset of the GSM8K training fold. SFT applies completion-only loss. The base weights stay frozen and LoRA updates linear layers. The SFT adapter is loaded as trainable for GRPO, so B2 continues from the B1 parameters. The GRPO stage receives only the question as input. Its reward code compares the marked numeric answer in each generated completion with the stored reference. Four completions per question are sampled at temperature 0.9. The training config applies clipping with the TRL GRPO loss and no reference KL.

B0, B1 and B2 use the same test questions, raw instruction template and greedy budget. Checkpoints are fixed at the configured final step without selecting a checkpoint on test performance. The primary comparison is B2 minus B1. We report paired confidence intervals, mean tokens, truncation and parse rate. Training logs separately document SFT loss, rollout reward, gradient norm, entropy, and the fraction of zero variance reward groups when exposed by TRL.

### Objectives and training signal

For a question `x` and teacher completion `y`, SFT minimizes the negative log probability of the teacher tokens conditional on the question and the preceding completion tokens. The completion mask removes question positions from this loss. Teacher forcing supplies the reference trajectory even when the current policy would take a different path during decoding.

GRPO generates four completions from the current adapter. For a binary reward `r_i`, the group advantage subtracts the within-question mean reward and divides by the group reward standard deviation plus a small constant. Correct samples from a mixed group have positive relative advantages, and incorrect samples have negative advantages. The policy update uses token log probabilities and a clipped importance ratio. A group with identical rewards has zero advantage, whether all four responses are correct or all four are wrong.

When a rollout is evaluated at the policy that generated it, the importance ratio is near one. The reported scalar loss can then be close to zero because the advantages sum to zero across the group. The gradient can still be nonzero because the token score gradients differ across completions. The logged gradient norms and the measured movement of the LoRA parameters provide separate checks that a learning signal reached the adapter.

## Interpretation

The training reward is an outcome score on sampled train completions. A rise can reflect more frequently producing a parseable ending rather than learning a stronger solution method. Held-out pass@1 uses greedy decoding and counts truncation as failure. It is the primary outcome. Changes in format compliance and lengths help distinguish plausible explanations, but the design cannot isolate them. The accuracy and training curves are generated from the saved evaluation and trainer logs. Checkpoints and raw completions remain local.

A manual format audit checked the first ten completed but unparseable base responses in question ID order. Three contained the correct numeric answer in a prose conclusion, with references 450, 45 and 3,528. The strict protocol still scores those outputs as misses. The audit is descriptive and does not estimate the error rate of the verifier over all questions.

## Training observations

The 64 SFT updates took 405.7 seconds. The 20 GRPO updates took 308.2 seconds. SFT logged 104,302 input and completion tokens processed, including repeat exposures. GRPO sampled 80 completions containing 8,946 generated tokens. Mean rollout reward was 0.2875 and 8.75% of completions reached the rollout cap. Half of the rollout groups had zero reward standard deviation. In those groups the loss supplied no relative reward gradient. This explains why 20 GRPO steps provided fewer than 20 informative group comparisons.

All 336 saved LoRA tensors changed between the SFT and GRPO checkpoints. The maximum absolute parameter change was approximately \(6.88\times 10^{-5}\). This confirms the continuation ran an update even if the held-out effect is small.

PyTorch peak allocated memory was 2.69 GiB during SFT and 2.40 GiB during GRPO. Allocator reservation was higher and included Windows-managed memory. The SFT timing includes a period of concurrent inference before the experiments were switched to serial GPU use. The recorded duration does not estimate dedicated SFT throughput.

## Held-out results

| Checkpoint | Correct | Strict accuracy | Parsed | Mean generated tokens | Truncated |
|---|---:|---:|---:|---:|---:|
| Base | 8 / 96 | 8.33% | 19.79% | 179.26 | 18.75% |
| SFT | 26 / 96 | 27.08% | 89.58% | 131.18 | 8.33% |
| SFT + GRPO | 29 / 96 | 30.21% | 88.54% | 137.96 | 9.38% |

SFT improved strict accuracy by 18.75 percentage points, with a paired 95% bootstrap interval of [+8.33, +29.17]. Parsing also improved by 69.79 points, so the accuracy change combines format and numerical correctness. The GRPO continuation changed strict accuracy by +3.13 points versus SFT, with a paired interval of [−3.13, +9.38], and used 6.78 more generated tokens on average. This 96-question pilot cannot distinguish a positive GRPO effect from sampling variation.

See the [accuracy plot](../evidence/pilot/accuracy.png), the [train curves](../evidence/pilot/training.png), the [per-question scores](../evidence/pilot/questions.csv), and the [run metadata](../evidence/pilot/training-runs.json).

## Limitations

Single training seed and a short budget leave substantial variation in rollout reward and checkpoint choice. Binary reward has limited coverage, rejects symbolic expressions, and does not verify reasoning consistency. The small base model, numeric tasks, and a single GPU distinguish this pilot from a claim about larger models or harder mathematical reasoning. Training wall time is specific to this laptop and its GPU load. A serious replication should use multiple seeds, include a compute-matched SFT continuation and track a held-out validation score throughout training. See the [versioned GRPO trainer documentation](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer).
