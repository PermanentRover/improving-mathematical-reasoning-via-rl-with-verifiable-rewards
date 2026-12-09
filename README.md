# Improving Mathematical Reasoning via RL with Verifiable Rewards

Does GRPO improve mathematical reasoning beyond additional supervised fine-tuning at the same GPU training time? This repository compares base, LoRA SFT, and GRPO versions of Qwen2.5 0.5B on GSM8K, then repeats the continuation comparison at a matched elapsed training budget.

| Experiment | What the data show |
|---|---|
| 96-question pilot | Strict accuracy was 8.3% for base, 27.1% for SFT, and 30.2% after GRPO. The incremental GRPO effect was uncertain. [Report](reports/pilot.md) |
| Common-cap replay | The accuracy difference changed with the cap. At 128 tokens, SFT + GRPO solved 15/96 and SFT solved 16/96. At 192, the counts were 27/96 and 24/96. [Report](reports/budget-sweep.md) |
| Time-matched continuation on 24 new questions | Starting SFT, continued SFT, and GRPO solved 8, 7, and 6 questions. The two continuations took 152.28 and 151.69 seconds. This run did not establish a GRPO advantage. [Report](reports/controlled.md) |

SFT uses completion-only loss with LoRA. GRPO samples four completions per question and uses a binary reward for numeric final-answer correctness. Time matching includes rollout, reward, and optimization work. A manual audit illustrates why a correct final number does not establish that the derivation is correct.

## Reproduce

Use Python 3.11 or later with CUDA PyTorch and a GPU that supports bfloat16. The recorded environment used Python 3.11.14 and PyTorch 2.14.1 with CUDA 12.6 on an RTX 4060 Laptop GPU.

```powershell
python -m pip install -e '.[train,test]' -c constraints-pilot.txt
python -m pytest -q
./scripts/run.ps1 -Stage pilot -Root results/reproduction
./scripts/run.ps1 -Stage budget-sweep -Root results/reproduction
./scripts/run.ps1 -Stage controlled -Root results/reproduction
```

Run the pilot first to create its SFT adapter. The controlled experiment starts both branches from this exact checkpoint. Each branch stops at the next completed optimizer step after its time target. Actual step counts can vary across runs. The scripts pin the model and dataset and run both branches serially.

To rescore an existing run, use the raw generation records and checkpoints produced by the scripts. The commands below assume the same run directory as the example above.

```powershell
python -m math_posttraining.analyze --input results/reproduction/pilot --output results/reanalysis/pilot
python -m math_posttraining.budget_sweep --pilot results/reproduction/pilot --output results/reanalysis/budget-sweep
python -m math_posttraining.controlled --input results/reproduction/controlled --output results/reanalysis/controlled
```

The repository includes [figures, summaries, per-question scores and trainer logs](evidence/). See the [experiment records](PROVENANCE.md) for model and dataset revisions, sample definitions and artifact locations. The scripts write raw generations and checkpoints under the selected run directory.
