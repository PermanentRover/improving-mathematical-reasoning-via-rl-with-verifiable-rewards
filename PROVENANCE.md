# Experiment records

The experiments use `Qwen/Qwen2.5-0.5B` at revision `060db6499f32faf8b98477b0a26969ef7d8b9987` and `openai/gsm8k` at revision `740312add88f781978c0658806c59bc2815b9866`. The [run script](scripts/run.ps1) pins these revisions and records the commands for each experiment.

| Study | Test sample | Records |
|---|---|---|
| Pilot | 96 GSM8K questions | [Training metadata](evidence/pilot/training-runs.json), [per-question scores](evidence/pilot/questions.csv) |
| Common-cap replay | The same 96 pilot questions | [Sweep summary](evidence/budget-sweep/summary.json), [measurements](evidence/budget-sweep/measurements.csv) |
| Timed continuation | 24 separate GSM8K questions | [Run summary and adapter hashes](evidence/controlled/summary.json), [per-question scores](evidence/controlled/measurements.csv) |

Raw generations and model checkpoints are produced by the reproduction commands and are excluded from Git. The checked-in tables and figures report the recorded runs.
