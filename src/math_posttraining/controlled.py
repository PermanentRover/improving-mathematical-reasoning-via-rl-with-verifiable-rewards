import hashlib
import argparse
import json
from pathlib import Path
from statistics import fmean as mean

from .analyze import paired, score
from .io import read_jsonl, write_results

OFFSET, COUNT = 112, 24


def check_holdout(new_rows):
    manifest = Path(__file__).with_name("prior_test_ids.json")
    seen = set(json.loads(manifest.read_text(encoding="utf-8")))
    if set(ids(new_rows)) & seen:
        raise ValueError("Fresh test questions overlap the earlier experiments")


def read_run(root, name, split, offset, count):
    file = root / f"{name}.jsonl"
    rows = read_jsonl(file)
    meta = json.loads(file.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if (meta["split"], meta.get("offset", 0), meta["limit"]) != (split, offset, count):
        raise ValueError(f"Wrong split or sample bounds: {file}")
    if len(rows) != count or len(set(ids(rows))) != count:
        raise ValueError(f"Missing or repeated questions: {file}")
    return rows, meta


def ids(rows):
    return [r["problem_id"] for r in rows]


def assert_protocol(anchor, other, keys):
    if any(anchor.get(key) != other.get(key) for key in keys):
        raise ValueError("Model, dataset or generation protocols differ")


def summarize_row(name, values, baseline):
    correct, tokens, truncated, parsed = zip(*values, strict=True)
    return {"method": name, "n": len(correct), "correct": float(sum(correct)),
            "accuracy": float(mean(correct)), "mean_tokens": float(mean(tokens)),
            "truncation_rate": float(mean(truncated)), "parse_rate": float(mean(parsed)),
            "accuracy_delta": float(mean(correct) - mean(baseline)),
            "paired_accuracy_ci": paired(baseline, correct)}


def plot_summary(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    bars = ax.bar([r["method"] for r in table], [100 * r["accuracy"] for r in table],
                  color=["#64748b", "#0284c7", "#059669"])
    ax.bar_label(bars, labels=[f"{int(r['correct'])}/{r['n']}" for r in table], padding=5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Strict GSM8K accuracy (%)")
    ax.set_title(f"Verifiable math post-training · {table[0]['n']} fresh held-out questions")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "results.png", dpi=180)
    plt.close(fig)


def evaluate(root, output):
    start, meta = read_run(root, "start", "test", OFFSET, COUNT)
    check_holdout(start)
    reference = [score(row, 256, None) for row in start]
    conditions = {"Starting SFT": reference}
    training = {}
    training_logs = {}
    audit = [{"arm": "Starting SFT", "problem_id": row["problem_id"]}
             for row, result in zip(start, reference, strict=True) if not result[2] and not result[3]]
    for name, stage in (("Continued SFT", "sft-continued"), ("GRPO", "grpo")):
        rows, this_meta = read_run(root, stage, "test", OFFSET, COUNT)
        assert_protocol(meta, this_meta, ("model", "revision", "dataset_revision", "seed", "budget", "chat", "short", "cache", "batch_size"))
        if ids(start) != ids(rows):
            raise ValueError("Unpaired checkpoint outputs")
        conditions[name] = [score(row, 256, None) for row in rows]
        info = json.loads((root / stage / "run.json").read_text(encoding="utf-8"))
        with (root / stage / "adapter_model.safetensors").open("rb") as stream:
            adapter_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if adapter_sha != this_meta["adapter_sha256"] or adapter_sha == info["initial_adapter_sha256"]:
            raise ValueError("Checkpoint was not updated or evaluation loaded a different adapter")
        info["final_adapter_sha256"] = adapter_sha
        logs = json.loads((root / stage / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
        training_logs[stage] = logs
        info.pop("output")
        info.pop("sft_adapter")
        info["processed_tokens"] = max(x.get("num_tokens", 0) for x in logs)
        rewards = [entry for entry in logs if "frac_reward_zero_std" in entry]
        if rewards:
            info["mean_zero_variance_group_rate"] = mean(x["frac_reward_zero_std"] for x in rewards)
            info["mean_rollout_reward"] = mean(x["reward"] for x in rewards)
        training[name] = info
        # Inspect every terminated but unparsed completion separately from scored outcomes.
        for row, result in zip(rows, conditions[name], strict=True):
            if not result[2] and not result[3]:
                audit.append({"arm": name, "problem_id": row["problem_id"]})
    sft, grpo = training.values()
    assert_protocol(sft, grpo, ("initial_adapter_sha256", "max_seconds", "seed", "learning_rate",
                               "model", "revision", "dataset_revision", "limit"))
    if meta["adapter_sha256"] != sft["initial_adapter_sha256"]:
        raise ValueError("Starting evaluation does not match the branches' initial adapter")
    if {sft["stage"], grpo["stage"]} != {"sft", "grpo"} or any(
        info["timed_loop_seconds"] < info["max_seconds"] for info in training.values()
    ):
        raise ValueError("Timed training protocol did not complete")
    sft_results = [r[0] for r in conditions["Continued SFT"]]
    grpo_results = [r[0] for r in conditions["GRPO"]]
    meta.pop("adapter")
    summary = {"n": COUNT, "test_offset": OFFSET, "run": meta, "training": training,
               "metrics": [summarize_row(name, values, [r[0] for r in reference])
                           for name, values in conditions.items()],
               "grpo_vs_continued_sft": {"accuracy_delta": mean(grpo_results) - mean(sft_results),
                                         "paired_accuracy_ci": paired(sft_results, grpo_results)},
               "terminated_unparsed_for_review": audit}
    measurements = [
        {"problem_id": row_id, "checkpoint": name, "correct": values[i][0],
         "output_tokens": values[i][1], "truncated": values[i][2], "parsed": values[i][3]}
        for name, values in conditions.items() for i, row_id in enumerate(ids(start))
    ]
    write_results(output, summary, measurements)
    for stage, logs in training_logs.items():
        (output / f"{stage}-training-log.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    plot_summary(summary["metrics"], output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/controlled"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.input, args.output)


if __name__ == "__main__":
    main()
