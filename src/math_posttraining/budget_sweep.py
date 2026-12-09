"""Analyze checkpoint sensitivity to token caps."""
import argparse
import json
from pathlib import Path
from statistics import mean
from .analyze import paired, score
from .io import read_jsonl, write_results


def replay(pilot, output):
    from transformers import AutoTokenizer

    labels = {"base": "Base", "sft": "SFT", "grpo": "SFT + GRPO"}
    data = {}
    metadata = {}
    for stage in labels:
        folder = pilot
        data[stage] = read_jsonl(folder / f"{stage}.jsonl")
        metadata[stage] = json.loads((folder / f"{stage}.meta.json").read_text(encoding="utf-8"))
    base = metadata["base"]
    ids = [r["problem_id"] for r in data["base"]]
    protocols = ("model", "revision", "dataset_revision", "split", "budget", "seed", "chat", "short", "batch_size")
    for stage in labels:
        if (len(ids) != 96 or len(set(ids)) != len(ids) or
            ids != [r["problem_id"] for r in data[stage]] or
            any(metadata[stage][key] != base[key] for key in protocols)):
            raise ValueError(f"Replay requires a common evaluation protocol and ordered question IDs: {stage}")
    if base["split"] != "test" or base["budget"] != 256:
        raise ValueError("Unexpected replay split or maximum budget")
    tokenizer = AutoTokenizer.from_pretrained(base["model"], revision=base["revision"])
    measurements = []
    summary = {"n": len(ids), "protocol": {key: base[key] for key in protocols}, "metrics": [],
               "grpo_vs_sft": [], "method": "post-hoc prefix replay of fixed 256-token greedy trajectories"}
    for cap in (64, 128, 192, 256):
        results = {stage: [score(r, cap, tokenizer) for r in rows] for stage, rows in data.items()}
        for stage, values in results.items():
            correct, tokens, truncated, parsed = zip(*values, strict=True)
            summary["metrics"].append({"cap": cap, "checkpoint": labels[stage],
                                       "correct": sum(correct), "accuracy": mean(correct),
                                       "mean_tokens": mean(tokens), "truncated": sum(truncated),
                                       "parsed": sum(parsed)})
            for problem_id, value in zip(ids, values, strict=True):
                measurements.append(dict(zip(
                    ("problem_id", "cap", "checkpoint", "correct", "output_tokens", "truncated", "parsed"),
                    (problem_id, cap, labels[stage], *value), strict=True,
                )))
        sft = [r[0] for r in results["sft"]]
        grpo = [r[0] for r in results["grpo"]]
        sft_tokens = [r[1] for r in results["sft"]]
        grpo_tokens = [r[1] for r in results["grpo"]]
        summary["grpo_vs_sft"].append({"cap": cap, "accuracy_delta": mean(grpo) - mean(sft),
                                      "paired_ci": paired(sft, grpo),
                                      "new_correct": sum(b > a for a, b in zip(sft, grpo, strict=True)),
                                      "lost_correct": sum(b < a for a, b in zip(sft, grpo, strict=True)),
                                      "token_delta": mean(grpo_tokens) - mean(sft_tokens),
                                      "token_delta_ci": paired(sft_tokens, grpo_tokens)})
    write_results(output, summary, measurements)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (cap_ax, cost_ax) = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", sharey=True)
    for checkpoint, color in zip(labels.values(), ("#64748b", "#0284c7", "#059669"), strict=True):
        rows = [row for row in summary["metrics"] if row["checkpoint"] == checkpoint]
        acc = [100 * row["accuracy"] for row in rows]
        cap_ax.plot([row["cap"] for row in rows], acc, marker="o", color=color, label=checkpoint)
        cost_ax.plot([row["mean_tokens"] for row in rows], acc, marker="o", color=color)
    cap_ax.set(xlabel="Generation cap (tokens)", ylabel="Strict GSM8K accuracy (%)", xticks=[64, 128, 192, 256])
    cost_ax.set(xlabel="Mean generated tokens")
    cap_ax.legend(frameon=False)
    for ax in (cap_ax, cost_ax):
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Post-training checkpoints under common caps · 96 paired questions")
    fig.savefig(output / "frontier.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("results/pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.pilot, args.output)


if __name__ == "__main__":
    main()
