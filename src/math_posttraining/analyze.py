"""Paired analysis of the GPU pilot."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .io import read_jsonl
from .verifier import extract_answer, is_correct


def score(row, cap, tokenizer):
    tokens = row["token_ids"]
    truncated = len(tokens) > cap or not row["eos"]
    completion = row["completion"] if len(tokens) <= cap else tokenizer.decode(
        tokens[:cap], skip_special_tokens=True,
    )
    final = completion.rsplit("</think>", 1)[-1]
    return (int(not truncated and is_correct(final, row["answer"])),
            min(len(tokens), cap), int(truncated), int(extract_answer(final) is not None))


def paired(anchor, candidate, seed=42):
    import numpy as np

    d = np.asarray(candidate, dtype=float) - np.asarray(anchor, dtype=float)
    indices = np.random.default_rng(seed).integers(0, len(d), size=(5000, len(d)))
    return np.quantile(d[indices].mean(axis=1), [0.025, 0.975]).tolist()


def compare(groups, problem_ids, output, reference):
    import numpy as np

    anchor = np.asarray(groups[reference])
    table = []
    for name, values in groups.items():
        a = np.asarray(values)
        accuracy, tokens, cap, parsed = a.mean(axis=0)
        table.append({"method": name, "n": len(a), "accuracy": accuracy, "mean_tokens": tokens,
                      "truncated": cap, "parse_rate": parsed,
                      "complete_unparseable": float(((a[:, 2] == 0) & (a[:, 3] == 0)).mean()),
                      "complete_wrong": float(((a[:, 2] == 0) & (a[:, 3] == 1) & (a[:, 0] == 0)).mean()),
                      "accuracy_change": accuracy - anchor[:, 0].mean(),
                      "accuracy_change_ci": paired(anchor[:, 0], a[:, 0]),
                      "token_change_ci": paired(anchor[:, 1], a[:, 1])})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (output / "metrics.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    with (output / "questions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem_id", "method", "correct", "output_tokens", "truncated", "parsed"])
        for name, values in groups.items():
            for problem_id, row in zip(problem_ids, values, strict=True):
                writer.writerow([problem_id, name, *row])
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def load(name):
        rows = read_jsonl(args.input / f"{name}.jsonl")
        meta = json.loads((args.input / f"{name}.meta.json").read_text(encoding="utf-8"))
        if len(rows) != meta["limit"] or len({r["problem_id"] for r in rows}) != len(rows):
            raise ValueError(f"Incomplete or duplicate results for {name}")
        return rows, meta

    def align(anchor, comparison):
        if [r["problem_id"] for r in anchor] != [r["problem_id"] for r in comparison]:
            raise ValueError("Paired results require identical ordered question IDs")

    groups = {}
    diagnostics = {}
    hardware = {}

    def record_timing(name, rows, meta):
        batch_seconds = {row["batch"]: row["batch_latency_s"] for row in rows}
        hardware[name] = {"median_batch_seconds": median(batch_seconds.values()),
                          "total_batch_seconds": sum(batch_seconds.values()),
                          "peak_allocated_bytes": meta["peak_allocated_bytes"],
                          "peak_reserved_bytes": meta["peak_reserved_bytes"]}

    test, meta = load("base")
    for key, label in (("base", "Base"), ("sft", "SFT"), ("grpo", "SFT + GRPO")):
        rows, checkpoint_meta = load(key)
        align(test, rows)
        record_timing(key, rows, checkpoint_meta)
        groups[label] = [score(r, meta["budget"], None) for r in rows]
    anchor = "Base"
    table = compare(groups, [row["problem_id"] for row in test], args.output, anchor)
    (args.output / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
    if diagnostics:
        (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    sft = np.asarray(groups["SFT"])
    grpo = np.asarray(groups["SFT + GRPO"])
    delta = {"accuracy_change": float((grpo[:, 0] - sft[:, 0]).mean()),
             "accuracy_change_ci": paired(sft[:, 0], grpo[:, 0]),
             "mean_token_change": float((grpo[:, 1] - sft[:, 1]).mean())}
    (args.output / "grpo_vs_sft.json").write_text(json.dumps(delta, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    bars = ax.bar([r["method"] for r in table], [100 * r["accuracy"] for r in table],
                  color=["#64748b", "#0284c7", "#059669"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_title(f"Verifiable math post-training · {len(test)} held-out questions")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(args.output / "accuracy.png", dpi=180)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), layout="constrained")
    for ax, stage, key, label in (
        (axes[0], "sft", "loss", "SFT completion loss"),
        (axes[1], "grpo", "reward", "GRPO mean rollout reward"),
    ):
        path = args.input / stage / "trainer_state.json"
        logs = json.loads(path.read_text(encoding="utf-8"))["log_history"]
        samples = [(row["step"], row[key]) for row in logs if key in row]
        if samples:
            ax.plot(*zip(*samples), linewidth=1, color="#0369a1")
        ax.set_ylabel(label)
        ax.set_xlabel(f"{stage.upper()} optimizer step")
        ax.grid(alpha=0.2)
    fig.savefig(args.output / "training.png", dpi=180)
    for row in table:
        print(row)


if __name__ == "__main__":
    main()
