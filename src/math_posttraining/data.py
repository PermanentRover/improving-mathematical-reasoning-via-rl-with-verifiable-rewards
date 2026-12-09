"""Stable GSM8K split and prompt construction."""
import hashlib


def prompt(question: str, short: bool = False) -> str:
    instruction = "Use only essential steps. " if short else "Show your reasoning. "
    return f"Solve the math problem. {instruction}End with 'Final answer: <number>'.\nProblem: {question}\nSolution:"


def load_gsm8k(split: str, limit: int | None = None, seed: int = 42, revision: str | None = None):
    from datasets import load_dataset
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    raw = load_dataset("openai/gsm8k", "main", revision=revision, split="test" if split == "test" else "train")
    rows = []
    for row in raw:
        digest = hashlib.sha256((str(seed) + "\0" + row["question"]).encode()).hexdigest()
        bucket = int(digest[:8], 16) % 10
        if split == "train" and bucket == 0 or split == "validation" and bucket != 0:
            continue
        rows.append({"id": hashlib.sha256(row["question"].encode()).hexdigest()[:16], **row})
    rows.sort(key=lambda r: r["id"])
    return rows[:limit] if limit is not None else rows
