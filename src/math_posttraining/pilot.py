"""Greedy GPU evaluation for mathematical reasoning."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

from .data import load_gsm8k, prompt
from .verifier import extract_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--cache", choices=("dynamic", "static"), default="dynamic")
    parser.add_argument("--adapter")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append after an interrupted run with the same inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1 or args.offset < 0 or args.batch_size < 1 or args.budget < 1:
        parser.error("invalid sample or generation size")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda")
    adapter_sha = None
    if args.adapter:
        from peft import PeftModel
        with (Path(args.adapter) / "adapter_model.safetensors").open("rb") as stream:
            adapter_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    rows = load_gsm8k(args.split, args.offset + args.limit, revision=args.dataset_revision)[args.offset:]
    if len(rows) != args.limit:
        raise ValueError("Requested sample exceeds available examples")
    completed = 0
    first_batch = 0
    if args.resume and args.output.exists():
        if args.output.with_suffix(".meta.json").exists():
            raise ValueError("The output already has final metadata")
        with args.output.open(encoding="utf-8") as stream:
            saved = [json.loads(line) for line in stream]
        completed = len(saved)
        if not 0 <= completed < len(rows) or [r["problem_id"] for r in saved] != [r["id"] for r in rows[:completed]]:
            raise ValueError("Saved rows must be a prefix of the requested evaluation split")
        if saved:
            first_batch = saved[-1]["batch"] + 1
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])

    def inputs_for(examples):
        texts = [prompt(r["question"], args.short) for r in examples]
        if args.chat:
            texts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": t.removesuffix("\nSolution:")}],
                add_generation_prompt=True, tokenize=False, enable_thinking=True,
            ) for t in texts]
        return texts, tokenizer(texts, padding=True, add_special_tokens=not args.chat,
                                return_tensors="pt").to("cuda")

    args.output.parent.mkdir(exist_ok=True, parents=True)
    generation = dict(do_sample=False, pad_token_id=tokenizer.pad_token_id,
                      cache_implementation=args.cache, disable_compile=True)
    mode = "a" if args.resume else "x"
    with torch.inference_mode(), args.output.open(mode, encoding="utf-8") as stream:
        _, warm = inputs_for(rows[:args.batch_size])
        model.generate(**warm, max_new_tokens=8, **generation)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for batch_index, offset in enumerate(range(completed, len(rows), args.batch_size), first_batch):
            batch = rows[offset:offset + args.batch_size]
            start = time.perf_counter()
            texts, inputs = inputs_for(batch)
            output = model.generate(**inputs, max_new_tokens=args.budget, **generation)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            lengths = inputs["attention_mask"].sum(1).tolist()
            for row, text, length, generated in zip(batch, texts, lengths, output.tolist()):
                tokens = generated[inputs["input_ids"].shape[1]:]
                terminal = next((i + 1 for i, token in enumerate(tokens) if token in stops), None)
                if terminal is not None:
                    tokens = tokens[:terminal]
                record = {"problem_id": row["id"], "question": row["question"], "prompt": text,
                          "answer": extract_answer(row["answer"]), "input_tokens": length,
                          "token_ids": tokens, "eos": terminal is not None, "batch": batch_index,
                          "batch_latency_s": elapsed, "completion": tokenizer.decode(tokens, skip_special_tokens=True)}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{offset + len(batch)}/{len(rows)}: {elapsed:.2f}s", flush=True)
    args.output.with_suffix(".meta.json").write_text(json.dumps({
        **vars(args), "output": args.output.name, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "python": platform.python_version(), "seed": 42,
        "resumed_rows": completed,
        "adapter_sha256": adapter_sha,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
