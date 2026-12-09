"""Small-scale SFT and GRPO entry point; run only after a GPU smoke test."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from .data import load_gsm8k, prompt
from .verifier import is_correct


def reward_fn(completions, answer, **kwargs):
    return [float(is_correct(c, a)) for c, a in zip(completions, answer, strict=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo"])
    parser.add_argument("--model", required=True, help="Base model repository")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--sft-adapter", help="Warm-start adapter, required for GRPO")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--completion-length", type=int, default=192)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    if args.stage == "grpo" and not args.sft_adapter:
        parser.error("GRPO requires --sft-adapter")
    if args.max_seconds is not None and (args.max_seconds <= 0 or not args.sft_adapter):
        parser.error("timed continuation requires a positive budget and an SFT adapter")
    if Path(args.output).exists():
        parser.error("output already exists, choose a fresh checkpoint directory")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    set_seed(args.seed)
    rows = load_gsm8k("train", args.limit, args.seed, args.dataset_revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    common = dict(output_dir=args.output, max_steps=args.steps, seed=args.seed,
                  bf16=True, logging_steps=1, save_strategy="no", report_to="none")
    if args.sft_adapter:
        model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
    if args.max_seconds is not None:
        common.update(lr_scheduler_type="constant", disable_tqdm=True)
    timer = None
    if args.max_seconds is not None:
        class WallLimit(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                self.start = time.perf_counter()
                self.elapsed = 0.0

            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                self.elapsed = time.perf_counter() - self.start
                if self.elapsed >= budget_seconds:
                    control.should_training_stop = True
                return control

        budget_seconds = args.max_seconds
        timer = WallLimit()
    callbacks = [timer] if timer else []
    learning_rate = args.learning_rate if args.learning_rate is not None else (2e-4 if args.stage == "sft" else 1e-5)
    if args.stage == "sft":
        data = Dataset.from_list([{"prompt": prompt(r["question"]), "completion": " " + r["answer"].replace("####", "Final answer:")} for r in rows])
        config = SFTConfig(**common, per_device_train_batch_size=2,
                           gradient_accumulation_steps=4, learning_rate=learning_rate, max_length=512,
                           completion_only_loss=True)
        lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
        trainer = SFTTrainer(model=model, args=config, train_dataset=data,
                             processing_class=tokenizer, peft_config=None if args.sft_adapter else lora,
                             callbacks=callbacks)
    else:
        data = Dataset.from_list([{"prompt": prompt(r["question"]), "answer": r["answer"]} for r in rows])
        config = GRPOConfig(**common, per_device_train_batch_size=4, num_generations=4,
                            max_completion_length=args.completion_length, learning_rate=learning_rate,
                            max_prompt_length=384, beta=0.0, loss_type="grpo",
                            temperature=0.9, gradient_checkpointing=True)
        trainer = GRPOTrainer(model=model, args=config, train_dataset=data,
                              processing_class=tokenizer, reward_funcs=reward_fn, callbacks=callbacks)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    trainer.save_model(args.output)
    trainer.state.save_to_json(str(Path(args.output) / "trainer_state.json"))
    Path(args.output).mkdir(parents=True, exist_ok=True)
    run = {**vars(args), "train_seconds": elapsed, "gpu": torch.cuda.get_device_name(),
           "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
           "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "train_examples": len(rows),
           "optimizer_steps": trainer.state.global_step, "learning_rate": learning_rate}
    if timer:
        run["timed_loop_seconds"] = timer.elapsed
    if args.sft_adapter:
        with (Path(args.sft_adapter) / "adapter_model.safetensors").open("rb") as stream:
            run["initial_adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (Path(args.output) / "adapter_model.safetensors").open("rb") as stream:
        run["final_adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (Path(args.output) / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
