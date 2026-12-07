"""Single-GPU completion-only QLoRA training for both ReDence roles."""

import argparse
import json
from pathlib import Path

from framework.redence_protocol import MODEL_DIR
from training.redence_data import DEC, INV, examples


def train(role):
    p = argparse.ArgumentParser(
        description=f"Train and save the ReDence {role} adapter."
    )
    p.add_argument("--investigator-data", type=Path, default=INV)
    p.add_argument("--decider-data", type=Path, default=DEC)
    p.add_argument(
        "--labels",
        type=Path,
        help="Human-validated CSV with target_url,verdict,category.",
    )
    p.add_argument("--output", type=Path, default=MODEL_DIR / "retrained" / role)
    p.add_argument(
        "--base-model", help="HF checkpoint name or local checkpoint directory"
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume", type=Path, help="Resume from a Trainer checkpoint directory"
    )
    args = p.parse_args()
    samples, weights, info = examples(
        role, args.investigator_data, args.decider_data, args.labels
    )
    print(json.dumps(info), flush=True)
    if args.prepare_only:
        return
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from framework.redence_models import BASES, LENGTH, base_model, fitted

    base = args.base_model or BASES[role]
    limit = LENGTH[role]
    is_inv = role == "investigator"
    if Path(base).is_dir():
        base = str(Path(base).resolve())
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error(
            "Output directory already contains files. Choose another --output or use --resume."
        )
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(base)
    processor = AutoProcessor.from_pretrained(base) if is_inv else None

    class Data(torch.utils.data.Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, i):
            msgs, answer, category_weight = samples[i]
            enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
            target = enc.input_ids + [tok.eos_token_id]
            import re

            span = re.search(r'"category":(".*?"|null)', answer) if is_inv else None
            tw = [
                category_weight
                if span and b > span.start(1) and a < span.end(1)
                else 1.0
                for a, b in enc.offset_mapping
            ] + [1.0]
            _, prefix = fitted(
                tok,
                msgs,
                limit - len(target),
                re.findall(r"\bE\d+\b", answer) if span else (),
            )
            return {"input_ids": prefix + target, "start": len(prefix), "weights": tw}

    def collate(batch):
        (row,) = batch
        return {
            "input_ids": torch.tensor([row["input_ids"]]),
            "start": row["start"],
            "weights": torch.tensor(row["weights"], dtype=torch.float),
        }

    class SFT(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            if weights:
                return torch.utils.data.WeightedRandomSampler(
                    torch.tensor(weights, dtype=torch.double),
                    len(weights),
                    replacement=True,
                )
            return super()._get_train_sampler(train_dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            ids = inputs["input_ids"]
            start = inputs["start"]
            # Predict only target tokens and EOS. Avoid materializing a 16k x vocabulary tensor.
            positions = torch.arange(start - 1, ids.shape[1] - 1, device=ids.device)
            out = model(input_ids=ids, logits_to_keep=positions, use_cache=False)
            loss = torch.nn.functional.cross_entropy(
                out.logits[0].float(), ids[0, start:], reduction="none"
            )
            loss = (loss * inputs["weights"]).mean()
            return (loss, out) if return_outputs else loss

    model = prepare_model_for_kbit_training(
        base_model(base), gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for layer in model.modules():
        kernel = getattr(layer, "chunk_gated_delta_rule", None)
        if kernel is not None:
            print(f"Gated linear attention uses {kernel.__module__}", flush=True)
            break
    rank = 16 if is_inv else 8
    cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*language_model\.layers\.\d+\.(?:self_attn|linear_attn|mlp)\.(?:q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    ta = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accumulate,
        num_train_epochs=3 if is_inv else 1,
        learning_rate=1e-4 if is_inv else 5e-5,
        max_steps=args.max_steps,
        seed=args.seed,
        lr_scheduler_type="constant",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        save_steps=250,
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
    )
    runner = SFT(model=model, args=ta, train_dataset=Data(), data_collator=collate)
    runner.model_accepts_loss_kwargs = False
    runner.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    if processor:
        processor.save_pretrained(args.output)
    meta = dict(
        info,
        role=role,
        base_model=base,
        protocol=1,
        context_length=limit,
        steps=runner.state.global_step,
    )
    (args.output / "redence.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {role} to {args.output}")
