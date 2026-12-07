"""Shared chat rendering, frozen NF4 bases and PEFT adapter inference."""

import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

from framework.redence_protocol import compact, response_schema

BASES = {
    "investigator": "Qwen/Qwen3.5-4B",
    "decider": "togethercomputer/Tev1-4B-experimental",
}
LENGTH = {"investigator": 16384, "decider": 2048}


def base_model(base):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "4-bit ReDence models require a CUDA GPU. Use --prepare-only to inspect the data on CPU."
        )
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    return AutoModelForImageTextToText.from_pretrained(
        base,
        quantization_config=quant,
        dtype=dtype,
        device_map={"": torch.cuda.current_device()},
    )


def render(tok, msgs):
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def fitted(tok, msgs, budget, protected=()):
    """Compact structured history at message boundaries, keeping options and cited evidence."""
    if budget <= 0:
        raise ValueError("Completion exceeds model context")
    ids = tok.encode(render(tok, msgs), add_special_tokens=False)
    if len(ids) <= budget:
        return msgs, ids
    obj = json.loads(msgs[-1]["content"])
    if "phase" in obj:
        obj["history"] = obj.get("history", [])[-2:]
        visible = obj.get("observations", [])
        obj["observations"] = [
            e for e in visible if e["id"] in protected or e in visible[-4:]
        ]
        for e in obj["observations"]:
            e["text"] = e["text"][:850]
    elif "state" in obj:
        st = obj["state"]
        if isinstance(st.get("observations"), list):
            cited = set(st.get("latest_update", {}).get("evidence_ids", ()))
            recent = st["observations"][-3:]
            st["observations"] = [
                e
                for e in st["observations"]
                if e in recent or (isinstance(e, dict) and e.get("id") in cited)
            ]
            for e in st["observations"]:
                if isinstance(e, dict) and "text" in e:
                    e["text"] = e["text"][:180]
    msgs = [*msgs[:-1], {"role": "user", "content": compact(obj)}]
    ids = tok.encode(render(tok, msgs), add_special_tokens=False)
    if len(ids) > budget:
        raise ValueError(
            f"Prompt has {len(ids)} tokens after compaction, budget {budget}"
        )
    return msgs, ids


class Adapter:
    def __init__(self, path, role):
        path = Path(path)
        with (path / "redence.json").open() as f:
            self.meta = json.load(f)
        if self.meta["role"] != role or self.meta["protocol"] != 1:
            raise ValueError(f"Wrong adapter in {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = PeftModel.from_pretrained(
            base_model(self.meta["base_model"]), path
        ).eval()
        self.limit = self.meta["context_length"]
        self.processor = None
        if role == "investigator":
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(path)
            import xgrammar as xgr

            info = xgr.TokenizerInfo.from_huggingface(
                self.tokenizer,
                vocab_size=self.model.get_output_embeddings().weight.shape[0],
            )
            self.compiler = xgr.GrammarCompiler(info)
        self.device = self.model.get_input_embeddings().weight.device

    @torch.inference_mode()
    def choose(self, msgs, count):
        _, ids = fitted(self.tokenizer, msgs, self.limit - 1)
        allowed = [
            self.tokenizer.encode(chr(65 + i), add_special_tokens=False)
            for i in range(count)
        ]
        if not all(len(x) == 1 for x in allowed):
            raise ValueError("Checkpoint must encode each answer letter as one token")
        x = torch.tensor([ids], device=self.device)
        scores = self.model(input_ids=x, logits_to_keep=1, use_cache=False).logits[
            0, -1, [v[0] for v in allowed]
        ]
        return int(scores.argmax().item())

    @torch.inference_mode()
    def generate(self, msgs, max_tokens, seconds, picture=None):
        deadline = time.monotonic() + seconds
        msgs, ids = fitted(
            self.tokenizer, msgs, self.limit - max_tokens - (650 if picture else 0)
        )
        inputs = {
            "input_ids": torch.tensor([ids], device=self.device),
            "attention_mask": torch.ones(
                (1, len(ids)), device=self.device, dtype=torch.long
            ),
        }
        if picture is not None:
            import io

            from PIL import Image

            pic = Image.open(io.BytesIO(picture)).convert("RGB")
            pic.thumbnail((672, 672))
            mm = [
                *msgs[:-1],
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": msgs[-1]["content"]},
                    ],
                },
            ]
            text = self.processor.apply_chat_template(
                mm, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = self.processor(text=[text], images=[pic], return_tensors="pt").to(
                self.device
            )
        n = inputs["input_ids"].shape[1]
        if n + max_tokens > self.limit:
            raise ValueError("Screenshot and text exceed context")
        from xgrammar.contrib.hf import LogitsProcessor

        grammar = self.compiler.compile_json_schema(
            response_schema(json.loads(msgs[-1]["content"])), any_whitespace=False
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "Investigator generation budget expired during input preparation."
            )
        out = self.model.generate(
            **inputs,
            logits_processor=[LogitsProcessor(grammar)],
            do_sample=False,
            max_new_tokens=max_tokens,
            max_time=remaining,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        s = self.tokenizer.decode(out[0, n:], skip_special_tokens=True).strip()
        if s.startswith("```"):
            s = s.partition("\n")[2].rsplit("```", 1)[0].strip()
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Investigator generation budget expired before JSON was complete."
                ) from exc
            raise
        if not isinstance(obj, dict):
            raise ValueError("Expected one JSON object")
        return obj
