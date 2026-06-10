"""Thin wrapper around HuggingFace Transformers for chat-style generation.

Used by every baseline so they share a single, swappable LLM interface.

Example:
    backend = HFBackend("Qwen/Qwen2.5-7B-Instruct", load_in_4bit=True)
    out = backend.chat([{"role": "user", "content": "Hi"}], max_new_tokens=64)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

# Lazy import torch / transformers so the module can be imported in CPU-only
# smoke tests without the heavy deps installed.
def _lazy_imports():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return torch, AutoModelForCausalLM, AutoTokenizer


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    repetition_penalty: float = 1.0


@dataclass
class HFBackend:
    model_name: str
    device: str | None = None  # "cuda" / "cpu" / None=auto
    dtype: str = "auto"        # "auto" / "float16" / "bfloat16" / "float32"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    trust_remote_code: bool = True
    cache_dir: str | None = None

    _model: Any = field(default=None, init=False, repr=False)
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def load(self) -> None:
        if self._model is not None:
            return
        torch, AutoModelForCausalLM, AutoTokenizer = _lazy_imports()
        token = os.environ.get("HF_TOKEN")

        kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "cache_dir": self.cache_dir,
        }
        if self.load_in_4bit or self.load_in_8bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=self.load_in_4bit,
                load_in_8bit=self.load_in_8bit,
                bnb_4bit_compute_dtype=torch.bfloat16 if self.load_in_4bit else None,
            )
        else:
            torch_dtype = {
                "auto": "auto",
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[self.dtype]
            kwargs["torch_dtype"] = torch_dtype

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, token=token, trust_remote_code=self.trust_remote_code,
            cache_dir=self.cache_dir,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            token=token,
            device_map="auto" if self.device is None else self.device,
            **kwargs,
        )
        self._model.eval()

    def chat(self, messages: list[dict[str, str]], gen: GenerationConfig | None = None) -> str:
        """Run a chat completion. ``messages`` follows the OpenAI-style format."""
        self.load()
        torch, *_ = _lazy_imports()
        gen = gen or GenerationConfig()

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        else:
            # Fallback: dumb concatenation, good enough for non-chat base models.
            prompt = "\n\n".join(f"[{m['role']}]: {m['content']}" for m in messages)
            prompt += "\n\n[assistant]:"

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=gen.max_new_tokens,
                temperature=gen.temperature,
                top_p=gen.top_p,
                do_sample=gen.do_sample,
                repetition_penalty=gen.repetition_penalty,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
