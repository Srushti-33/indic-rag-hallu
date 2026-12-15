"""Generation backends behind one interface (CLAUDE.md §3 row 6).

* :class:`OllamaBackend`: native Ollama ``/api/chat`` (supports ``think: false`` for
  Qwen3). The M0 generator runs here, on the laptop GPU.
* :class:`OpenAICompatibleBackend`: any OpenAI-compatible server (e.g. vLLM on the T4).
* :class:`HFTransformersBackend`: a pinned Hugging Face checkpoint in-process, optionally
  4-bit (bitsandbytes, the ``gpu`` extra), for the M1 models on the T4: the B3 judge (T58)
  and the 7-10B generators (T56).
* :class:`MockBackend`: deterministic, for tests.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class Generation:
    text: str  # the answer, with any <think>...</think> block removed
    raw: str  # exactly what the backend returned
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    name: str

    def generate(self, prompt: str, decoding: dict[str, Any]) -> Generation: ...


def clean_answer(raw: str) -> str:
    """Drop a reasoning block if one slipped through, and surrounding whitespace."""
    return THINK_BLOCK.sub("", raw).strip()


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str,
        timeout: float = 600.0,
        expected_digest: str | None = None,
    ):
        # accept either .../v1 (OpenAI-compatible root) or the server root
        self.model = model
        self.root = base_url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.expected_digest = expected_digest
        self._verified = expected_digest is None

    def installed_digest(self) -> str | None:
        """The digest the server's tag currently resolves to (None if not installed)."""
        with urllib.request.urlopen(f"{self.root}/api/tags", timeout=30) as resp:
            models = json.loads(resp.read().decode("utf-8")).get("models", [])
        names = {self.model, self.model if ":" in self.model else f"{self.model}:latest"}
        return next((m.get("digest") for m in models if m.get("name") in names), None)

    def verify(self) -> None:
        """Refuse to generate unless the tag resolves to the pinned weights: a tag is
        mutable (``qwen3:4b`` moved to the Thinking model), a digest is not."""
        if self._verified:
            return
        found = self.installed_digest()
        if found != self.expected_digest:
            raise RuntimeError(
                f"Ollama model {self.model!r} resolves to digest {found!r}, but the config "
                f"pins {self.expected_digest!r}; pull the pinned model or update the config"
            )
        self._verified = True

    @property
    def verified_digest(self) -> str | None:
        """The pinned digest once :meth:`verify` has confirmed it, else None."""
        return self.expected_digest if self._verified else None

    def request_body(self, prompt: str, decoding: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": bool(decoding.get("think", False)),
            "options": {
                "temperature": decoding["temperature"],
                "top_p": decoding.get("top_p", 1.0),
                "seed": decoding.get("seed", 0),
                "num_predict": decoding["max_new_tokens"],
                "num_ctx": decoding.get("num_ctx", 8192),
            },
        }

    def generate(self, prompt: str, decoding: dict[str, Any]) -> Generation:
        self.verify()  # once per backend, before the first request
        body = json.dumps(self.request_body(prompt, decoding)).encode("utf-8")
        request = urllib.request.Request(
            f"{self.root}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # Ollama explains a 400 in the body
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"Ollama /api/chat returned HTTP {e.code}: {detail}") from e
        seconds = time.perf_counter() - start
        raw = data["message"]["content"]
        return Generation(
            text=clean_answer(raw),
            raw=raw,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            seconds=seconds,
            extra={"done_reason": data.get("done_reason")},
        )


class OpenAICompatibleBackend:
    name = "openai_compatible"

    def __init__(self, model: str, base_url: str, api_key: str = "none"):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(self, prompt: str, decoding: dict[str, Any]) -> Generation:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=decoding["temperature"],
            top_p=decoding.get("top_p", 1.0),
            seed=decoding.get("seed", 0),
            max_tokens=decoding["max_new_tokens"],
        )
        raw = resp.choices[0].message.content or ""
        usage = resp.usage
        return Generation(
            text=clean_answer(raw),
            raw=raw,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            seconds=time.perf_counter() - start,
            extra={"finish_reason": resp.choices[0].finish_reason},
        )


DTYPES = ("float16", "bfloat16", "float32")


class HFTransformersBackend:
    """A causal LM from the Hub at a pinned revision, greedy, through its chat template.

    ``quantization: "4bit"`` loads NF4 weights with bitsandbytes; ``compute_dtype`` is the
    dtype of the activations (float32 avoids the float16 overflow some models, Gemma among
    them, show on GPUs without bfloat16 such as the T4). ``build`` replaces the loader in
    tests.

    Decoding keys besides ``temperature`` (must be 0: greedy) and ``max_new_tokens``:

    * ``assistant_prefix``: text the reply is made to start with (it is part of ``raw``
      and ``text``), e.g. ``"VERDICT:"`` to fix the first field of a format;
    * ``score_tokens``: a list of words; ``extra["first_token_probs"]`` then holds, for each,
      the probability of its first token at the first generated step (the largest over the
      word with and without a leading space). A variant whose first token is whitespace
      only is skipped: that token carries no word, and two words could share it.

    ``stop_ids`` are the token ids that end a reply (the generation config's EOS ids, e.g.
    Gemma's ``<end_of_turn>``, and the tokenizer's EOS); runs record them.
    """

    name = "hf_transformers"

    def __init__(
        self,
        model_id: str,
        revision: str,
        quantization: str | None = None,
        compute_dtype: str = "float16",
        device: str | None = None,
        build=None,
    ):
        if quantization not in (None, "4bit"):
            raise ValueError(f"unknown quantization {quantization!r}")
        if compute_dtype not in DTYPES:
            raise ValueError(f"compute_dtype must be one of {DTYPES}")
        self.model_id, self.revision = model_id, revision
        self.tokenizer, self.model = (build or _hf_causal_lm)(
            model_id, revision, quantization, compute_dtype, device
        )
        stops = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        stops = set(stops if isinstance(stops, list) else [stops] if stops is not None else [])
        if self.tokenizer.eos_token_id is not None:
            stops.add(self.tokenizer.eos_token_id)
        self.stop_ids = sorted(stops)

    def chat_text(self, prompt: str, prefix: str = "") -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text + prefix

    def generate(self, prompt: str, decoding: dict[str, Any]) -> Generation:
        import torch

        if decoding["temperature"] != 0:
            raise ValueError("HFTransformersBackend decodes greedily: temperature must be 0")
        prefix = decoding.get("assistant_prefix", "")
        text = self.chat_text(prompt, prefix)
        # the chat template already holds the special tokens (e.g. <bos>)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        n_prompt = int(enc["input_ids"].shape[1])
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                # greedy, stated in full: a model's own generation_config.json can carry
                # settings that change greedy output (Qwen2.5-7B: repetition_penalty 1.05),
                # and every generator must decode under the same fixed config (D-051)
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                max_new_tokens=decoding["max_new_tokens"],
                output_scores=bool(decoding.get("score_tokens")),
                return_dict_in_generate=True,
            )
        seconds = time.perf_counter() - start
        new = out.sequences[0, n_prompt:]
        reply = self.tokenizer.decode(new, skip_special_tokens=True)
        raw = prefix + reply
        extra: dict[str, Any] = {}
        if decoding.get("score_tokens"):
            probs = torch.softmax(out.scores[0][0].float(), dim=-1)
            extra["first_token_probs"] = {
                w: self._first_token_prob(probs, w) for w in decoding["score_tokens"]
            }
        stopped = len(new) < decoding["max_new_tokens"] or (
            len(new) > 0 and int(new[-1]) in self.stop_ids
        )
        extra["finish_reason"] = "stop" if stopped else "length"
        return Generation(
            text=clean_answer(raw),
            raw=raw,
            prompt_tokens=n_prompt,
            completion_tokens=int(len(new)),
            seconds=seconds,
            extra=extra,
        )

    def _first_token_prob(self, probs, word: str) -> float:
        best = 0.0
        for variant in (word, " " + word):
            ids = self.tokenizer.encode(variant, add_special_tokens=False)
            if ids and self.tokenizer.decode([ids[0]], skip_special_tokens=False).strip():
                best = max(best, float(probs[ids[0]]))
        return best


def _hf_causal_lm(model_id, revision, quantization, compute_dtype, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, compute_dtype)
    kwargs: dict[str, Any] = {"revision": revision, "dtype": dtype}
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        kwargs["device_map"] = {"": device or 0}
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if quantization is None:
        model = model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return tokenizer, model.eval()


class MockBackend:
    """Returns ``answer_fn(prompt)``; records every call (for tests)."""

    name = "mock"

    def __init__(self, answer_fn=lambda prompt: "उत्तर।"):
        self.answer_fn = answer_fn
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def generate(self, prompt: str, decoding: dict[str, Any]) -> Generation:
        self.calls.append((prompt, dict(decoding)))
        raw = self.answer_fn(prompt)
        return Generation(text=clean_answer(raw), raw=raw)
