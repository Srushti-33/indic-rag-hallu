"""T58: the Hugging Face transformers backend, with a stand-in tokenizer and model."""

from types import SimpleNamespace

import pytest
import torch

from indichallu.generation.backends import HFTransformersBackend
from indichallu.generation.generate import load_generator_config

VOCAB = ["<pad>", "<eos>", "YES", "NO", " YES", " NO", "x", "SPANS", "<end>", " "]


class Tok:
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return f"<user>{messages[0]['content']}</user><model>"

    def __call__(self, text, return_tensors, add_special_tokens):
        assert not add_special_tokens
        self.last = text
        return {"input_ids": torch.zeros((1, len(text)), dtype=torch.long)}

    def __init__(self, spaced=True):
        self.spaced = spaced  # False: " YES" is " " + "YES", as some tokenizers split it

    def decode(self, ids, skip_special_tokens):
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return "".join(VOCAB[i] for i in ids if not VOCAB[i].startswith("<"))

    def encode(self, text, add_special_tokens):
        if text.startswith(" ") and not self.spaced:
            return [VOCAB.index(" "), VOCAB.index(text[1:])]
        return [VOCAB.index(text)] if text in VOCAB else []


class Model:
    """Generates the given token ids; the first step's scores favour " YES"."""

    device = "cpu"
    generation_config = SimpleNamespace(eos_token_id=[1, 8])

    def __init__(self, new):
        self.new = new

    def eval(self):
        return self

    def generate(self, input_ids, do_sample, max_new_tokens, output_scores, **kw):
        assert do_sample is False
        self.kw = kw
        new = torch.tensor([self.new[:max_new_tokens]])
        logits = torch.full((1, len(VOCAB)), -10.0)
        logits[0, 4], logits[0, 5] = 2.0, 1.0  # " YES" > " NO"
        logits[0, 2], logits[0, 3] = 0.5, -1.0  # "YES" > "NO"
        logits[0, 9] = 5.0  # a bare space, likelier than any verdict token
        return SimpleNamespace(
            sequences=torch.cat([input_ids, new], dim=1),
            scores=(logits,) if output_scores else None,
        )


def backend(new, spaced=True):
    return HFTransformersBackend("m/x", "rev", build=lambda *a: (Tok(spaced), Model(new)))


def test_the_prefix_starts_the_reply_and_the_first_token_is_scored():
    b = backend([4, 7, 6, 8])
    g = b.generate(
        "प्रश्न",
        {
            "temperature": 0.0,
            "max_new_tokens": 8,
            "assistant_prefix": "VERDICT:",
            "score_tokens": ["YES", "NO"],
        },
    )
    assert b.tokenizer.last == "<user>प्रश्न</user><model>VERDICT:"
    assert g.raw == "VERDICT: YESSPANSx" and g.completion_tokens == 4
    probs = g.extra["first_token_probs"]
    assert probs["YES"] > probs["NO"] > 0  # " YES" and " NO", the spaced variants
    assert g.extra["finish_reason"] == "stop"


def test_a_shared_whitespace_token_never_scores_a_verdict():
    decoding = {"temperature": 0.0, "max_new_tokens": 4, "score_tokens": ["YES", "NO"]}
    probs = backend([4, 8], spaced=False).generate("q", decoding).extra["first_token_probs"]
    # " YES" and " NO" both start with " ", the likeliest token: skipped, the bare words count
    assert probs["YES"] > probs["NO"] and probs["YES"] < 0.5


def test_greedy_is_stated_in_full_so_model_defaults_cannot_change_it():
    # Qwen2.5-7B's generation_config.json sets repetition_penalty 1.05, which transformers
    # would apply even with do_sample=False (D-051)
    b = backend([6, 1])
    b.generate("q", {"temperature": 0.0, "max_new_tokens": 4})
    kw = b.model.kw
    assert (kw["num_beams"], kw["repetition_penalty"], kw["no_repeat_ngram_size"]) == (1, 1.0, 0)


def test_stop_ids_come_from_the_generation_config_and_the_tokenizer():
    assert backend([1]).stop_ids == [1, 8]


def test_a_reply_cut_at_max_new_tokens_is_marked():
    g = backend([6, 6, 6, 6]).generate("q", {"temperature": 0.0, "max_new_tokens": 3})
    assert g.extra == {"finish_reason": "length"} and g.raw == "xxx"


def test_only_greedy_decoding_and_known_settings():
    with pytest.raises(ValueError, match="temperature"):
        backend([1]).generate("q", {"temperature": 0.7, "max_new_tokens": 3})
    with pytest.raises(ValueError):
        HFTransformersBackend("m", "r", quantization="8bit", build=lambda *a: None)
    with pytest.raises(ValueError):
        HFTransformersBackend("m", "r", compute_dtype="int8", build=lambda *a: None)


def test_the_b3_judge_config_and_unchanged_m0_identity():
    judge = load_generator_config("b3_gemma")
    assert judge.backend == "hf_transformers" and len(judge.hf_revision) == 40
    assert judge.identity()["quantization"] == "4bit"
    assert judge.decoding["temperature"] == 0.0 and judge.decoding["score_tokens"] == ["YES", "NO"]
    m0 = load_generator_config("m0")
    assert set(m0.identity()) == {"backend", "model", "ollama_digest", "hf_revision", "decoding"}
