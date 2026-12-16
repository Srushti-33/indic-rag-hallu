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


@pytest.fixture
def restore_gqa_check(monkeypatch):
    from transformers.integrations import sdpa_attention

    # monkeypatch puts the original back after the test, whatever the test switched
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    return sdpa_attention


def test_kv_heads_are_repeated_before_sdpa_only_on_gpus_without_flash(restore_gqa_check):
    from indichallu.generation.backends import repeat_kv_heads_before_sdpa

    sdpa = restore_gqa_check
    original = sdpa.use_gqa_in_sdpa
    for capability in (None, (8, 0), (8, 6), (9, 0)):
        assert repeat_kv_heads_before_sdpa(capability) is False
        assert sdpa.use_gqa_in_sdpa is original
    assert repeat_kv_heads_before_sdpa((7, 5)) is True  # the Kaggle T4
    assert sdpa.use_gqa_in_sdpa(None, None, None) is False
    assert backend([1]).sdpa_repeat_kv is False  # a model off CUDA


def test_repeated_heads_take_sdpa_without_enable_gqa_and_give_the_same_logits(
    restore_gqa_check, monkeypatch
):
    """A tiny Qwen3 with grouped-query attention (4 query heads, 2 key/value heads), one
    unpadded prompt as in generation: before the switch SDPA is asked for enable_gqa (the
    math kernel on a T4); after it, SDPA gets as many key/value heads as query heads and no
    enable_gqa, which its memory-efficient kernel accepts (D-057)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from indichallu.generation.backends import repeat_kv_heads_before_sdpa

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model.config._attn_implementation = "sdpa"
    calls = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, **kw):
        calls.append((query.shape[1], key.shape[1], kw.get("enable_gqa", False)))
        return real(query, key, value, **kw)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    ids = torch.randint(0, 50, (1, 12))
    with torch.inference_mode():
        before = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        assert calls == [(4, 2, True)]
        assert repeat_kv_heads_before_sdpa((7, 5))
        after = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    assert calls[1] == (4, 4, False)
    torch.testing.assert_close(before, after)


class Loaded:
    """Stands in for a loaded model: records whether it was moved with ``.to``."""

    moved_to = None

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        return self


@pytest.mark.parametrize(
    ("gpus", "quantization", "device_map", "moved_to"),
    [
        (2, None, "balanced", None),  # T4 x2: layers spread, never moved afterwards
        (2, "4bit", "balanced", None),
        (1, None, None, "cpu"),  # one GPU or none: the usual placement
        (1, "4bit", {"": 0}, None),
    ],
)
def test_balanced_placement_uses_every_gpu(monkeypatch, gpus, quantization, device_map, moved_to):
    """D-060: ``device: balanced`` spreads the layers over the visible GPUs."""
    import transformers

    from indichallu.generation import backends

    seen = {}

    def from_pretrained(model_id, **kwargs):
        seen.update(kwargs)
        return Loaded()

    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    if quantization:
        monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **k: k, raising=False)
    _, model = backends._hf_causal_lm("m", "r", quantization, "float32", backends.BALANCED)
    assert seen.get("device_map") == device_map
    assert model.moved_to == moved_to


def test_t56_generators_use_both_gpus_without_changing_their_cache_keys():
    for name in ("m0_hf", "qwen25_7b", "llama31_8b", "b3_gemma"):
        cfg = load_generator_config(name)
        assert cfg.device == "balanced"
        assert "device" not in cfg.identity()  # placement never changes a cached answer
