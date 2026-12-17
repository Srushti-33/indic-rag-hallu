"""T21-T23: prompts, backends, generation cache (no network: mock backend + local server)."""

import http.server
import json
import threading

import pytest

from indichallu.data.schema import RetrievedPassage
from indichallu.generation.backends import MockBackend, OllamaBackend, clean_answer
from indichallu.generation.generate import (
    GenerationCache,
    Generator,
    GeneratorConfig,
    cache_key,
    load_generator_config,
)
from indichallu.generation.prompts import build_prompt, format_passages, load_template


def rp(rank, text, gold=False):
    return RetrievedPassage(
        passage_id=f"p{rank}", text=text, score=1 - rank / 10, rank=rank, is_gold=gold
    )


PASSAGES = [rp(2, "हिमालय उत्तर में है।"), rp(1, "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।", True)]

# --- prompts ---------------------------------------------------------------------------


def test_hindi_template_has_one_slot_each_and_the_no_answer_rule():
    t = load_template("hi")
    assert t.count("{passages}") == 1 and t.count("{question}") == 1
    assert "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।" in t


def test_prompt_numbers_passages_in_rank_order_in_the_source_language():
    prompt = build_prompt("hi", "  योजना के लाभ कौन देता है? ", PASSAGES)
    assert prompt.index("[1] योजना के लाभ") < prompt.index("[2] हिमालय")
    assert "प्रश्न: योजना के लाभ कौन देता है?\n" in prompt
    assert "{passages}" not in prompt and "{question}" not in prompt


def test_braces_in_passages_are_not_template_fields():
    prompt = build_prompt("hi", "प्रश्न?", [rp(1, "सूत्र {x} और {question}")])
    assert "सूत्र {x} और {question}" in prompt


def test_prompt_guards():
    with pytest.raises(ValueError):
        build_prompt("hi", "प्रश्न?", [])
    with pytest.raises(FileNotFoundError):
        load_template("xx")
    assert format_passages([rp(1, "  क  ")]) == "[1] क"


# --- backends --------------------------------------------------------------------------


def test_clean_answer_drops_a_think_block():
    assert clean_answer("<think>\nसोच\n</think>\n\nउत्तर है।  ") == "उत्तर है।"
    assert clean_answer("उत्तर") == "उत्तर"


class _FakeOllama(http.server.BaseHTTPRequestHandler):
    bodies: list = []
    error: str | None = None  # set to make /api/chat answer 400 with this message

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        type(self).bodies.append((self.path, body))
        if type(self).error is not None:
            data = json.dumps({"error": type(self).error}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        reply = {
            "message": {"role": "assistant", "content": "राज्य सरकार।"},
            "prompt_eval_count": 42,
            "eval_count": 5,
            "done_reason": "stop",
        }
        data = json.dumps(reply, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    tags = [{"name": "qwen3:4b", "digest": "d" * 64}]

    def do_GET(self):  # noqa: N802
        type(self).bodies.append((self.path, None))
        data = json.dumps({"models": type(self).tags}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_ollama():
    _FakeOllama.bodies = []
    _FakeOllama.error = None
    _FakeOllama.tags = [{"name": "qwen3:4b", "digest": "d" * 64}]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", _FakeOllama.bodies
    server.shutdown()


def test_ollama_backend_sends_fixed_decoding_and_utf8(fake_ollama):
    url, bodies = fake_ollama
    decoding = load_generator_config("m0").decoding
    gen = OllamaBackend("qwen3:4b", url).generate("प्रश्न: योजना?", decoding)
    path, body = bodies[0]
    assert path == "/api/chat"  # .../v1 is stripped to the server root
    assert body["messages"] == [{"role": "user", "content": "प्रश्न: योजना?"}]  # Hindi intact
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "num_predict": 256,
        "num_ctx": 16384,
    }
    assert gen.text == "राज्य सरकार।" and gen.prompt_tokens == 42 and gen.completion_tokens == 5


def test_ollama_errors_carry_the_server_message(fake_ollama):
    """A real 3-passage Hindi prompt overflowed num_ctx 8192 and surfaced only as
    "HTTP Error 400: Bad Request"; the server's explanation must reach the user."""
    url, _ = fake_ollama
    _FakeOllama.error = "request (9913 tokens) exceeds the available context size (8192 tokens)"
    with pytest.raises(RuntimeError, match=r"HTTP 400: .*exceeds the available context size"):
        OllamaBackend("qwen3:4b", url).generate("प्रश्न", load_generator_config("m0").decoding)


# --- config and cache ------------------------------------------------------------------


def test_m0_config_is_pinned_and_fixed():
    cfg = load_generator_config("m0")
    assert cfg.model == "qwen3:4b-instruct-2507-q4_K_M" and len(cfg.ollama_digest) == 64
    assert cfg.hf_source == "Qwen/Qwen3-4B-Instruct-2507"
    assert len(cfg.hf_revision) == 40 and cfg.licence == "Apache-2.0"
    assert cfg.decoding["temperature"] == 0.0 and cfg.decoding["think"] is False
    assert cfg.record_info()["revision"] == cfg.ollama_digest


T56 = {  # D-051: the three generators, each pinned to the revision checked on the Hub
    "m0_hf": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554", None),
    "qwen25_7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "4bit"),
    "llama31_8b": (
        "meta-llama/Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
        "4bit",
    ),
}


@pytest.mark.parametrize("name", sorted(T56))
def test_t56_generators_are_pinned_and_share_one_decoding(name):
    model, revision, quantization = T56[name]
    c = load_generator_config(name)
    assert (c.backend, c.model, c.hf_revision, c.quantization) == (
        "hf_transformers",
        model,
        revision,
        quantization,
    )
    assert c.decoding == {"temperature": 0.0, "max_new_tokens": 256}  # same for all three
    assert c.context_passages == load_generator_config("m0").context_passages
    assert c.record_info()["revision"] == revision and c.licence


def test_t56_generators_never_share_a_cache_key():
    keys = {cache_key(load_generator_config(n).identity(), "prompt") for n in [*T56, "m0"]}
    assert len(keys) == len(T56) + 1


def cfg(**changes):
    base = dict(
        backend="mock",
        model="m",
        decoding={"temperature": 0.0, "max_new_tokens": 8},
        prompt_template="hi",
        context_passages=3,
        ollama_digest="d" * 64,
    )
    return GeneratorConfig(**{**base, **changes})


def test_generator_caches_and_resumes(tmp_path):
    backend = MockBackend(lambda p: f"उत्तर: {len(p)}")
    g = Generator(cfg(), backend, cache_dir=tmp_path)
    first, cached = g.generate("प्रश्न")
    assert not cached and first.text == "उत्तर: 6"
    again, cached = g.generate("प्रश्न")
    assert cached and again == first and len(backend.calls) == 1
    # a new process (new Generator) reads the same cache file
    fresh_backend = MockBackend()
    resumed, cached = Generator(cfg(), fresh_backend, cache_dir=tmp_path).generate("प्रश्न")
    assert cached and resumed.text == "उत्तर: 6" and fresh_backend.calls == []


@pytest.mark.parametrize(
    "change",
    [
        {"decoding": {"temperature": 0.7, "max_new_tokens": 8}},
        {"ollama_digest": "e" * 64},
        {"model": "n"},
    ],
)
def test_any_identity_change_misses_the_cache(tmp_path, change):
    backend = MockBackend()
    Generator(cfg(), backend, cache_dir=tmp_path).generate("प्रश्न")
    other = cfg(**change)
    Generator(other, backend, cache_dir=tmp_path).generate("प्रश्न")
    assert len(backend.calls) == 2


def test_torn_last_line_is_ignored(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = GenerationCache(path)
    cache.put("k1", {"generation": {"text": "क", "raw": "क"}})
    with path.open("a", encoding="utf-8") as f:
        f.write('{"key": "k2", "generation": {"te')  # crash mid-write
    reloaded = GenerationCache(path)
    assert len(reloaded) == 1 and reloaded.get("k1")["generation"]["text"] == "क"


def test_cache_key_depends_on_prompt_and_identity():
    ident = cfg().identity()
    assert cache_key(ident, "a") != cache_key(ident, "b")
    assert cache_key(ident, "a") != cache_key(cfg(model="x").identity(), "a")


# --- review fixes on #22 ---------------------------------------------------------------


def test_backend_refuses_a_tag_that_resolves_to_other_weights(fake_ollama):
    """A tag is mutable (qwen3:4b moved to the Thinking model); the digest is the pin."""
    url, bodies = fake_ollama
    decoding = load_generator_config("m0").decoding
    with pytest.raises(RuntimeError, match="resolves to digest"):
        OllamaBackend("qwen3:4b", url, expected_digest="e" * 64).generate("प्रश्न", decoding)
    assert [p for p, _ in bodies] == ["/api/tags"]  # nothing generated
    with pytest.raises(RuntimeError, match="None"):
        OllamaBackend("missing:tag", url, expected_digest="d" * 64).generate("प्रश्न", decoding)


def test_backend_verifies_once_then_generates(fake_ollama):
    url, bodies = fake_ollama
    decoding = load_generator_config("m0").decoding
    b = OllamaBackend("qwen3:4b", url, expected_digest="d" * 64)
    b.generate("एक", decoding)
    b.generate("दो", decoding)
    assert [p for p, _ in bodies] == ["/api/tags", "/api/chat", "/api/chat"]


def test_cache_survives_a_line_torn_mid_character(tmp_path):
    """Codex review on #22: a crash can cut a Hindi answer inside a UTF-8 sequence."""
    path = tmp_path / "c.jsonl"
    cache = GenerationCache(path)
    cache.put("k1", {"generation": {"text": "राज्य", "raw": "राज्य"}})
    torn = '{"key": "k2", "generation": {"text": "सरकार"}}'.encode()
    with path.open("ab") as f:
        f.write(torn[: torn.index("सरकार".encode()) + 2])  # stops inside a 3-byte character
    reloaded = GenerationCache(path)
    assert len(reloaded) == 1 and reloaded.get("k1")["generation"]["text"] == "राज्य"


def test_unverified_cache_entries_are_not_replayed_as_pinned_output(tmp_path):
    """Codex review on #23: an Ollama cache entry counts only if its weights were verified
    against the pinned digest when it was written."""
    pinned = cfg(backend="ollama")
    legacy = MockBackend(lambda p: "पुराना")  # e.g. written before the digest check
    Generator(pinned, legacy, cache_dir=tmp_path).generate("प्रश्न")

    verified = MockBackend(lambda p: "नया")
    verified.verified_digest = pinned.ollama_digest
    gen, cached = Generator(pinned, verified, cache_dir=tmp_path).generate("प्रश्न")
    assert not cached and gen.text == "नया" and len(verified.calls) == 1

    offline = MockBackend()  # a later replay: the verified entry is reused, no new call
    gen, cached = Generator(pinned, offline, cache_dir=tmp_path).generate("प्रश्न")
    assert cached and gen.text == "नया" and offline.calls == []


def test_request_timeout_comes_from_config_and_is_not_part_of_identity(monkeypatch):
    """A 3-passage Hindi prompt takes 10+ minutes on the laptop CPU (D-023)."""
    from dataclasses import replace

    from indichallu.generation.generate import make_backend

    cfg = load_generator_config("m0")
    assert cfg.request_timeout_s == 1800
    assert make_backend(cfg).timeout == 1800
    assert replace(cfg, request_timeout_s=5).identity() == cfg.identity()


# --- D-062: a larger answer budget for Malayalam ----------------------------------------


def test_for_language_changes_only_the_listed_language():
    base = cfg(max_new_tokens_by_lang={"ml": 512})
    ml = base.for_language("ml")
    assert ml.decoding["max_new_tokens"] == 512
    assert ml.decoding["temperature"] == base.decoding["temperature"]
    assert ml.record_info()["decoding"]["max_new_tokens"] == 512  # records say what was used
    assert base.for_language("hi") is base  # nothing else changes: same object, same cache key
    assert base.decoding["max_new_tokens"] != 512  # the original config is untouched


def test_the_budget_changes_the_cache_key_for_that_language_only():
    base = cfg(max_new_tokens_by_lang={"ml": 512})
    plain = cfg()
    assert cache_key(base.for_language("hi").identity(), "p") == cache_key(plain.identity(), "p")
    assert cache_key(base.for_language("ml").identity(), "p") != cache_key(plain.identity(), "p")


@pytest.mark.parametrize("bad", [0, -1, "512", 2.5, True])
def test_a_bad_language_budget_is_refused(tmp_path, monkeypatch, bad):
    import yaml

    import indichallu.generation.generate as gen

    raw = {
        "backend": "mock",
        "model": "m",
        "hf_revision": "r",
        "prompt_template": "hi",
        "context_passages": 1,
        "decoding": {"temperature": 0.0, "max_new_tokens": 8},
        "max_new_tokens_by_lang": {"ml": bad},
    }
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(gen, "GENERATION_CONFIGS", tmp_path)
    with pytest.raises(ValueError, match="max_new_tokens_by_lang"):
        load_generator_config("bad")


def test_the_t56_generators_give_malayalam_512_and_nobody_else_a_change():
    for name in ("m0_hf", "qwen25_7b", "llama31_8b"):
        base = load_generator_config(name)
        assert base.decoding["max_new_tokens"] == 256
        assert base.max_new_tokens_by_lang == {"ml": 512}
        assert base.for_language("ml").decoding["max_new_tokens"] == 512
        for lang in ("hi", "bn", "mr", "kn", "gu", "pa", "ta", "te"):
            assert base.for_language(lang).identity() == base.identity()
