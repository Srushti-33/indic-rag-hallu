"""scripts/generate_answers.py: records hold only the evidence the generator was shown."""

import functools
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from indichallu.data.schema import RetrievedPassage, Split, read_jsonl
from indichallu.generation.backends import MockBackend
from indichallu.generation.conditions import gold_slot
from indichallu.generation.generate import Generator
from indichallu.runs import start_run

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_answers.py"


def load_script():
    spec = importlib.util.spec_from_file_location("generate_answers", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_repo(path: Path) -> Path:
    """A one-commit git repo, so run provenance works however the tests are checked out."""
    path.mkdir()
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True)
    return path


def run_script(tmp_path, monkeypatch, argv, translator=None, backend=None, cache=None, gold=True):
    """generate_answers.py on five passages (the gold one ranked last, or absent when
    ``gold`` is false) with a mock backend; returns the run folder and the backend."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    mod = load_script()
    lang = argv[argv.index("--lang") + 1] if "--lang" in argv else "hi"
    passages = [SimpleNamespace(passage_id=f"{lang}-p{i}", text=f"अनुच्छेद {i}।") for i in range(1, 6)]
    passages[4].text = "अनुच्छेद 5। आयु २१ वर्ष है।"
    question = SimpleNamespace(
        qa_id=f"{lang}-q1",
        question="प्रश्न?",
        gold_passage_id=f"{lang}-p5",
        answerable=True,
        answer_text="२१ वर्ष",
    )
    hits = [
        RetrievedPassage(
            passage_id=p.passage_id,
            text=p.text,
            score=1 - i / 10,
            rank=i + 1,
            is_gold=gold and i == 4,
        )
        for i, p in enumerate(passages)
    ]
    backend = backend or MockBackend()
    texts = {p.passage_id: p.text for p in passages}

    released = []  # D-060: the embedder is freed before the generator loads

    def make_generator(cfg):
        assert released, "the generator loaded while the embedder still held the GPU"
        return Generator(cfg, backend, cache_dir=cache or tmp_path / "cache")

    class FakeRetriever:
        passages = texts

        @classmethod
        def build(cls, *a, **k):
            return cls()

        def retrieve(self, queries, k, gold_passage_ids):
            return [hits[:k]]

        def release(self):
            released.append(True)

    by_id = {p.passage_id: p for p in passages}
    ds = SimpleNamespace(passages=passages, questions=[question], passage=by_id.__getitem__)
    patches = {
        "load_pinned_dataset": lambda: SimpleNamespace(repo="r", revision="v"),
        "verified_local_path": lambda d, lang: None,
        "load_indicqa": lambda path, lang: ds,
        "split_dataset": lambda ds: SimpleNamespace(of_passage=lambda pid: Split.TEST),
        "load_embedder_config": lambda name: SimpleNamespace(model_id="m", revision="r"),
        "Embedder": lambda cfg, cache_dir: None,
        "Retriever": FakeRetriever,
        "Generator": make_generator,
        "start_run": functools.partial(
            start_run, results_root=tmp_path / "runs", repo=tiny_repo(tmp_path / "repo")
        ),
    }
    if translator is not None:

        def make_translator(name, seed, run):
            run.add_model("translator", "it2", revision="rev")
            return translator

        patches["make_translator"] = make_translator
    for name, value in patches.items():
        monkeypatch.setattr(mod, name, value)
    assert mod.main(argv) == 0
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir, backend


def jsonl(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def test_unshown_passages_stay_out_of_the_evidence(tmp_path, monkeypatch):
    run_dir, backend = run_script(tmp_path, monkeypatch, ["--embedder", "x", "--k", "5"])
    (record,) = read_jsonl(run_dir / "records.jsonl")
    assert [p.passage_id for p in record.retrieved] == ["hi-p1", "hi-p2", "hi-p3"]
    assert record.condition == "natural"
    (prompt, _) = backend.calls[0]
    assert "अनुच्छेद 3" in prompt and "अनुच्छेद 4" not in prompt
    (row,) = jsonl(run_dir / "retrieval.jsonl")
    assert row["gold_rank"] == 5 and len(row["hits"]) == 5 and "text" not in row["hits"][0]
    (timing,) = jsonl(run_dir / "generations.jsonl")
    assert timing["id"] == "hi-q1" and timing["cached"] is False
    summary = json.loads((run_dir / "summary.json").read_text())
    assert (summary["questions"], summary["generated"], summary["empty_answers"]) == (1, 1, 0)
    (cond,) = jsonl(run_dir / "conditions.jsonl")
    assert cond["gold_slot"] is None and cond["answer_in_evidence"] is False
    assert summary["answer_in_evidence"] == {"shown": 0, "checked": 1}


@pytest.mark.parametrize(
    "condition, shown",
    [
        ("gold_only", ["hi-p5"]),
        ("distractors_only", ["hi-p1", "hi-p2", "hi-p3"]),
        ("gold_distractors", None),  # the gold slot is drawn from (seed, question)
    ],
)
def test_c4_conditions_change_only_the_evidence(tmp_path, monkeypatch, condition, shown):
    argv = ["--embedder", "x", "--k", "3", "--condition", condition]
    run_dir, backend = run_script(tmp_path, monkeypatch, argv)
    (record,) = read_jsonl(run_dir / "records.jsonl")
    (cond,) = jsonl(run_dir / "conditions.jsonl")
    ids = [p.passage_id for p in record.retrieved]
    if shown is None:
        slot = gold_slot(13, "hi-q1", 3)
        shown = ["hi-p1", "hi-p2"]
        shown.insert(slot, "hi-p5")
        assert cond["gold_slot"] == slot + 1
    assert ids == shown and record.condition == condition
    assert [p.rank for p in record.retrieved] == list(range(1, len(ids) + 1))  # prompt order
    gold = [p for p in record.retrieved if p.is_gold]
    # the gold passage keeps its own score though it ranked 5th, below --k 3
    assert all(p.score == 0.6 for p in gold) and cond["gold_rank"] == 5
    assert cond["answer_in_evidence"] is bool(gold)
    (row,) = jsonl(run_dir / "retrieval.jsonl")
    assert len(row["hits"]) == 3 and row["gold_rank"] is None  # still the top --k only


def test_gold_english_shows_the_translated_gold_passage(tmp_path, monkeypatch):
    class FakeTranslator:
        def __init__(self):
            self.calls = []

        def translate(self, texts, src, tgt="en"):
            self.calls.append((list(texts), src, tgt))
            return [f"EN{i}" for i in range(len(texts))]

        def capped(self, texts, src, tgt="en"):
            return [i == 1 for i in range(len(texts))]

    tr = FakeTranslator()
    argv = ["--embedder", "x", "--k", "3", "--condition", "gold_english"]
    run_dir, backend = run_script(tmp_path, monkeypatch, argv, translator=tr)
    (record,) = read_jsonl(run_dir / "records.jsonl")
    (passage,) = record.retrieved
    assert (passage.passage_id, passage.text, passage.is_gold) == ("hi-p5", "EN0 EN1", True)
    assert tr.calls == [(["अनुच्छेद 5।", "आयु २१ वर्ष है।"], "hi", "en")]  # sentence by sentence
    (cond,) = jsonl(run_dir / "conditions.jsonl")
    assert cond["translation"] == {"sentences": 2, "capped": 1}
    assert cond["answer_in_evidence"] is None  # an Indic answer string can't occur in English
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["answer_in_evidence"] == {"shown": 0, "checked": 0}  # not "never shown"
    assert "EN0 EN1" in backend.calls[0][0] and "प्रश्न?" in backend.calls[0][0]
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    assert meta["models"]["translator"]["revision"] == "rev"


def test_conditions_never_share_a_cached_answer(tmp_path, monkeypatch):
    """The cache key is the whole prompt, so the same question under another condition is
    generated afresh (Claude review on #104). The HF config: an Ollama cache entry is only
    replayed with a verified weight digest, which the mock backend has none of."""
    backend, cache = MockBackend(), tmp_path / "shared-cache"
    for i, condition in enumerate(("natural", "gold_only", "gold_only")):
        argv = ["--embedder", "x", "--k", "3", "--generator", "m0_hf", "--condition", condition]
        run_dir, _ = run_script(tmp_path / str(i), monkeypatch, argv, backend=backend, cache=cache)
        (timing,) = jsonl(run_dir / "generations.jsonl")
        assert timing["cached"] is (i == 2)  # only the repeat of gold_only is cached
    assert len(backend.calls) == 2 and backend.calls[0][0] != backend.calls[1][0]


def test_a_question_without_its_gold_passage_stops_before_any_generation(tmp_path, monkeypatch):
    backend = MockBackend()
    argv = ["--embedder", "x", "--k", "3", "--condition", "gold_only"]
    with pytest.raises(ValueError, match="no gold passage"):
        run_script(tmp_path, monkeypatch, argv, backend=backend, gold=False)
    assert backend.calls == []


def test_the_cut_off_reason_is_read_from_every_backend():
    mod = load_script()
    for extra in ({"finish_reason": "length"}, {"done_reason": "length"}):
        gen = SimpleNamespace(seconds=1.0, prompt_tokens=5, completion_tokens=256, extra=extra)
        assert mod.timing_row("q", gen, False)["finish_reason"] == "length"


def test_the_summary_counts_only_fresh_answers_for_speed():
    mod = load_script()
    rows = [
        {
            "id": "a",
            "cached": False,
            "seconds": 10.0,
            "prompt_tokens": 9000,
            "completion_tokens": 40,
            "finish_reason": "stop",
        },
        {
            "id": "b",
            "cached": False,
            "seconds": 30.0,
            "prompt_tokens": 11000,
            "completion_tokens": 256,
            "finish_reason": "length",
        },
        {
            "id": "c",
            "cached": True,
            "seconds": 0.0,
            "prompt_tokens": 9500,
            "completion_tokens": 30,
            "finish_reason": "stop",
        },
    ]
    s = mod.summarise(rows, ["उत्तर", " ", "उत्तर"])
    assert s["answers_without_letters"] == 0
    assert mod.summarise([], ["!!!!", "....", "६,०००", "उत्तर", ""])["answers_without_letters"] == 3
    assert (s["questions"], s["cached"], s["generated"]) == (3, 1, 2)
    assert (s["seconds_total"], s["seconds_mean"], s["seconds_max"]) == (40.0, 20.0, 30.0)
    assert (s["prompt_tokens_mean"], s["prompt_tokens_max"]) == (10000.0, 11000)
    assert s["cut_at_max_new_tokens"] == 1 and s["empty_answers"] == 1
    assert mod.summarise([], [])["seconds_mean"] is None


def test_sample_sizes_must_be_non_negative():
    mod = load_script()
    ids = [f"hi-{i}" for i in range(5)]
    assert len(mod.sample_ids(ids, 2, 13)) == 2 and len(mod.sample_ids(ids, None, 13)) == 5
    with pytest.raises(ValueError):
        mod.sample_ids(ids, -1, 13)
    for bad in ("-1", "0"):
        with pytest.raises(SystemExit):
            mod.main(["--sample", bad])


@pytest.mark.parametrize("lang, tokens", [("ml", 512), ("hi", 256)])
def test_malayalam_gets_the_larger_answer_budget_and_records_it(
    tmp_path, monkeypatch, lang, tokens
):
    """D-062: the budget in the config for that language is what the run uses and records."""
    argv = ["--embedder", "x", "--k", "5", "--generator", "m0_hf", "--lang", lang]
    run_dir, _ = run_script(tmp_path, monkeypatch, argv)
    (record,) = read_jsonl(run_dir / "records.jsonl")
    assert record.generator.decoding.max_new_tokens == tokens
