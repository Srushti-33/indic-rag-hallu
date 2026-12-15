"""T37: the README results block is generated only from results/m0/pilot.json."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def summary():
    def det(f1):
        span = {"span_f1": f1, "token_iou": 0.5, "exact_f1": None}
        by_type = {t: {"span_f1": None} for t in ("ENTITY", "LOCATION")}
        by_type.update({"NUMERICAL": {"span_f1": 0.9}, "TEMPORAL": {"span_f1": 0.7}})
        return {
            "thresholds": {"entail": 0.4, "contradict": 0.85},
            "response": {
                "pooled": {
                    "f1": f1,
                    "precision": 0.9,
                    "recall": 0.1,
                    "balanced_accuracy": 0.75,
                    "auroc": 0.8,
                    "positives": 6,
                    "n": 12,
                }
            },
            "spans": {"pooled": span},
            "spans_by_type": by_type,
        }

    retrieval = {
        k: 0.5 for k in ("recall@1", "recall@3", "recall@5", "recall@10", "ndcg@10", "mrr")
    }
    return {
        "label": "pilot — synthetic Hindi data only",
        "run_id": "20261120-000000-m0-pilot-deadbeef",
        "git_commit": "0123456789abcdef",
        "embedder": {"name": "me5-small", "model_id": "intfloat/multilingual-e5-small"},
        "nli": {"model_id": "org/nli", "device": "cuda"},
        "pilot_records": {"val": 10, "test": 12},
        "pilot_set": {"used (val)": 5, "used (test)": 6, "injected NUMERICAL": 7},
        "retrieval_test": {"pooled": {**retrieval, "n_queries": 300}},
        "detection_test": {"ours": det(0.8), "b1_sentence_nli": det(0.6)},
    }


def test_render_uses_only_summary_values_and_labels_the_pilot():
    md = mt.render(summary())
    assert "pilot — synthetic Hindi data only" in md and "0123456" in md
    assert "| `me5-small` | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |" in md
    row = (
        "Ours (decompose → align → aggregate) | 0.900 | 0.100 | 0.800 | 0.750 | 0.800 | 0.800 "
        "| 0.500 | — |"
    )
    assert row + " 0.40 / 0.85 |" in md
    assert "| NUMERICAL | 0.900 | 0.900 |" in md and "| ENTITY | — | — |" in md
    assert "(device: cuda)" in md
    # 6 of 12 hallucinated: flagging everything gives P = 0.5, R = 1, F1 = 2/3
    assert "gives response F1 0.667 on this test set (6 of 12 records hallucinated)" in md


def test_replace_block_and_check(tmp_path, monkeypatch):
    doc = f"x\n{mt.BEGIN}\nold\n{mt.END}\ny\n"
    out = mt.replace_block(doc, "new\n")
    assert out == f"x\n{mt.BEGIN}\nnew\n{mt.END}\ny\n"
    with pytest.raises(ValueError):
        mt.replace_block("no markers", "x")
    s, r, card = tmp_path / "s.json", tmp_path / "R.md", tmp_path / "card.md"
    s.write_text(json.dumps(summary()), "utf-8")
    r.write_text(doc, "utf-8")
    card.write_text(mt.PILOT_BEGIN + "\n" + mt.PILOT_END + "\n", "utf-8")
    monkeypatch.setattr(mt, "SUMMARY", s)
    monkeypatch.setattr(mt, "README", r)
    monkeypatch.setattr(mt, "DATASET_CARD", card)
    monkeypatch.setattr(mt, "M1_VAL", tmp_path / "no-m1.json")  # M0-only document
    monkeypatch.setattr(mt, "M1_ENTITY", tmp_path / "no-entity.json")
    monkeypatch.setattr(mt, "RETRIEVAL_VAL", tmp_path / "no-retrieval.json")
    monkeypatch.setattr(mt, "RAGTRUTH", tmp_path / "no-ragtruth.json")
    assert mt.main(["--check"]) == 1  # stale
    assert mt.main([]) == 0
    assert mt.main(["--check"]) == 0


def test_committed_readme_matches_committed_summary():
    """CI-safe: if a summary is committed, the README block must be exactly its rendering."""
    if not mt.SUMMARY.exists():
        pytest.skip("no M0 summary committed yet")
    assert mt.main(["--check"]) == 0


def test_pilot_set_block_lists_every_count():
    md = mt.render_pilot_set(summary())
    assert "**10 val / 12 test**" in md and "| injected NUMERICAL | 7 |" in md


def m1_summary():
    def system(f1):
        cv = {
            "response": {
                "pooled": {
                    "f1": f1,
                    "precision": 0.8,
                    "recall": 0.9,
                    "balanced_accuracy": 0.7,
                    "auroc": 0.75,
                }
            },
            "spans": {"pooled": {"span_f1": 0.4, "token_iou": 0.3, "exact_f1": 0.2}},
            "spans_by_type": {"NUMERICAL": {"span_f1": 0.5}, "TEMPORAL": {"span_f1": None}},
        }
        return {"cross_validated": {**cv, "k": 5}, "in_sample": cv}

    return {
        "run_id": "r-m1",
        "git_commit": "abcdef1234",
        "label": "val — synthetic",
        "embedder": {"name": "me5-small", "model_id": "e5"},
        "nli": {"model_id": "nli", "device": "cuda"},
        "typed": {"verifiers": ["numeric", "temporal"], "scope": "all"},
        "pilot_records": 10,
        "retrieval_val": {"pooled": {"n_queries": 20, "recall@1": 0.5, "mrr": 0.6}},
        "flag_everything": {"pooled": {"f1": 0.667, "positives": 5, "n": 10}},
        "detection_val": {"ours_c2": system(0.9), "ours": system(0.6)},
    }


def test_m1_block_comes_from_the_val_summary_and_the_scope_ablation():
    scope = {
        "run_id": "r-scope",
        "source_run": "r-m1",
        "chosen": "all",
        "scopes": {
            s: {
                "cross_validated": {
                    "response": {"pooled": {"f1": f1}},
                    "spans": {"pooled": {"span_f1": None}},
                },
                "faithful_with_typed_mismatch": n,
            }
            for s, f1, n in (("all", 0.93, 0), ("passage", 0.85, 26), ("window", 0.81, 36))
        },
    }
    block = mt.render_m1(m1_summary(), scope)
    assert "run `r-m1`, commit `abcdef1`" in block and "run `r-scope`" in block
    assert "against `all` evidence" in block and "Val pilot set: 10 records" in block
    assert (
        "| Ours + C2 (claims → NLI + typed number/date checks) | 0.800 | 0.900 | 0.900 |" in block
    )
    assert "B1 sentence-level NLI" not in block  # only systems present in the summary
    assert "response F1 0.667 (5 of 10 records hallucinated)" in block
    assert "| TEMPORAL | — | — |" in block and "| Recall@3" in block and "| — |" in block
    rows = [ln for ln in block.splitlines() if ln.startswith("| `")]
    assert [r.split("`")[1] for r in rows if r.split("`")[1] in ("window", "passage", "all")] == [
        "window",
        "passage",
        "all",
    ]
    assert "**`all`**" in block
    assert "Typed-check scope" not in mt.render_m1(m1_summary(), None)


def test_m1_retrieval_description_handles_new_and_legacy_summaries():
    # New summary: report answerable questions and excluded unanswerable questions.
    new_summary = m1_summary()
    new_summary["retrieval_val"]["all_questions"] = {}
    new_summary["retrieval_val"]["pooled"]["n_excluded"] = 6

    new_block = mt.render_m1(new_summary, None)

    assert "answerable val questions, n = 20" in new_block
    assert "6 unanswerable excluded" in new_block

    # Old summary: preserve the original wording.
    old_summary = m1_summary()
    old_block = mt.render_m1(old_summary, None)

    assert "val questions, n = 20" in old_block
    assert "answerable val questions" not in old_block
    assert "unanswerable excluded" not in old_block


def test_m1_headings_name_both_protocols():
    """Codex on #45: B2 is zero-shot, so the headings must not claim 5-fold CV for every row."""
    s = m1_summary()
    zero_shot = s["detection_val"]["ours"]["cross_validated"]
    s["detection_val"]["b2_lettucedetect"] = {"zero_shot": zero_shot}
    block = mt.render_m1(s, None)
    assert "| Detection (val; 5-fold CV unless zero-shot) |" in block
    assert "| Span F1 by error type (val; 5-fold CV unless zero-shot) |" in block
    assert "B2 LettuceDetect v2 mmBERT (zero-shot)" in block


def test_m1_entity_block_names_the_entity_pilot_and_the_name_check():
    s = m1_summary()
    s["run_id"], s["label"] = "r-ent", "val — synthetic Hindi entity/location errors"
    s["typed"] = {"verifiers": ["numeric", "temporal", "entity"], "scope": "all"}
    s["pilot_set"] = {"injected ENTITY": 3, "injected LOCATION": 2, "used (val)": 5}
    s["detection_val"]["ours_c2"]["cross_validated"]["spans_by_type"] = {
        "ENTITY": {"span_f1": 0.95},
        "LOCATION": {"span_f1": 0.9},
    }
    block = mt.render_m1_entity(s)
    assert "`results/m1/val_hi_entity.json` (run `r-ent`, commit `abcdef1`)" in block
    assert "(injected: ENTITY 3, LOCATION 2)" in block
    assert "numeric, temporal, entity against `all` evidence" in block
    assert "| Ours + C2 (claims → NLI + typed number/date/name checks) | 0.800 |" in block
    assert "| ENTITY | 0.950 | — |" in block and "| LOCATION | 0.900 | — |" in block
    assert "NUMERICAL" not in block  # only the types this pilot injects
    assert "Retrieval" not in block  # retrieval is the same run as the main M1 block


def test_guard_results_carry_their_limits_and_others_do_not():
    det = {
        "cross_validated": {
            "response": {"pooled": {}},
            "spans": {"pooled": {}},
            "spans_by_type": {},
        }
    }
    with_guard = mt._detection_tables({"detection_val": {"ours_c2": det, "ours_c2_guard": det}}, ())
    without = mt._detection_tables({"detection_val": {"ours_c2": det}}, ())
    assert mt.GUARD_NOTE in with_guard and mt.GUARD_NOTE not in without
    assert "romanisation" in mt.GUARD_NOTE and "copied" in mt.GUARD_NOTE


def test_offtopic_table_reports_flagged_share_and_guard_thresholds():
    def system(flagged, share, folds=()):
        return {
            "cross_validated": {
                "response": {"pooled": {}},
                "spans": {"pooled": {}},
                "spans_by_type": {},
                "folds": list(folds),
                "pooled": {"flagged": flagged, "n": 4, "share": share},
            }
        }

    folds = [{"thresholds": {"overlap": t}} for t in (0.55, 0.45, 0.5)]
    val = {
        "detection_val": {"ours_c2": system(3, 0.75), "ours_c2_guard": system(4, 1.0, folds)},
        "offtopic": {
            "set": {"records": 4},
            "systems": {"ours_c2": system(3, 0.75), "ours_c2_guard": system(4, 1.0)},
        },
        "guard": {"idf": {"passages": 9, "split": "train"}, "overlap_in_sample": 0.5},
    }
    text = "\n".join(mt._detection_tables(val, ()))
    assert "each of the 4 val answers" in text
    assert "| Ours + C2 (claims → NLI + typed number/date checks) | 3 / 4 | 0.750 |" in text
    assert f"| {mt.M1_SYSTEMS['ours_c2_guard']} | 4 / 4 | 1.000 |" in text
    assert "IDF from 9 train passages): 0.50 on all of val; 0.45–0.55 across the CV" in text
    del val["offtopic"]
    assert "Off-topic" not in "\n".join(mt._detection_tables(val, ()))


def test_cv_headings_read_the_fold_count_from_the_results():
    """CodeRabbit on #60: "5-fold" must come from results, not be typed."""
    s = m1_summary()
    for system in s["detection_val"].values():
        system["cross_validated"]["k"] = 3
    block = mt.render_m1(s, None)
    assert "| Detection (val; 3-fold CV unless zero-shot) |" in block
    assert "Thresholds: grouped 3-fold CV on val" in block and "5-fold" not in block
    del next(iter(s["detection_val"].values()))["cross_validated"]["k"]
    assert "| Detection (val; CV unless zero-shot) |" in mt.render_m1(s, None)


def retrieval_summary():
    def metrics(r3, mrr, **counts):
        return {
            "recall@1": r3 / 2,
            "recall@3": r3,
            "recall@10": 1.0,
            "ndcg@3": r3,
            "mrr": mrr,
            **counts,
        }

    def embedder(model_id, hi, ta):
        per = {
            "hi": metrics(*hi, n_queries=10, n_excluded=4),
            "ta": metrics(*ta, n_queries=20, n_excluded=2),
        }
        macro = metrics((hi[0] + ta[0]) / 2, (hi[1] + ta[1]) / 2)
        worst = min(per, key=lambda lg: per[lg]["recall@3"])
        return {
            "model_id": model_id,
            "per_language": per,
            "pooled": metrics(0.7, 0.6, n_queries=30, n_excluded=6),
            "macro": macro,
            "worst": {"recall@3": {"lang": worst, "value": per[worst]["recall@3"]}},
            "all_questions": {"macro": metrics(0.5, 0.4)},
        }

    return {
        "label": "val — answerable IndicQA questions, retrieval only (T55)",
        "run_id": "20261214-000000-t55-retrieval-deadbeef",
        "git_commit": "0123456789abcdef",
        "split": "val",
        "k": 10,
        "languages": ["hi", "ta"],
        "rule": "D-040: highest macro Recall@3 over languages",
        "chosen": "bge-m3",
        "embedders": {
            "bge-m3": embedder("BAAI/bge-m3", (0.8, 0.7), (0.6, 0.5)),
            "me5-large": embedder("intfloat/multilingual-e5-large", (0.6, 0.5), (0.4, 0.3)),
        },
    }


def test_retrieval_block_names_the_rule_the_choice_and_every_language():
    """T55 / D-040: every embedder, per language, pooled and macro; the choice and its rule
    are read from the results file, never typed."""
    md = mt.render_retrieval(retrieval_summary())
    assert "run `20261214-000000-t55-retrieval-deadbeef`, commit `0123456`" in md
    assert "D-040: highest macro Recall@3 over languages. Chosen: **`bge-m3`**" in md
    assert "| `bge-m3` (`BAAI/bge-m3`) **chosen** | 0.350 | 0.700 | 1.000 | 0.700 | 0.600 |" in md
    assert "| 0.600 (ta) | 0.700 | 0.500 |" in md  # worst language, pooled, all questions
    assert "| `me5-large` (`intfloat/multilingual-e5-large`) | " in md
    assert "| Hindi (`hi`) | 10 | 4 | 0.800 | 0.600 | 0.700 | 0.500 |" in md
    assert "| Tamil (`ta`) | 20 | 2 | 0.600 | 0.400 | 0.500 | 0.300 |" in md
    assert "| **Pooled** | 30 | 6 | 0.700 | 0.700 | 0.600 | 0.600 |" in md
    assert "| **Macro** (mean over languages) | — | — | 0.700 | 0.500 | 0.600 | 0.400 |" in md


def ragtruth_summary():
    lang = {
        "run_id": "20261215-000000-t61-translate-deadbeef",
        "git_commit": "0123456789abcdef",
        "selected": 10,
        "skipped: response contains the markers": 4,
        "dropped: markers broken": 2,
        "dropped: ambiguous relation": 1,
        "kept (train, faithful)": 3,
        "kept (train, hallucinated)": 2,
        "kept (val, faithful)": 1,
        "kept (val, hallucinated)": 1,
        "seconds": 7200.0,
        "by_spans": {
            "0": {"kept": 4, "selected": 4},
            "1": {"kept": 2, "selected": 3},
            "2": {"kept": 1, "selected": 2},
            "3+": {"kept": 0, "selected": 1},
        },
        "prevalence": {
            "train": {
                "available": {"hallucinated": 30, "responses": 100},
                "selected": {"hallucinated": 5, "responses": 10},
            },
            "test": {
                "available": {"hallucinated": 2, "responses": 10},
                "selected": {"hallucinated": 2, "responses": 5},
            },
        },
    }
    return {"label": "translated RAGTruth", "per_language": {"mr": lang, "hi": dict(lang)}}


def test_ragtruth_block_reports_drops_span_bias_and_prevalence_per_language():
    """T61 / D-047: the dataset card's translated-RAGTruth tables come from the run summary,
    with the multi-span and prevalence biases the decision says the card must state."""
    md = mt.render_ragtruth(ragtruth_summary())
    assert "(runs `20261215-000000-t61-translate-deadbeef` (commit `0123456`))" in md
    row = "| Hindi (`hi`) | 4 | 10 | 7 | 3 (1 ambiguous relation, 2 markers broken) "
    assert row + "| 3 / 2 / 0 | 1 / 1 / 0 | 2.00 |" in md
    assert "| Hindi (`hi`) | 4/4 (100.0%) | 2/3 (66.7%) | 1/2 (50.0%) | 0/1 (0.0%) |" in md
    assert "| Hindi (`hi`) | 30/100 (30.0%) | 5/10 (50.0%) | 2/10 (20.0%) | 2/5 (40.0%) |" in md
    assert md.index("Hindi") < md.index("Marathi")  # configs/languages.yaml order, not file order


def test_ragtruth_block_refuses_counts_that_do_not_add_up():
    """A dropped reason the renderer did not count (renamed, or new) must fail loudly, not
    show as 0 (Claude on #101)."""
    bad = ragtruth_summary()
    bad["per_language"]["hi"] = {**bad["per_language"]["hi"], "selected": 11}
    with pytest.raises(ValueError, match="hi: kept 7 \\+ dropped 3 != selected 11"):
        mt.render_ragtruth(bad)
