"""T60 / D-036: baseline B5 (translate-test) with stand-in translator, detector and aligner."""

import numpy as np

from indichallu.data.schema import Record
from indichallu.detection.baselines.lettuce import TokenProb
from indichallu.detection.baselines.translate_test import (
    B5Stats,
    b5_detect,
    qa_prompt,
    source_texts,
)
from indichallu.detection.detector import load_detection_config
from indichallu.eval.detection import response_prediction
from indichallu.eval.spans import predicted_spans

PASSAGE = "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं। यह 2010 में शुरू हुई।"
ANSWER = "योजना राज्य सरकार चलाती है। आवेदक की आयु 21 वर्ष है।"
EN = {
    "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।": (
        "The scheme's benefits are given by the state government."
    ),
    "यह 2010 में शुरू हुई।": "It started in 2010.",
    "आयु कितनी?": "What age?",
    "योजना राज्य सरकार चलाती है।": "The state government runs the scheme.",
    "आवेदक की आयु 21 वर्ष है।": "The applicant's age is 21 years.",
}


class DictTranslator:
    def __init__(self):
        self.calls = []

    def translate(self, texts, src, tgt="en"):
        self.calls.append((list(texts), src, tgt))
        return [EN[t] for t in texts]


class FlagWords:
    """English detector stand-in: flags the given English words of the answer."""

    def __init__(self, *flag):
        self.flag = flag
        self.seen = None

    def answer_tokens(self, context, question, answer):
        self.seen = (context, question, answer)
        out, pos = [], 0
        for w in answer.split(" "):
            s = answer.index(w, pos)
            out.append(TokenProb(s, s + len(w), 0.9 if w.strip(".,") in self.flag else 0.1))
            pos = s + len(w)
        return out


class Lexicon:
    """Toy aligner embedder: a word's vector is the one-hot of its meaning group."""

    GROUPS = [
        ("आवेदक", "applicant's"),
        ("आयु", "age"),
        ("21", "21"),
        ("वर्ष", "years"),
        ("योजना", "scheme"),
        ("सरकार", "government"),
    ]

    def __init__(self, groups=GROUPS):
        self.index = {w: i for i, g in enumerate(groups) for w in g}

    def embed(self, ws):
        out = np.zeros((len(ws), len(self.index)))
        for r, w in enumerate(ws):
            if w in self.index:
                out[r, self.index[w]] = 1.0
        return out


def record():
    return Record.model_validate(
        {
            "id": "hi-q000001-h",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "आयु कितनी?",
            "retrieved": [
                {"passage_id": "hi-p0", "text": PASSAGE, "score": 0.9, "rank": 1, "is_gold": True}
            ],
            "answer": ANSWER,
            "claims": [],
            "labels": {
                "response": "hallucinated",
                "spans": [
                    {
                        "start": ANSWER.index("21"),
                        "end": ANSWER.index("21") + 2,
                        "type": "NUMERICAL",
                    }
                ],
            },
        }
    )


def test_flagged_english_words_project_to_their_source_words():
    det, stats = FlagWords("21", "years"), B5Stats()
    out = b5_detect(record(), DictTranslator(), det, Lexicon(), stats=stats)
    s = ANSWER.index("21")
    assert [(c.start, c.end) for c in out.claims] == [(s, ANSWER.index("वर्ष") + len("वर्ष"))]
    assert out.claims[0].text == "21 वर्ष" and out.response_score == 0.9
    assert response_prediction(out) == (True, 0.9)
    assert predicted_spans(out) == [(c.start, c.end) for c in out.claims]
    assert stats.as_dict() == {
        "answer_sentences": 2,
        "flagged_sentences": 1,
        "fallback_sentences": 0,
        "flagged_words": 2,
        "aligned_flagged_words": 2,
    }
    context, question, answer = det.seen
    assert (
        question == ""
        and answer == EN[ANSWER[: ANSWER.index("।") + 1]] + " " + EN["आवेदक की आयु 21 वर्ष है।"]
    )
    assert (
        "passage 1: The scheme's benefits are given by the state government. It started in 2010."
        in context
    )
    assert context.startswith("Briefly answer the following question:\nWhat age?\n")


def test_unaligned_flags_fall_back_to_the_whole_sentence():
    stats = B5Stats()
    out = b5_detect(record(), DictTranslator(), FlagWords("is"), Lexicon(), stats=stats)
    s = ANSWER.index("आवेदक")
    assert [(c.start, c.end) for c in out.claims] == [(s, len(ANSWER))]
    assert stats.fallback_sentences == 1 and stats.aligned_flagged_words == 0


def test_nothing_flagged_is_a_faithful_prediction():
    out = b5_detect(record(), DictTranslator(), FlagWords(), Lexicon())
    assert out.claims == [] and response_prediction(out) == (False, 0.1)


def test_source_texts_cover_every_translated_piece():
    texts = source_texts(record())
    assert texts == [
        "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।",
        "यह 2010 में शुरू हुई।",
        "आयु कितनी?",
        "योजना राज्य सरकार चलाती है।",
        "आवेदक की आयु 21 वर्ष है।",
    ]
    assert set(texts) <= set(EN)  # b5_detect asks for nothing else


def test_qa_prompt_is_lettucedetects_template():
    got = qa_prompt(["A.", "B."], "Q?")
    assert got == (
        "Briefly answer the following question:\nQ?\n"
        "Bear in mind that your response should be strictly based on the following 2 passages:\n"
        "passage 1: A.\npassage 2: B.\n"
        "In case the passages do not contain the necessary information to answer the question, "
        'please reply with: "Unable to answer based on given passages."\noutput:'
    )


def test_b5_config_is_pinned():
    cfg = load_detection_config("b5_translate")["b5"]
    assert cfg["translator"]["model_id"] == "ai4bharat/indictrans2-indic-en-1B"
    assert cfg["translator"]["revision"] == "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a"
    assert cfg["detector"]["model_id"] == "KRLabsOrg/lettucedect-base-modernbert-en-v1"
    assert cfg["detector"]["revision"] == "bbd77832f52f9bd87546a3924c032467921f5c34"
    assert cfg["aligner"]["revision"] == "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
    assert cfg["detector"]["threshold"] == 0.5 and cfg["aligner"]["layer"] == 8
