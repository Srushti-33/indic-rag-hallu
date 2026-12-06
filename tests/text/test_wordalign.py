"""D-036: SimAlign-style word alignment used to project B5's spans back to the source."""

import numpy as np
import pytest

from indichallu.text.wordalign import HFWordEmbedder, align, mean_by_word, mutual_argmax, words


def test_words_keep_original_offsets_and_drop_punctuation():
    text = "आयु 21 वर्ष, होनी चाहिए।"
    got = words(text)
    assert [w.text for w in got] == ["आयु", "21", "वर्ष", "होनी", "चाहिए"]
    assert all(text[w.start : w.end] == w.text for w in got)
    assert [w.text for w in words(text, 4, 11)] == ["21", "वर्ष"]


def test_mutual_argmax_keeps_only_pairs_that_choose_each_other():
    a = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    # a0 and a1 both prefer b0; b0 prefers a0, so a1 stays unaligned
    assert mutual_argmax(a, b) == {(0, 0), (2, 1)}
    assert mutual_argmax(a[:0], b) == set()


def test_a_zero_vector_aligns_with_nothing():
    a = np.array([[0.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert mutual_argmax(a, b) == {(1, 1)}


class Lexicon:
    """Toy embedder: words with the same meaning share a one-hot vector."""

    def __init__(self, groups):
        self.index = {w: i for i, g in enumerate(groups) for w in g}
        self.dim = len(groups)

    def embed(self, ws):
        out = np.zeros((len(ws), self.dim))
        for r, w in enumerate(ws):
            if w in self.index:
                out[r, self.index[w]] = 1.0
        return out


def test_align_uses_the_embedder():
    lex = Lexicon([("आयु", "age"), ("21", "twenty-one"), ("वर्ष", "years")])
    assert align(["आयु", "21", "वर्ष"], ["age", "years", "twenty-one"], lex) == {
        (0, 0),
        (1, 2),
        (2, 1),
    }
    assert align([], ["age"], lex) == set()


def test_mean_by_word_averages_subwords_and_zeros_truncated_words():
    hidden = np.array([[9.0, 9.0], [1.0, 3.0], [3.0, 5.0], [4.0, 4.0], [9.0, 9.0]])
    got = mean_by_word(hidden, [None, 0, 0, 1, None], n_words=3)
    assert got.tolist() == [[2.0, 4.0], [4.0, 4.0], [0.0, 0.0]]


class FakeEnc(dict):
    def __init__(self, ids, **kw):
        super().__init__(**kw)
        self._ids = ids

    def word_ids(self, i):
        return self._ids


def test_hf_word_embedder_reads_the_chosen_layer():
    torch = pytest.importorskip("torch")

    class Tok:
        def __call__(self, ws, **kw):
            assert kw["is_split_into_words"] is True
            ids = [None] + [i for i, _ in enumerate(ws)] + [None]
            return FakeEnc(ids, input_ids=torch.zeros((1, len(ids)), dtype=torch.long))

    class Out:
        def __init__(self, n):
            self.hidden_states = [torch.full((1, n, 2), float(k)) for k in range(13)]

    class Model:
        def __call__(self, **kw):
            assert kw["output_hidden_states"] is True
            return Out(kw["input_ids"].shape[1])

    e = HFWordEmbedder("m", "r", layer=8, device="cpu", build=lambda *a: (Tok(), Model()))
    assert e.embed(["a", "b"]).tolist() == [[8.0, 8.0], [8.0, 8.0]]


def test_words_are_compared_in_nfc():
    """CodeRabbit on #50: U+0958 (क़ precomposed) and क + nukta must embed alike."""
    lex = Lexicon([("क़", "qa")])  # the NFC form
    src = ["क़"]  # precomposed; NFC decomposes it
    assert align(src, ["qa"], lex) == {(0, 0)}
    assert words("क़ x")[0].text == "क़"  # offsets and text stay original
    text = "x " + chr(0x0958) + " y"  # NFC would change the middle word (to ka + nukta)
    word = words(text)[1]
    assert (word.start, word.end) == (2, 3)
    assert text[word.start : word.end] == chr(0x0958)
