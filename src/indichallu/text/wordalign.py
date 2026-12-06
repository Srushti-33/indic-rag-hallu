"""Word alignment between a sentence and its translation (baseline B5's span projection, D-036).

SimAlign-style (Jalili Sabet et al., Findings of EMNLP 2020): each word is the mean of its
subword vectors from layer 8 of multilingual BERT, and a pair of words is aligned when each
is the other's most similar word (mutual argmax of cosine similarity). No parallel data and
no training; the embedder is injectable, so tests use toy vectors.

Words are :func:`indichallu.text.sentseg.tokens` that contain a letter or digit, with
offsets into the original text, so projected spans are original character offsets.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from indichallu.text.normalize import nfc
from indichallu.text.sentseg import Segment, tokens


def words(text: str, start: int = 0, end: int | None = None) -> list[Segment]:
    """Word tokens of ``text[start:end]`` (punctuation dropped), with offsets into ``text``."""
    return [t for t in tokens(text, start, end) if any(c.isalnum() for c in t.text)]


class WordEmbedder(Protocol):
    def embed(self, words: Sequence[str]) -> np.ndarray:
        """One vector per word, shape (len(words), dim)."""
        ...


def mutual_argmax(a: np.ndarray, b: np.ndarray) -> set[tuple[int, int]]:
    """Pairs (i, j) where b[j] is a[i]'s most cosine-similar vector and a[i] is b[j]'s."""
    if len(a) == 0 or len(b) == 0:
        return set()
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    sim = (a / np.maximum(na, 1e-12)[:, None]) @ (b / np.maximum(nb, 1e-12)[:, None]).T
    sim[na == 0, :] = -np.inf  # a zero vector (a truncated word) aligns with nothing
    sim[:, nb == 0] = -np.inf
    best_b = sim.argmax(axis=1)  # first maximum on ties, so the result is deterministic
    best_a = sim.argmax(axis=0)
    return {(i, int(j)) for i, j in enumerate(best_b) if best_a[j] == i and np.isfinite(sim[i, j])}


def align(src: Sequence[str], tgt: Sequence[str], embedder: WordEmbedder) -> set[tuple[int, int]]:
    """Aligned (source word index, target word index) pairs. Words are compared in NFC
    (CLAUDE.md §2); indices refer to the words as given, so callers keep original offsets."""
    if not src or not tgt:
        return set()
    return mutual_argmax(
        embedder.embed([nfc(w).text for w in src]), embedder.embed([nfc(w).text for w in tgt])
    )


class HFWordEmbedder:
    """Word vectors from one hidden layer of a Hugging Face encoder (mBERT layer 8)."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        layer: int = 8,
        device: str | None = None,
        max_length: int = 512,
        build=None,
    ):
        import torch

        from indichallu.detection.align import resolve_device

        self.torch = torch
        self.layer = layer
        self.max_length = max_length
        self.device = resolve_device(device, torch.cuda.is_available())
        self.tokenizer, self.model = (build or _hf_encoder)(model_id, revision, self.device)

    def embed(self, words: Sequence[str]) -> np.ndarray:
        enc = self.tokenizer(
            list(words),
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        word_ids = enc.word_ids(0)
        with self.torch.no_grad():
            out = self.model(
                **{k: v.to(self.device) for k, v in enc.items()}, output_hidden_states=True
            )
        hidden = out.hidden_states[self.layer][0].float().cpu().numpy()
        return mean_by_word(hidden, word_ids, len(words))


def mean_by_word(hidden: np.ndarray, word_ids: Sequence[int | None], n_words: int) -> np.ndarray:
    """Average the subword rows of each word; a word cut off by truncation gets zeros, so it
    aligns with nothing."""
    out = np.zeros((n_words, hidden.shape[1]), dtype=np.float32)
    counts = np.zeros(n_words)
    for row, w in enumerate(word_ids):
        if w is not None:
            out[w] += hidden[row]
            counts[w] += 1
    nz = counts > 0
    out[nz] /= counts[nz, None]
    return out


def _hf_encoder(model_id: str, revision: str, device: str):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision)
    return tokenizer, model.to(device).eval()
