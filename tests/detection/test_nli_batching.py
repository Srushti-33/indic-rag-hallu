"""float32-on-CPU and length-sorted batching in HFNLIModel (D-042)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from indichallu.detection.align import HFNLIModel, length_order, resolve_dtype


def test_length_order_is_shortest_first_and_stable():
    pairs = [("aaaa", "b"), ("a", "b"), ("aa", "b"), ("aa", "b")]
    assert length_order(pairs) == [1, 2, 3, 0]


def test_dtype_cpu_is_float32_and_gpu_keeps_checkpoint():
    import torch

    assert resolve_dtype("cpu") is torch.float32
    assert resolve_dtype("cpu:0") is torch.float32  # an indexed CPU device counts too
    assert resolve_dtype("cuda") == "auto"
    assert resolve_dtype("cuda:0") == "auto"


class _Tok:
    """Tokenizer stub: one 'token' per character, encodes each pair as its lengths."""

    def num_special_tokens_to_add(self, pair=True):
        return 0

    def __call__(self, premises, hypotheses=None, add_special_tokens=True, **kw):
        if hypotheses is None:  # single text, used by _fit
            return {"input_ids": list(range(len(premises)))}
        return _Enc(premises, hypotheses)

    def decode(self, ids):  # pragma: no cover - premises here never need splitting
        raise AssertionError


class _Enc(dict):
    def __init__(self, premises, hypotheses):
        super().__init__(lens=[len(p) for p in premises])

    def to(self, device):
        return self


class _Model:
    """Returns logits that encode each pair's premise length, so order mistakes show."""

    batches: list[list[int]]

    def __init__(self):
        self.batches = []

    def __call__(self, lens):
        import torch

        self.batches.append(list(lens))
        return type("Out", (), {"logits": torch.tensor([[float(n), 0.0, 0.0] for n in lens])})()


def _model(batch_size):
    import torch

    m = HFNLIModel.__new__(HFNLIModel)
    m.torch, m.device = torch, "cpu"
    m.tokenizer, m.model = _Tok(), _Model()
    m.order, m.max_length, m.batch_size = [0, 1, 2], 512, batch_size
    return m


def test_sorted_batches_return_rows_in_input_order():
    m = _model(batch_size=2)
    premises = ["x" * n for n in (9, 1, 5, 3)]
    probs = m.predict([(p, "h") for p in premises])
    # entail probability rises with the logit, so it must rise with premise length
    expected = np.argsort(np.argsort([len(p) for p in premises]))
    assert list(np.argsort(np.argsort(probs[:, 0]))) == list(expected)
    # and the model saw the premises sorted by length, two per batch
    assert m.model.batches == [[1, 3], [5, 9]]


def test_a_run_records_the_nli_device_and_dtype():
    """D-042: float32 on CPU and float16 on GPU give slightly different scores, so a run's
    record says which dtype it used, not only the device."""
    import torch

    from indichallu.detection.detector import nli_record

    m = _model(batch_size=2)
    m.model = SimpleNamespace(dtype=torch.float16)  # an HF model exposes .dtype
    cfg = {"nli": {"model_id": "org/nli", "revision": "abc", "device": "auto"}}
    assert m.dtype == "float16"
    assert nli_record(cfg, m) == {
        "model_id": "org/nli",
        "revision": "abc",
        "device": "cpu",
        "dtype": "float16",
    }
    # a stub without these attributes (CPU tests' fake NLI) records None, as before
    assert nli_record(cfg, object())["dtype"] is None
