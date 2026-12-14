"""The detector (ours) and baseline B1, on records (deck slides 16-17; CLAUDE.md §4.2).

* :class:`Detector` = decompose (clause-level claims) -> align (every claim vs every
  retrieved passage) -> aggregate (three verdicts with evidence attribution). With
  ``typed`` verifiers (``configs/detection/m1.yaml``; C2, T48) each claim's numbers and
  dates are also checked against its evidence (``typed.scope``: the best-matching
  window, that passage, or all retrieved passages; D-033), and a mismatch overrides
  entailment with a token-level span (:mod:`detection.typed.fuse`).
* With an IDF table (``overlap_idf``; T65, D-038) each claim also gets its evidence
  overlap (:mod:`detection.overlap`); below ``thresholds.overlap`` it cannot be SUPPORTED.
* Baseline **B1** = the same NLI model and thresholds, but sentence-level claims with no
  decomposition: :func:`b1_claims`. Comparing them isolates what decomposition adds.

The evidence is only the record's ``retrieved`` passages, never anything else
(CLAUDE.md §1: "does the retrieved evidence say this?").
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from indichallu.data.schema import PassageScores, Record
from indichallu.detection.aggregate import Thresholds, decide
from indichallu.detection.align import Aligner, HFNLIModel, NLIModel
from indichallu.detection.decompose import TRAILING, decompose
from indichallu.detection.overlap import IdfTable, evidence_overlap
from indichallu.detection.refusal import inside, refusal_sentences
from indichallu.detection.typed.entity import HFNERModel, NERModel
from indichallu.detection.typed.fuse import check_claim
from indichallu.text.sentseg import Segment, sentences

REPO_ROOT = Path(__file__).resolve().parents[3]
DETECTION_CONFIGS = REPO_ROOT / "configs" / "detection"
TYPED_SCOPES = ("window", "passage", "all")

ClaimFn = Callable[[str, str], list[Segment]]


def b1_claims(answer: str, lang: str) -> list[Segment]:
    """Baseline B1: one claim per sentence (trailing punctuation trimmed)."""
    out = []
    for s in sentences(answer, lang):
        end = s.end
        while end > s.start and (answer[end - 1] in TRAILING or answer[end - 1].isspace()):
            end -= 1
        if end > s.start:
            out.append(Segment(s.start, end, answer[s.start : end]))
    return out


def load_detection_config(name: str = "m0") -> dict:
    return yaml.safe_load((DETECTION_CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


def load_ner(cfg: dict) -> HFNERModel:
    """The NER model of the detection config's ``ner`` section (IndicNER for T49)."""
    if "ner" not in cfg:
        raise ValueError("the entity verifier needs a 'ner' section (model_id, revision)")
    n = cfg["ner"]
    return HFNERModel(
        n["model_id"], n["revision"], device=n.get("device"), batch_size=n.get("batch_size", 16)
    )


def load_nli(cfg: dict) -> HFNLIModel:
    n = cfg["nli"]
    return HFNLIModel(
        n["model_id"],
        n["revision"],
        n.get("max_length", 512),
        n.get("batch_size", 16),
        device=n.get("device"),  # None/"auto": CUDA if available (D-026)
    )


def nli_record(cfg: dict, nli: NLIModel) -> dict:
    """What a run records about its NLI model. The device (D-026) and the dtype (D-042:
    float32 on CPU, the checkpoint's float16 on GPU) both change the scores slightly."""
    return {
        "model_id": cfg["nli"]["model_id"],
        "revision": cfg["nli"]["revision"],
        "device": getattr(nli, "device", None),
        "dtype": getattr(nli, "dtype", None),
    }


class Detector:
    def __init__(
        self,
        nli: NLIModel,
        lang: str,
        thresholds: Thresholds,
        claim_fn: ClaimFn = decompose,
        window_sentences: int = 3,
        ascii_digits: bool = True,
        window_stride: int = 1,
        refusals: str = "claims",
        typed: Sequence[str] = (),
        typed_scope: str = "window",
        ner: NERModel | None = None,
        overlap_idf: IdfTable | None = None,
    ):
        if refusals not in ("claims", "separate"):
            raise ValueError(f"refusals must be 'claims' or 'separate', got {refusals!r}")
        if typed_scope not in TYPED_SCOPES:
            raise ValueError(f"typed_scope must be one of {TYPED_SCOPES}, got {typed_scope!r}")
        self.aligner = Aligner(nli, lang, window_sentences, ascii_digits, window_stride)
        self.lang, self.thresholds, self.claim_fn = lang, thresholds, claim_fn
        self.refusals = refusals  # from the evaluation protocol (D-028, D-029)
        self.typed, self.typed_scope = tuple(typed), typed_scope  # C2 fusion (T48, D-030)
        if "entity" in self.typed and ner is None:
            raise ValueError("the entity verifier needs a NER model (T49)")
        self.ner = ner
        if thresholds.overlap > 0 and overlap_idf is None:
            raise ValueError("an overlap threshold needs an IDF table (overlap_idf; T65)")
        self.overlap_idf = overlap_idf  # evidence-overlap guard (T65, D-038)

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        lang: str,
        nli: NLIModel | None = None,
        claim_fn: ClaimFn = decompose,
        thresholds: Thresholds | None = None,
        refusals: str = "claims",
        ner: NERModel | None = None,
        overlap_idf: IdfTable | None = None,
    ) -> Detector:
        verifiers = tuple((cfg.get("typed") or {}).get("verifiers", ()))
        if "entity" in verifiers and ner is None:
            ner = load_ner(cfg)
        return cls(
            nli or load_nli(cfg),
            lang,
            thresholds or Thresholds(**cfg["thresholds"]),
            claim_fn,
            cfg["nli"].get("window_sentences", 3),
            cfg.get("normalize", {}).get("ascii_digits", True),
            cfg["nli"].get("window_stride", 1),
            refusals,
            (cfg.get("typed") or {}).get("verifiers", ()),
            (cfg.get("typed") or {}).get("scope", "window"),
            ner,
            overlap_idf,
        )

    def _typed_evidence(
        self, record: Record, row: Sequence[PassageScores], windows: Sequence[str]
    ) -> list[str]:
        """What the typed verifiers check a claim against (``typed.scope``): the most
        entailing window of the most entailing passage (``window``, D-030), that whole
        passage (``passage``) or every retrieved passage (``all``). Ties go to the first,
        as in :func:`aggregate.decide`."""
        if self.typed_scope == "all":
            return [p.text for p in record.retrieved]
        best = max(range(len(row)), key=lambda i: row[i].entail)
        if self.typed_scope == "passage":
            return [record.retrieved[best].text]
        return [windows[best]]

    def detect(self, record: Record) -> Record:
        """A copy of ``record`` with ``claims`` filled in (labels untouched).

        With ``refusals="separate"`` (D-029), refusal sentences are not claims: an answer
        made only of them is a refusal (``refusal=True``, no claims); otherwise they are
        dropped and the rest is scored (``refusal=False``).
        """
        if record.lang != self.lang:
            raise ValueError(f"detector is for {self.lang!r}, record is {record.lang!r}")
        segs = self.claim_fn(record.answer, record.lang)
        refusal = None
        if self.refusals == "separate":
            ref = refusal_sentences(record.answer, record.lang)
            segs = [s for s in segs if not inside(s, ref)]
            refusal = bool(ref) and not segs
            if refusal:
                return Record.model_validate({**record.model_dump(), "claims": [], "refusal": True})
        matrix, windows = self.aligner.score_with_windows([s.text for s in segs], record.retrieved)
        names = [None] * len(segs)
        if "entity" in self.typed:  # one NER call for all claims of the answer (T49)
            names = self.ner.predict([s.text for s in segs])
        claims = []
        for s, row, wins, found in zip(segs, matrix, windows, names, strict=True):
            checks, spans = None, ()
            if self.typed:
                typed = check_claim(
                    s.text,
                    s.start,
                    self._typed_evidence(record, row, wins),
                    self.lang,
                    self.typed,
                    names=found,
                )
                checks, spans = typed.checks, typed.spans
            overlap = None
            if self.overlap_idf is not None:  # against every retrieved passage (D-038)
                evidence = [p.text for p in record.retrieved]
                overlap = evidence_overlap(s.text, evidence, self.overlap_idf).score
            claims.append(
                decide(s.text, s.start, s.end, row, self.thresholds, checks, spans, overlap)
            )
        return Record.model_validate(
            {**record.model_dump(), "claims": [c.model_dump() for c in claims], "refusal": refusal}
        )
