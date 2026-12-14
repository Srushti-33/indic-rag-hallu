"""Translate a JSONL file of requests with IndicTrans2 (baseline B5, DECISIONS D-036).

    .venv-it2/bin/python scripts/it2_translate.py --model ai4bharat/indictrans2-indic-en-1B \
        --revision <sha> --requests req.jsonl --out res.jsonl

Runs in the IndicTrans2 side environment (transformers 4.x, IndicTransToolkit;
``scripts/setup_translate_env.sh``), called as a subprocess by
:class:`indichallu.translation.SubprocessTranslator`. Request lines are
``{"key", "src_lang", "tgt_lang", "text"}`` with IndicTrans2 language tags (``hin_Deva``,
``eng_Latn``); output lines are ``{"key", "translation", "pieces", "capped"}``, in request
order.

A text longer than ``--max-length`` tokens is not truncated: it is split at whitespace into
consecutive pieces that fit (:func:`fit_pieces`), the pieces are translated and their
translations joined with a space; ``pieces`` says how many there were (D-036). An output
can still stop at ``--max-length`` without its end-of-sequence token: ``capped`` is true when
any piece did, so the caller can drop the cut translation (D-047). JSONL is read
by newline characters only, never ``str.splitlines``, which also breaks at U+2028 inside a
string.

Only the standard library is imported at module level, so the main environment's tests can
import the helpers; torch, transformers and IndicTransToolkit are imported in :func:`main`.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path


def read_requests(path: Path) -> list[dict]:
    lines = path.read_text("utf-8").split("\n")
    rows = [json.loads(line) for line in lines if line.strip()]
    for r in rows:
        missing = {"key", "src_lang", "tgt_lang", "text"} - set(r)
        if missing:
            raise ValueError(f"request {r.get('key')!r} lacks {sorted(missing)}")
    return rows


def batches(rows: Sequence[dict], size: int) -> Iterator[list[dict]]:
    """Batches of one language pair, longest texts first (less padding); every row once."""
    if size < 1:
        raise ValueError("batch size must be >= 1")
    by_pair: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_pair.setdefault((r["src_lang"], r["tgt_lang"]), []).append(r)
    for pair in sorted(by_pair):
        group = sorted(by_pair[pair], key=lambda r: (-len(r["text"]), r["key"]))
        for i in range(0, len(group), size):
            yield group[i : i + size]


ZW_JOINERS = (chr(0x200C), chr(0x200D))  # ZWNJ, ZWJ


def _joins_next(ch: str) -> bool:
    """A character that binds the next letter to the previous one: a virama (क्ष) or a
    ZWJ/ZWNJ (क, virama, ZWJ, ष)."""
    return ch in ZW_JOINERS or "VIRAMA" in unicodedata.name(ch, "")


def _char_cut(word: str) -> int:
    """A cut near the middle of ``word`` that keeps every letter with its combining marks
    and every conjunct (a virama or ZWJ/ZWNJ and the letters it joins) whole; 0 if none."""
    for mid in sorted(range(1, len(word)), key=lambda i: (abs(i - len(word) // 2), i)):
        ch, before = word[mid], word[mid - 1]
        if unicodedata.category(ch).startswith("M") or ch in ZW_JOINERS:
            continue  # would separate a mark or joiner from its letter
        if _joins_next(before):
            continue  # would split a conjunct
        return mid
    return 0


def fit_pieces(
    text: str, n_tokens: Callable[[str], int], limit: int, name: str | None = None
) -> list[str]:
    """``text`` split into consecutive pieces of at most ``limit`` tokens, halving
    recursively: at whitespace first, inside a single over-long word only between whole
    letters and conjuncts (:func:`_char_cut`). A piece that still cannot fit raises an error
    naming the request (``name``) and the piece, so input is never truncated silently."""
    if n_tokens(text) <= limit:
        return [text]
    ws = text.split()
    if len(ws) >= 2:
        mid = len(ws) // 2
        left, right = " ".join(ws[:mid]), " ".join(ws[mid:])
    else:
        cut = _char_cut(text.strip())
        if not cut:
            where = f"request {name!r}: " if name else ""
            raise ValueError(f"{where}cannot split {text[:40]!r} to fit {limit} tokens")
        left, right = text.strip()[:cut], text.strip()[cut:]
    return fit_pieces(left, n_tokens, limit, name) + fit_pieces(right, n_tokens, limit, name)


def capped_rows(rows: Sequence[Sequence[int]], max_length: int, eos_ids: set[int]) -> list[bool]:
    """Which generated sequences may have stopped at ``max_length`` rather than at their end.

    Only a batch whose output reaches the cap can hold one. In it, a row that ended earlier
    has an end-of-sequence token before its last position (padding follows it). A row
    without one is cut, whether its last token is a word or an EOS forced at the cap
    (``forced_eos_token_id``). Position 0 is the decoder start, which may be EOS, and is
    skipped. A row that ended naturally exactly at the cap looks the same and is flagged
    too: conservative, and rare."""
    return [len(row) >= max_length and not any(tok in eos_ids for tok in row[1:-1]) for row in rows]


def translate_all(
    rows: Sequence[dict],
    translate_batch: Callable[[list[str], str, str], list],
    batch_size: int,
    pieces: Callable[[dict], list[str]] = lambda row: [row["text"]],
) -> list[dict]:
    """``{"key", "translation", "pieces", "capped"}`` for every request, in request order.
    ``pieces`` splits a request's text into the pieces to translate (:func:`fit_pieces`).
    ``translate_batch`` returns a translation per text, or a ``(translation, capped)`` pair."""
    parts = {r["key"]: pieces(r) for r in rows}
    piece_rows = [
        {**r, "key": f"{r['key']}#{i}", "text": t}
        for r in rows
        for i, t in enumerate(parts[r["key"]])
    ]
    out: dict[str, tuple[str, bool]] = {}
    done = 0
    for batch in batches(piece_rows, batch_size):
        src, tgt = batch[0]["src_lang"], batch[0]["tgt_lang"]
        texts = translate_batch([r["text"] for r in batch], src, tgt)
        if len(texts) != len(batch):
            raise RuntimeError(f"{len(batch)} texts in, {len(texts)} translations out")
        out.update(
            {
                r["key"]: t if isinstance(t, tuple) else (t, False)
                for r, t in zip(batch, texts, strict=True)
            }
        )
        done += len(batch)
        print(f"translated {done}/{len(piece_rows)} pieces", file=sys.stderr, flush=True)
    split = sum(len(p) > 1 for p in parts.values())
    if split:
        print(f"{split} texts were longer than the limit and split", file=sys.stderr)
    results = []
    for r in rows:
        got = [out[f"{r['key']}#{i}"] for i in range(len(parts[r["key"]]))]
        results.append(
            {
                "key": r["key"],
                "translation": " ".join(text for text, _ in got),
                "pieces": len(got),
                "capped": any(capped for _, capped in got),
            }
        )
    return results


def load_indictrans2(model_id: str, revision: str, device: str):
    """Tokenizer and model at the pinned revision, adjusted for transformers 4.57 (D-036)."""
    import torch
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        GenerationConfig,
        GenerationMixin,
    )

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, revision=revision, trust_remote_code=True, torch_dtype=dtype
    )
    if not hasattr(model, "generate"):  # remote code predates GenerationMixin's split
        cls = model.__class__
        model.__class__ = type(cls.__name__, (cls, GenerationMixin), {})
    if getattr(model, "generation_config", None) is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)
    return tok, model.to(device).eval()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-beams", type=int, default=5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import random

    import torch
    from IndicTransToolkit.processor import IndicProcessor

    # beam search is deterministic; seeded anyway, as every run step is (CLAUDE.md §2)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    try:
        import numpy

        numpy.random.seed(args.seed)
    except ImportError:
        pass

    rows = read_requests(args.requests)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_indictrans2(args.model, args.revision, device)
    ip = IndicProcessor(inference=True)
    hit_limit = 0
    gen = model.generation_config
    eos_ids = set()
    for v in (gen.eos_token_id, tok.eos_token_id):
        eos_ids.update(v if isinstance(v, list) else [v] if v is not None else [])
    print(
        f"eos {sorted(eos_ids)}, forced_eos {getattr(gen, 'forced_eos_token_id', None)}, "
        f"decoder_start {getattr(model.config, 'decoder_start_token_id', None)}",
        file=sys.stderr,
    )

    def n_tokens(text: str, src: str, tgt: str) -> int:
        batch = ip.preprocess_batch([text], src_lang=src, tgt_lang=tgt)
        return len(tok(batch, truncation=False)["input_ids"][0])

    def translate_batch(texts: list[str], src: str, tgt: str) -> list[tuple[str, bool]]:
        batch = ip.preprocess_batch(texts, src_lang=src, tgt_lang=tgt)
        enc = tok(
            batch,
            truncation=True,
            max_length=args.max_length,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                use_cache=False,  # the cached path of the remote code crashes on 4.57 (D-036)
                min_length=0,
                max_length=args.max_length,
                num_beams=args.num_beams,
                num_return_sequences=1,
                do_sample=False,
            )
        capped = capped_rows(out.tolist(), args.max_length, eos_ids)
        nonlocal hit_limit
        hit_limit += sum(capped)
        decoded = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return list(zip(ip.postprocess_batch(decoded, lang=tgt), capped, strict=True))

    def pieces(row: dict) -> list[str]:
        return fit_pieces(
            row["text"],
            lambda t: n_tokens(t, row["src_lang"], row["tgt_lang"]),
            args.max_length,
            name=row["key"],
        )

    results = translate_all(rows, translate_batch, args.batch_size, pieces)
    if hit_limit:
        print(f"warning: {hit_limit} outputs stopped at --max-length", file=sys.stderr)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
