"""Translate a JSONL file of requests with IndicTrans2 (baseline B5, DECISIONS D-036).

    .venv-it2/bin/python scripts/it2_translate.py --model ai4bharat/indictrans2-indic-en-1B \
        --revision <sha> --requests req.jsonl --out res.jsonl

Runs in the IndicTrans2 side environment (transformers 4.x, IndicTransToolkit;
``scripts/setup_translate_env.sh``), called as a subprocess by
:class:`indichallu.translation.SubprocessTranslator`. Request lines are
``{"key", "src_lang", "tgt_lang", "text"}`` with IndicTrans2 language tags (``hin_Deva``,
``eng_Latn``); output lines are ``{"key", "translation"}``, in request order.

Only the standard library is imported at module level, so the main environment's tests can
import the helpers; torch, transformers and IndicTransToolkit are imported in :func:`main`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path


def read_requests(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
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


def translate_all(
    rows: Sequence[dict],
    translate_batch: Callable[[list[str], str, str], list[str]],
    batch_size: int,
) -> list[dict]:
    """``{"key", "translation"}`` for every request, in request order."""
    out: dict[str, str] = {}
    done = 0
    for batch in batches(rows, batch_size):
        src, tgt = batch[0]["src_lang"], batch[0]["tgt_lang"]
        texts = translate_batch([r["text"] for r in batch], src, tgt)
        if len(texts) != len(batch):
            raise RuntimeError(f"{len(batch)} texts in, {len(texts)} translations out")
        out.update({r["key"]: t for r, t in zip(batch, texts, strict=True)})
        done += len(batch)
        print(f"translated {done}/{len(rows)}", file=sys.stderr, flush=True)
    return [{"key": r["key"], "translation": out[r["key"]]} for r in rows]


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
    args = p.parse_args(argv)

    import torch
    from IndicTransToolkit.processor import IndicProcessor

    rows = read_requests(args.requests)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_indictrans2(args.model, args.revision, device)
    ip = IndicProcessor(inference=True)

    def translate_batch(texts: list[str], src: str, tgt: str) -> list[str]:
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
        decoded = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return ip.postprocess_batch(decoded, lang=tgt)

    results = translate_all(rows, translate_batch, args.batch_size)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
