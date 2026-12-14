"""Machine translation for the translate-test baseline B5 (PLAN T60, DECISIONS D-036).

IndicTrans2 needs transformers 4.x, so it runs in a side environment
(``scripts/setup_translate_env.sh``) and is called as a subprocess on JSONL files
(``scripts/it2_translate.py``). :class:`SubprocessTranslator` sends only texts it has not
translated before: every translation is cached on disk (one JSONL line per text, keyed by
model, revision, decoding settings, language pair and text), so a translation is never
recomputed (CLAUDE.md §2). A translation that stopped at the length limit is cached with
``capped: true`` (:meth:`SubprocessTranslator.capped`); entries cached before that flag
existed read as not capped. JSONL is split on newline characters only: ``str.splitlines``
also breaks at U+2028/U+2029, which ``ensure_ascii=False`` writes literally inside strings.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from indichallu.retrieval.embed import REPO_ROOT

# our language codes -> IndicTrans2 (FLORES-200) tags
IT2_TAGS = {
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "en": "eng_Latn",
}
SCRIPT = REPO_ROOT / "scripts" / "it2_translate.py"
CACHE_DIR = REPO_ROOT / "data" / "interim" / "translations"


class Translator(Protocol):
    def translate(self, texts: Sequence[str], src: str, tgt: str = "en") -> list[str]:
        """``texts`` from language ``src`` into ``tgt`` (our codes), in order."""
        ...


def cache_key(
    model_id: str, revision: str, src: str, tgt: str, text: str, decoding: dict | None = None
) -> str:
    """Hash of everything that changes a translation; ``decoding`` holds the settings that
    affect the output (beams, length limit)."""
    payload = json.dumps(
        [model_id, revision, sorted((decoding or {}).items()), src, tgt, text], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TranslationCache:
    """An append-only JSONL cache of translations.

    A run stopped in the middle of an append leaves an incomplete last line, possibly cut
    inside a UTF-8 character. The file is read as bytes and split on b"\\n"; an unreadable
    last line is dropped and the complete entries are written to a temporary file that
    atomically replaces the cache, so a crash during recovery loses nothing. An unreadable
    line anywhere else is an error. A complete last record without its newline is kept, and
    :meth:`add` writes the missing newline before appending.
    """

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[str, str] = {}
        self.capped: set[str] = set()  # keys whose translation stopped at the length limit
        if not path.exists():
            return
        lines = [x for x in path.read_bytes().split(b"\n") if x.strip()]
        for n, line in enumerate(lines):
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if n != len(lines) - 1:
                    raise
                self._replace(b"".join(x + b"\n" for x in lines[:n]))
                break
            self._keep(row)

    def _keep(self, row: dict) -> None:
        self.entries[row["key"]] = row["translation"]
        if row.get("capped"):
            self.capped.add(row["key"])
        else:
            self.capped.discard(row["key"])

    def _replace(self, data: bytes) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def __contains__(self, key: str) -> bool:
        return key in self.entries

    def __getitem__(self, key: str) -> str:
        return self.entries[key]

    def add(self, rows: Sequence[dict]) -> None:
        """Store ``{"key", "translation", ...}`` rows (extra fields are kept on disk)."""
        if not rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                needs_newline = fh.read(1) != b"\n"
        with self.path.open("a", encoding="utf-8") as fh:
            if needs_newline:  # a complete last record written without its newline
                fh.write("\n")
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._keep(row)


Runner = Callable[[list[str]], None]


class SubprocessTranslator:
    """IndicTrans2 in the side environment, behind a disk cache.

    ``python`` is the side environment's interpreter; ``runner`` replaces
    :func:`subprocess.run` in tests. ``cache_version`` enters the cache key, so a caller
    whose checks on cached entries changed (D-047's cut flag) never reuses older ones.
    Empty texts translate to empty strings without a call.
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        python: str | Path,
        cache_dir: Path = CACHE_DIR,
        device: str | None = None,
        batch_size: int = 16,
        num_beams: int = 5,
        max_length: int = 256,
        seed: int = 0,
        cache_version: int | None = None,
        script: Path = SCRIPT,
        runner: Runner | None = None,
    ):
        self.model_id, self.revision = model_id, revision
        self.python = str(python)
        self.device, self.batch_size = device, batch_size
        self.num_beams, self.max_length = num_beams, max_length
        self.seed = seed
        self.decoding = {"num_beams": num_beams, "max_length": max_length}
        if cache_version is not None:  # part of the key: older entries are never reused
            self.decoding["cache_version"] = cache_version
        self.script = script
        self.runner = runner or (lambda cmd: subprocess.run(cmd, check=True))
        name = f"{model_id.replace('/', '__')}@{revision[:12]}.jsonl"
        self.cache = TranslationCache(cache_dir / name)
        self.calls = 0  # subprocess calls made (tests; the run log)

    def translate(self, texts: Sequence[str], src: str, tgt: str = "en") -> list[str]:
        if src not in IT2_TAGS or tgt not in IT2_TAGS:
            raise ValueError(f"no IndicTrans2 tag for {src!r} -> {tgt!r}")
        keys = [cache_key(self.model_id, self.revision, src, tgt, t, self.decoding) for t in texts]
        todo = {}
        for k, t in zip(keys, texts, strict=True):
            if t.strip() and k not in self.cache and k not in todo:
                todo[k] = t
        if todo:
            self._run(todo, src, tgt)
        return [self.cache[k] if t.strip() else "" for k, t in zip(keys, texts, strict=True)]

    def capped(self, texts: Sequence[str], src: str, tgt: str = "en") -> list[bool]:
        """For texts already translated: did the translation stop at the length limit, so
        that its end may be missing? Empty texts never are."""
        keys = [cache_key(self.model_id, self.revision, src, tgt, t, self.decoding) for t in texts]
        for k, t in zip(keys, texts, strict=True):
            if t.strip() and k not in self.cache:
                raise KeyError(f"not translated yet: {t[:40]!r}")
        return [k in self.cache.capped for k in keys]

    def _run(self, todo: dict[str, str], src: str, tgt: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req, out = Path(tmp) / "requests.jsonl", Path(tmp) / "out.jsonl"
            req.write_text(
                "".join(
                    json.dumps(
                        {"key": k, "src_lang": IT2_TAGS[src], "tgt_lang": IT2_TAGS[tgt], "text": t},
                        ensure_ascii=False,
                    )
                    + "\n"
                    for k, t in todo.items()
                ),
                "utf-8",
            )
            cmd = [self.python, str(self.script), "--model", self.model_id]
            cmd += ["--revision", self.revision, "--requests", str(req), "--out", str(out)]
            cmd += ["--batch-size", str(self.batch_size), "--num-beams", str(self.num_beams)]
            cmd += ["--max-length", str(self.max_length), "--seed", str(self.seed)]
            if self.device:
                cmd += ["--device", self.device]
            self.runner(cmd)
            self.calls += 1
            rows = [json.loads(x) for x in out.read_text("utf-8").split("\n") if x.strip()]
        pieces = {row["key"]: row.get("pieces", 1) for row in rows}
        capped = {row["key"]: bool(row.get("capped", False)) for row in rows}
        got = {row["key"]: row["translation"] for row in rows}
        missing = set(todo) - set(got)
        if missing:
            raise RuntimeError(f"the translator returned no translation for {len(missing)} texts")
        self.cache.add(
            [
                {
                    "key": k,
                    "translation": got[k],
                    "pieces": pieces.get(k, 1),
                    "capped": capped[k],
                    "src": src,
                    "tgt": tgt,
                    "text": t,
                    **self.decoding,
                }
                for k, t in todo.items()
            ]
        )
