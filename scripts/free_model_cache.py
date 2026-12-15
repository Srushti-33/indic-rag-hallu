"""Delete one model's files from the Hugging Face cache, to free disk between models in a
GPU session (T56 downloads ~39 GB of generators in one session, D-051):

    python scripts/free_model_cache.py Qwen/Qwen2.5-7B-Instruct

Only ``<cache>/models--<org>--<name>`` is removed; a model that is not cached is a no-op.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path


def model_dir(cache: Path, repo_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo_id) or ".." in repo_id:
        raise ValueError(f"not a model repo id: {repo_id!r}")
    return cache / ("models--" + repo_id.replace("/", "--"))


def free(cache: Path, repo_id: str) -> int:
    """Bytes freed."""
    target = model_dir(cache, repo_id)
    if not target.exists():
        return 0
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file() and not f.is_symlink())
    shutil.rmtree(target)
    return size


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("repo_id")
    p.add_argument("--cache-dir", type=Path, default=None, help="default: the HF hub cache")
    args = p.parse_args(argv)
    if args.cache_dir is None:
        from huggingface_hub import constants

        args.cache_dir = Path(constants.HF_HUB_CACHE)
    freed = free(args.cache_dir, args.repo_id)
    print(f"freed {freed / 1e9:.2f} GB: {model_dir(args.cache_dir, args.repo_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
