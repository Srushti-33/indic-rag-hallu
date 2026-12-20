"""Check the verified bibliography for unique keys and reference coverage."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "docs" / "refs.bib"
RELATED_WORK = ROOT / "docs" / "related_work.md"


def test_bibtex_keys_are_unique():
    bib = REFS.read_text(encoding="utf-8")
    keys = re.findall(r"(?m)^\s*@\w+\s*\{\s*([^,\s]+)\s*,", bib)

    assert keys, "No BibTeX entries found"
    assert len(keys) == len(set(keys)), "Duplicate BibTeX keys found"


def test_verified_references_are_in_bibtex():
    related_work = RELATED_WORK.read_text(encoding="utf-8")
    bib = REFS.read_text(encoding="utf-8")

    sections = related_work.split("## 1.", 1)[1].split("## 3.", 1)[0]

    acl_ids = set(re.findall(r"aclanthology\.org/([\w.-]+)", sections))
    arxiv_ids = set(re.findall(r"arxiv\.org/abs/(\d{4}\.\d+)", sections))

    assert acl_ids, "No ACL Anthology references found"
    assert arxiv_ids, "No arXiv references found"

    for reference_id in sorted(acl_ids | arxiv_ids):
        pattern = rf"(?<![\w.-]){re.escape(reference_id)}(?![\w.-])"
        assert re.search(pattern, bib), f"Missing reference: {reference_id}"
