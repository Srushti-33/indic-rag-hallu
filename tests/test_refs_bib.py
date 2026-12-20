"""Check the verified bibliography for unique keys and reference coverage."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "docs" / "refs.bib"
RELATED_WORK = ROOT / "docs" / "related_work.md"

ENTRY_START = re.compile(r"@(\w+)\s*([({])")
IDENTIFIER_FIELD = re.compile(
    r'\s*(?:url|doi|eprint)\s*=\s*(?:"([^"]*)"|\{([^{}]*)\})\s*',
    re.IGNORECASE,
)


def split_top_level(text):
    """Split fields without splitting commas inside values."""
    depth = 0
    quoted = False
    start = 0

    for index, char in enumerate(text):
        if char == '"' and depth == 0:
            quoted = not quoted
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == "," and depth == 0 and not quoted:
            yield text[start:index]
            start = index + 1

    yield text[start:]


def bibtex_entries(bib):
    """Read entries with either supported outer delimiter."""
    position = 0

    while position < len(bib):
        if bib[position] == "%":
            newline = bib.find("\n", position)
            position = len(bib) if newline == -1 else newline + 1
            continue

        match = ENTRY_START.match(bib, position)
        if match is None:
            position += 1
            continue

        entry_type, opening = match.groups()
        closing = "}" if opening == "{" else ")"
        start = match.end()
        position = start
        depth = 0
        quoted = False

        while position < len(bib):
            char = bib[position]

            if char == closing and depth == 0 and not quoted:
                break

            if char == '"' and depth == 0:
                quoted = not quoted
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1

            position += 1

        assert position < len(bib), "Unclosed BibTeX entry"

        body = bib[start:position]
        position += 1

        if entry_type.lower() in {"comment", "string", "preamble"}:
            continue

        fields = list(split_top_level(body))
        yield fields[0].strip(), fields[1:]


def identifier_values(entries):
    """Extract identifiers from bibliography metadata fields."""
    values = []

    for _, fields in entries:
        for field in fields:
            match = IDENTIFIER_FIELD.fullmatch(field)
            if match:
                values.append(match.group(1) or match.group(2) or "")

    return values


def contains_reference(reference_id, values):
    """Match complete identifiers with supported optional suffixes."""
    suffix = r"(?:\.pdf)?"

    if re.fullmatch(r"\d{4}\.\d+", reference_id):
        suffix = r"(?:v[1-9]\d*)?(?:\.pdf)?"

    pattern = rf"(?<![\w.-]){re.escape(reference_id)}{suffix}(?![\w.-])"

    return any(re.search(pattern, value) for value in values)


def assert_unique_keys(bib):
    """Reject duplicate citation keys regardless of capitalization."""
    keys = [key.lower() for key, _ in bibtex_entries(bib)]

    assert keys, "No BibTeX entries found"
    assert len(keys) == len(set(keys)), "Duplicate BibTeX keys found"


def test_bibtex_keys_are_unique():
    assert_unique_keys(REFS.read_text(encoding="utf-8"))


def test_verified_references_are_in_bibtex():
    related_work = RELATED_WORK.read_text(encoding="utf-8")
    bib = REFS.read_text(encoding="utf-8")

    sections = related_work.split("## 1.", 1)[1].split("## 3.", 1)[0]

    acl_ids = {
        reference_id.removesuffix(".pdf")
        for reference_id in re.findall(r"aclanthology\.org/([\w.-]+)", sections)
    }
    arxiv_ids = set(re.findall(r"arxiv\.org/abs/(\d{4}\.\d+)", sections))

    assert acl_ids, "No ACL Anthology references found"
    assert arxiv_ids, "No arXiv references found"

    values = identifier_values(bibtex_entries(bib))

    for reference_id in sorted(acl_ids | arxiv_ids):
        assert contains_reference(reference_id, values), f"Missing reference: {reference_id}"


def test_bibtex_entry_delimiters():
    bib = '@article(key1, title="Example") @article{key1, title={Another example}}'

    keys = [key for key, _ in bibtex_entries(bib)]

    assert keys == ["key1", "key1"]


def test_reference_identifier_suffixes():
    assert contains_reference("2401.00396", ["2401.00396v2"])
    assert contains_reference(
        "2401.00396",
        ["https://arxiv.org/pdf/2401.00396v2.pdf"],
    )
    assert contains_reference(
        "2024.acl-long.585",
        ["https://aclanthology.org/2024.acl-long.585.pdf"],
    )

    assert not contains_reference("2301.1234", ["2301.12345"])
    assert not contains_reference("2024.acl-long.58", ["2024.acl-long.585"])
    assert not contains_reference("2401.00396", ["2401.00396v2extra"])


def test_reference_identifiers_ignore_comments_and_other_fields():
    bib = """
    % 2401.00396
    @comment{2403.08904}
    @article{example,
        title={Example mentioning 2504.10168},
        eprint={2506.01615},
        url={https://aclanthology.org/2024.acl-long.585/}
    }
    """

    values = identifier_values(bibtex_entries(bib))

    assert not contains_reference("2401.00396", values)
    assert not contains_reference("2403.08904", values)
    assert not contains_reference("2504.10168", values)
    assert contains_reference("2506.01615", values)
    assert contains_reference("2024.acl-long.585", values)


def test_entry_like_text_inside_fields_is_ignored():
    bib = "@article{real, title={Example @article{fake, title={Text}}}}"

    keys = [key for key, _ in bibtex_entries(bib)]

    assert keys == ["real"]


@pytest.mark.parametrize("duplicate", ["example", "Example", "EXAMPLE"])
def test_duplicate_keys_are_rejected(duplicate):
    bib = f"@article{{example, title={{First}}}} @article({duplicate}, title={{Second}})"

    with pytest.raises(AssertionError, match="Duplicate BibTeX keys"):
        assert_unique_keys(bib)


def test_distinct_keys_are_accepted():
    bib = "@article{Example1, title={First}} @article(Example2, title={Second})"

    assert_unique_keys(bib)


@pytest.mark.parametrize(
    "opening,closing",
    [("{", "}"), ("(", ")")],
)
def test_brace_protected_quotes(opening, closing):
    body = r'accent, author="J{\"o}rg", eprint="2401.00396"'
    bib = f"@article{opening}{body}{closing}"

    entries = list(bibtex_entries(bib))

    assert len(entries) == 1
    assert entries[0][0] == "accent"
    assert len(entries[0][1]) == 2
    assert contains_reference("2401.00396", identifier_values(entries))


def test_nested_braces_and_commas_in_quoted_values():
    bib = '@article{example, title="Text {with {nested}, braces}, and commas", eprint="2401.00396"}'

    entries = list(bibtex_entries(bib))

    assert len(entries) == 1
    assert len(entries[0][1]) == 2
    assert contains_reference("2401.00396", identifier_values(entries))
