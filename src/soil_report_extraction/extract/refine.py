"""Fit the word numbers a model cited to the text it read: grow or trim each cited run until its
words spell the value best."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

RADIUS = 3  # words added or removed at each end of a cited run
DROP_BELOW = 0.6  # best match under this: the citation is wrong, not just loose
_EDGE_PUNCTUATION = ".,;:!?()[]{}\"'"


def _squash(tokens: Sequence[str]) -> str:
    # no spaces: OCR splits and merges words ("8, 24" vs "8,24")
    return "".join(t.strip(_EDGE_PUNCTUATION).lower() for t in tokens)


def _runs(numbers: Sequence[int]) -> list[tuple[int, int]]:
    ordered = sorted(set(numbers))
    runs: list[tuple[int, int]] = []
    start = end = ordered[0]
    for n in ordered[1:]:
        if n == end + 1:
            end = n
            continue
        runs.append((start, end))
        start = end = n
    runs.append((start, end))
    return runs


def refine(
    numbers: Sequence[int],
    words: Mapping[int, str],
    expected: str,
    *,
    radius: int = RADIUS,
    drop_below: float = DROP_BELOW,
) -> list[int]:
    """`words`: word number -> text, in reading order. Citations of only unknown numbers come back
    unchanged for the validator to flag."""
    target = _squash(expected.split())
    known = [n for n in numbers if n in words]
    if not target or not known:
        return list(numbers)
    first, last = min(words), max(words)

    def score(candidate: Sequence[int]) -> float:
        text = _squash([words[n] for n in candidate])
        return SequenceMatcher(None, text, target).ratio()

    candidates: list[list[int]] = [sorted(set(known))]  # as cited: keeps a label wrapped over lines
    for start, end in _runs(known):
        for lo in range(max(first, start - radius), min(last, start + radius) + 1):
            for hi in range(max(lo, end - radius), min(last, end + radius) + 1):
                candidates.append(list(range(lo, hi + 1)))
    best = max(candidates, key=lambda c: (score(c), -len(c)))
    return best if score(best) >= drop_below else []


def search(lines: Sequence[Sequence[tuple[str, str]]], expected: str, label: str) -> list[str]:
    """Word IDs of the one run on the page that spells `expected`, for a value the model did not
    cite. `lines`: (word ID, text) per line in reading order. Several runs are narrowed to those on
    a line that also prints `label`; still several, or none, gives []."""
    target = _squash(expected.split())
    if not target:
        return []
    runs: list[tuple[int, list[str]]] = []
    for n, line in enumerate(lines):
        for start in range(len(line)):
            joined = ""
            for end in range(start, len(line)):
                joined += _squash([line[end][1]])
                if joined == target:
                    runs.append((n, [wid for wid, _ in line[start : end + 1]]))
                if not target.startswith(joined):
                    break
    if len(runs) > 1:
        wanted = _squash(label.split())
        runs = [r for r in runs if wanted and wanted in _squash([t for _, t in lines[r[0]]])]
    return runs[0][1] if len(runs) == 1 else []
