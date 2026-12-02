"""Blank some values of a gold PDF: remove them from the page (text layer too), print "-" in
some of the emptied cells, and drop them from the gold.

uv run python scripts/blank_values.py REPORT.pdf GOLD.json OUT.pdf OUT_GOLD.json [COUNT]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pymupdf

SEED = 11
DASH_EVERY = 2  # every second blanked cell gets a dash, the rest stay empty


def main(pdf: Path, gold: Path, out_pdf: Path, out_gold: Path, count: int = 6) -> None:
    record = json.loads(gold.read_text(encoding="utf-8"))
    document = pymupdf.open(pdf)
    candidates = [m for m in record["measurements"] if m.get("evidence")]
    chosen = random.Random(SEED).sample(candidates, min(count, len(candidates)))
    for n, m in enumerate(chosen):
        page = document[m["evidence"]["page"] - 1]
        x1, y1, x2, y2 = m["evidence"]["bbox"]
        w, h = page.rect.width, page.rect.height
        rect = pymupdf.Rect(x1 * w - 1, y1 * h - 1, x2 * w + 1, y2 * h + 1)
        page.add_redact_annot(rect, fill=(1, 1, 1))
        page.apply_redactions()
        if n % DASH_EVERY == 0:
            size = max(6.0, rect.height * 0.8)
            page.insert_text((rect.x0 + 1, rect.y1 - rect.height * 0.2), "-", fontsize=size)
    blanked = {m["id"] for m in chosen}
    record["measurements"] = [m for m in record["measurements"] if m["id"] not in blanked]
    document.save(out_pdf, garbage=3, deflate=True)
    out_gold.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"blanked {len(blanked)} value(s): {sorted(blanked)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(Path(a) for a in args[:4]), *(int(a) for a in args[4:5]))
