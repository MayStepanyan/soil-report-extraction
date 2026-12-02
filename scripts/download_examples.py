"""Download the public reports listed in parsed_examples/SOURCES.md and check each against the
sha256 its gold was built from.

uv run python scripts/download_examples.py [OUT_DIR]
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

SOURCES = Path("parsed_examples/SOURCES.md")
MANIFEST = Path("data/real/gold/manifest.jsonl")


def reports() -> list[tuple[str, str]]:
    """(file name, URL) per row of the public reports table."""
    rows = []
    for line in SOURCES.read_text(encoding="utf-8").split("## Private reports")[0].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 2 and cells[1].endswith(".pdf") and cells[-1].startswith("http"):
            rows.append((cells[1], cells[-1]))
    return rows


def main(out: Path) -> int:
    expected = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        expected[Path(entry["source"]).name] = entry["sha256"]
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url in reports():
        target = out / name
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    target.write_bytes(response.read())
            except OSError as error:
                print(f"failed  {name}: {error}")
                failed += 1
                continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if name in expected and digest != expected[name]:
            print(f"changed {name}: the lab's file differs from the one the gold was built from")
            failed += 1
        else:
            print(f"ok      {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCES.parent))
