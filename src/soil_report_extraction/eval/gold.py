"""Gold set: hand-checked or synthetic `ReportExtraction` files plus a manifest.

gold/
  manifest.jsonl     {"name", "gold", "sha256", "source", "tags": {...}} per report
  <name>.json        ReportExtraction with run.approach = "gold"

Runs find their gold by the sha256 of the input file, so renaming a report changes nothing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from soil_report_extraction.schema import (
    Approach,
    Measurement,
    ReportExtraction,
    RunInfo,
    Status,
)

MANIFEST = "manifest.jsonl"


@dataclass(frozen=True)
class GoldEntry:
    """One gold report in the manifest."""

    name: str
    path: Path
    sha256: str
    source: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    def load(self) -> ReportExtraction:
        return ReportExtraction.model_validate_json(self.path.read_text(encoding="utf-8"))


class GoldSet:
    """Gold reports in a folder, found by the sha256 of their input file."""

    def __init__(self, root: Path, entries: list[GoldEntry]) -> None:
        self.root = root
        self.entries = entries
        self._by_sha = {entry.sha256: entry for entry in entries}

    @classmethod
    def load_many(cls, roots: Sequence[Path] | Path) -> GoldSet:
        """Several gold folders read as one (e.g. synthetic and real); for reading only."""
        if isinstance(roots, Path):
            return cls.load(roots)
        sets = [cls.load(root) for root in roots]
        merged = cls(sets[0].root if sets else Path("."), [e for s in sets for e in s.entries])
        return merged

    @classmethod
    def load(cls, root: Path) -> GoldSet:
        manifest = root / MANIFEST
        entries: list[GoldEntry] = []
        if manifest.is_file():
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                entries.append(
                    GoldEntry(
                        name=item["name"],
                        path=root / item["gold"],
                        sha256=item["sha256"],
                        source=item.get("source", ""),
                        tags={k: str(v) for k, v in item.get("tags", {}).items()},
                    )
                )
        return cls(root, entries)

    def for_sha(self, sha256: str) -> GoldEntry | None:
        """The gold for this input file, if any."""
        return self._by_sha.get(sha256)

    def add(
        self,
        name: str,
        gold: ReportExtraction,
        sha256: str,
        *,
        source: str = "",
        tags: dict[str, str] | None = None,
    ) -> GoldEntry:
        """Write `<name>.json` and (re)place its manifest line."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{name}.json"
        path.write_text(gold.model_dump_json(indent=1, exclude_none=True), encoding="utf-8")
        entry = GoldEntry(name=name, path=path, sha256=sha256, source=source, tags=tags or {})
        self.entries = [e for e in self.entries if e.name != name and e.sha256 != sha256]
        self.entries.append(entry)
        self._by_sha = {e.sha256: e for e in self.entries}
        lines = [
            json.dumps(
                {
                    "name": e.name,
                    "gold": e.path.name,
                    "sha256": e.sha256,
                    "source": e.source,
                    "tags": e.tags,
                },
                ensure_ascii=False,
            )
            for e in sorted(self.entries, key=lambda e: e.name)
        ]
        (self.root / MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return entry


def as_gold(extraction: ReportExtraction) -> ReportExtraction:
    """A pipeline output turned into a gold draft to correct by hand: checks and scores dropped."""

    def clean(m: Measurement) -> Measurement:
        return m.model_copy(update={"checks": (), "status": Status.PROPOSED, "confidence": 1.0})

    return extraction.model_copy(
        update={
            "run": RunInfo(approach=Approach.GOLD),
            "measurements": tuple(clean(m) for m in extraction.measurements),
            "warnings": (),
        }
    )
