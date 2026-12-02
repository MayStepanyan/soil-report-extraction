"""Run store: one folder per run with everything needed to debug it.

runs/{run_id}/
  meta.json           status, model, prompt version, tokens, cost, counts, error
  input.pdf
  pages/p{n}.png      the images the model saw
  words.json          page index (word IDs and boxes)
  classification.json text rules and segmentation
  prompt.txt          prompts (images as placeholders)
  response.json       raw model answers
  draft.json          merged draft, before checks
  extraction.json     final output
  proposal.json       what the backend receives (`export.py`)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class RunDir:
    """One run folder."""

    path: Path

    @property
    def run_id(self) -> str:
        return self.path.name

    def write_json(self, name: str, data: BaseModel | dict[str, Any] | list[Any]) -> None:
        if isinstance(data, BaseModel):
            text = data.model_dump_json(indent=1)
        else:
            text = json.dumps(data, ensure_ascii=False, indent=1, default=str)
        (self.path / name).write_text(text, encoding="utf-8")

    def write_text(self, name: str, text: str) -> None:
        (self.path / name).write_text(text, encoding="utf-8")

    def write_bytes(self, name: str, data: bytes) -> None:
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def read_json(self, name: str) -> Any:
        return json.loads((self.path / name).read_text(encoding="utf-8"))

    def has(self, name: str) -> bool:
        return (self.path / name).exists()


class RunStore:
    """Run folders under `root`, newest first."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def new_run(self, source_name: str, sha256: str, approach: str) -> RunDir:
        """A new, empty run folder."""
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        stem = _UNSAFE.sub("-", Path(source_name).stem)[:40].strip("-") or "report"
        base = f"{stamp}_{stem}_{approach}_{sha256[:8]}"
        path = self.root / base
        suffix = 1
        while path.exists():
            suffix += 1
            path = self.root / f"{base}-{suffix}"
        path.mkdir(parents=True)
        return RunDir(path)

    def get(self, run_id: str) -> RunDir | None:
        """The run, or None for an unknown or unsafe id."""
        if not run_id or _UNSAFE.search(run_id) or run_id.startswith("."):
            return None
        path = self.root / run_id
        return RunDir(path) if (path / "meta.json").is_file() else None

    def list(self) -> list[RunDir]:
        """Every run, newest first."""
        if not self.root.is_dir():
            return []
        runs = [RunDir(p) for p in self.root.iterdir() if (p / "meta.json").is_file()]
        return sorted(runs, key=lambda run: run.run_id, reverse=True)
