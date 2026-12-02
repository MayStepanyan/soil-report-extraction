"""Copy each public and validation run's outputs into results/<model>/<report>/; private reports
keep their metrics only. Plot names of the real public reports are blanked wherever they appear,
also where a model used one as a sample code (they name parcels).

uv run python scripts/collect_results.py RUNS_DIR results
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PUBLIC = ("data/val/gold/manifest.jsonl", "data/real/gold/manifest.jsonl")
FILES = ("proposal.json", "extraction.json", "eval.json")


def _plot_names(run: Path) -> set[str]:
    """Plot names the model read, from the run's draft (before any checks)."""
    draft = json.loads((run / "draft.json").read_text(encoding="utf-8"))
    return {s["field_or_plot"]["raw"] for s in draft["samples"] if s.get("field_or_plot")}


def _blank_plots(folder: Path, names: set[str]) -> None:
    for file, key in (("extraction.json", "field_or_plot"), ("proposal.json", "plot")):
        path = folder / file
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for sample in data["samples"]:
                sample[key] = None
            text = json.dumps(data, ensure_ascii=False, indent=1)
            for name in names:
                text = text.replace(json.dumps(name, ensure_ascii=False)[1:-1], "[plot]")
            path.write_text(text, encoding="utf-8")


def main(runs: Path, out: Path) -> None:
    names, real = {}, set()
    for manifest in PUBLIC:
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            names[entry["sha256"]] = entry["name"]
            if entry["tags"].get("source") == "real":
                real.add(entry["sha256"])
    copied = 0
    for meta_path in sorted(runs.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        name = names.get(meta["sha256"])
        if name is None or meta.get("status") != "ok":
            continue
        target = out / meta["model"] / name
        target.mkdir(parents=True, exist_ok=True)
        for file in FILES:
            if (meta_path.parent / file).exists():
                shutil.copy(meta_path.parent / file, target / file)
        if meta["sha256"] in real:
            _blank_plots(target, _plot_names(meta_path.parent))
        copied += 1
    print(f"copied {copied} run(s) into {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
