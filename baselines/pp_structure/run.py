"""Baseline: PP-StructureV3 parses each page (layout, tables, OCR text boxes), one text-only
read call per page reads the parsed text, and values are grounded by matching their text against
the OCR words.

    uv run python run.py parse FILE...            # GPU; caches results in out/parsed/<sha256>/
    uv run python run.py extract FILE... --model anthropic:claude-haiku-5-5 --runs-dir RUNS
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from soil_report_extraction.extract import CachedClient, LLMError, LLMRequest, TextPart, make_client
from soil_report_extraction.extract.extractor import merge_drafts
from soil_report_extraction.extract.llm_schema import ReadReport, read_to_draft, response_schema
from soil_report_extraction.extract.pricing import usage_summary
from soil_report_extraction.extract.prompt import PROMPT_VERSION, system_prompt
from soil_report_extraction.ingest import Ingested, ingest_path
from soil_report_extraction.ingest.layout import build_page
from soil_report_extraction.ingest.models import DocumentIndex, RawWord
from soil_report_extraction.runs import RunStore
from soil_report_extraction.schema import (
    Approach,
    Grounding,
    MetadataDraft,
    ReportDraft,
    RunInfo,
    Status,
)
from soil_report_extraction.validate import assemble

PARSED = Path(__file__).parent / "out" / "parsed"
HEADER_LINES = 25


# parse


def parse(files: list[Path], lang: str | None) -> None:
    from paddleocr import PPStructureV3

    pipeline = PPStructureV3(
        device="gpu:0",
        lang=lang,  # picks the OCR model: "en", "ru", "es", ...; none reads Armenian
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,  # would move the text off the page image's coordinates
        use_seal_recognition=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
    )
    for path in files:
        ingested = ingest_path(path)
        folder = PARSED / ingested.index.sha256
        folder.mkdir(parents=True, exist_ok=True)
        for image in ingested.images:
            target = folder / f"p{image.page}.json"
            if target.exists():
                continue
            png = folder / f"p{image.page}.png"
            png.write_bytes(image.png)
            started = time.monotonic()
            (result,) = list(pipeline.predict(str(png)))
            res = result.json["res"]
            ocr = res["overall_ocr_res"]
            payload = {
                "width": image.width,
                "height": image.height,
                "seconds": round(time.monotonic() - started, 1),
                "blocks": [
                    {
                        "label": b.get("block_label"),
                        "bbox": [float(v) for v in b.get("block_bbox")],
                        "content": str(b.get("block_content") or ""),
                    }
                    for b in res["parsing_res_list"]
                ],
                "ocr": [
                    {"text": t, "box": [float(v) for v in box], "score": float(score)}
                    for t, box, score in zip(
                        ocr["rec_texts"], ocr["rec_boxes"], ocr["rec_scores"], strict=True
                    )
                ],
            }
            target.write_text(json.dumps(payload, ensure_ascii=False))
            print(
                f"parsed  {path.name} p{image.page}  {len(payload['blocks'])} blocks  "
                f"{len(payload['ocr'])} text boxes  {payload['seconds']}s"
            )


# parsed page -> text for the read call, OCR boxes -> words


def _strip(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def _text(blocks: list[dict[str, Any]]) -> str:
    """Blocks in reading order; tables one row per line, cells joined by " | "."""
    out: list[str] = []
    for block in blocks:
        content = block["content"]
        if "<table" in content:
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>", content, flags=re.S):
                cells = [_strip(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
                if any(cells):
                    out.append(" | ".join(cells))
        elif content.strip():
            out.append(content.strip())
        out.append("")
    return "\n".join(out).strip()


def _words(parsed: dict[str, Any]) -> list[RawWord]:
    """One OCR box holds a phrase; its words share the box by character count."""
    width, height = parsed["width"], parsed["height"]
    words: list[RawWord] = []
    for item in parsed["ocr"]:
        x1, y1, x2, y2 = item["box"]
        tokens = item["text"].split()
        total = sum(len(t) + 1 for t in tokens) - 1 or 1
        offset = 0
        for token in tokens:
            a = x1 + (x2 - x1) * offset / total
            offset += len(token)
            b = x1 + (x2 - x1) * offset / total
            offset += 1
            box = (a / width, y1 / height, max(b, a + 1) / width, max(y2, y1 + 1) / height)
            words.append(
                RawWord(
                    text=token, bbox=tuple(min(max(v, 0.0), 1.0) for v in box), conf=item["score"]
                )
            )  # type: ignore[arg-type]
    return words


def _index(ingested: Ingested) -> tuple[DocumentIndex, dict[int, str]]:
    folder = PARSED / ingested.index.sha256
    pages = []
    texts: dict[int, str] = {}
    for original in ingested.index.pages:
        parsed = json.loads((folder / f"p{original.number}.json").read_text())
        page = build_page(original.number, _words(parsed), parsed["width"], parsed["height"], "ocr")
        pages.append(page)
        texts[page.number] = _text(parsed["blocks"])
    return ingested.index.model_copy(update={"pages": tuple(pages)}), texts


# grounding by text match


def _norm(token: str) -> str:
    return token.strip(".,;:()[]{}\"'").lower()


class _Finder:
    def __init__(self, index: DocumentIndex) -> None:
        self.pages = {p.number: p for p in index.pages}
        self.used: set[str] = set()

    def find(self, page: int | None, text: str, near: str | None = None) -> Grounding:
        target = [_norm(t) for t in text.split() if _norm(t)]
        found = self.pages.get(page or 1)
        if not target or found is None:
            return Grounding()
        words = list(found.words)
        tokens = [_norm(w.text) for w in words]
        starts = [i for i in range(len(words)) if tokens[i : i + len(target)] == target]
        if not starts:
            return Grounding()
        near_tokens = {_norm(t) for t in (near or "").split() if len(_norm(t)) > 1}

        def rank(i: int) -> tuple[bool, bool, int]:
            ids = [w.id for w in words[i : i + len(target)]]
            line = words[i].line_id
            row = {tokens[j] for j, w in enumerate(words) if w.line_id == line}
            return (any(x in self.used for x in ids), not (near_tokens & row), i)

        best = min(starts, key=rank)
        ids = tuple(w.id for w in words[best : best + len(target)])
        self.used.update(ids)
        return Grounding(word_ids=ids)


def _ground(draft: ReportDraft, index: DocumentIndex) -> ReportDraft:
    finder = _Finder(index)

    def meta(item: MetadataDraft | None) -> MetadataDraft | None:
        if item is None:
            return None
        return item.model_copy(update={"grounding": finder.find(item.page, item.raw)})

    return draft.model_copy(
        update={
            "lab_name": meta(draft.lab_name),
            "report_id": meta(draft.report_id),
            "report_date": meta(draft.report_date),
            "samples": tuple(
                s.model_copy(update={"grounding": finder.find(s.page, s.sample_id)})
                for s in draft.samples
            ),
            "measurements": tuple(
                m.model_copy(
                    update={
                        "value": finder.find(m.page, m.raw_value, near=m.raw_label),
                        "label": finder.find(m.page, m.raw_label),
                    }
                )
                for m in draft.measurements
            ),
            "interpretations": tuple(
                i.model_copy(update={"grounding": finder.find(i.page, i.text)})
                for i in draft.interpretations
            ),
        }
    )


# extract


def extract(files: list[Path], spec: str, runs_dir: Path, cache_dir: Path) -> None:
    load_dotenv()
    provider, _, model = spec.partition(":")
    store = RunStore(runs_dir)
    for path in files:
        data = path.read_bytes()
        ingested = ingest_path(path)
        index, texts = _index(ingested)
        client = CachedClient(cache_dir, make_client(spec), max_calls=len(texts))
        started = time.monotonic()
        responses, parts, warnings, prompts = [], [], [], []
        header = "\n".join(texts.get(1, "").splitlines()[:HEADER_LINES])
        for number, text in texts.items():
            context = (
                [] if number == 1 else [TextPart("Context, first lines of page 1:\n" + header)]
            )
            request = LLMRequest(
                system=system_prompt(),
                parts=(
                    *context,
                    TextPart("Page text from a layout parser (tables as cells | cells):\n" + text),
                    TextPart(f"Return the JSON for page {number} of {len(texts)}."),
                ),
                response_schema=response_schema(ReadReport),
            )
            prompts.append(request)
            try:
                response = client.generate(request)
                responses.append(response)
                report = ReadReport.model_validate_json(response.text)
                parts.append(((number,), read_to_draft(report, number)))
            except (LLMError, ValueError) as error:
                warnings.append(f"page {number}: {str(error)[:300]}")
        latency = round(time.monotonic() - started, 2)
        run = store.new_run(path.name, index.sha256, Approach.PARSER.value)
        run.write_bytes(f"input.{index.kind.value}", data)
        for image in ingested.images:
            run.write_bytes(f"pages/p{image.page}.png", image.png)
        run.write_json("words.json", index)
        run.write_json(
            "response.json",
            [{"step": "read", "pages": [i + 1], "text": r.text} for i, r in enumerate(responses)],
        )
        meta: dict[str, Any] = {
            "source": path.name,
            "sha256": index.sha256,
            "kind": index.kind.value,
            "pages": len(index.pages),
            "approach": Approach.PARSER.value,
            "provider": provider,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "parser": "PP-StructureV3",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "usage": usage_summary(model, responses, latency),
        }
        if not parts:
            meta["status"] = "failed"
            run.write_json("meta.json", meta)
            print(f"failed  {path.name}: {'; '.join(warnings)}")
            continue
        draft = merge_drafts(parts)
        draft = _ground(draft, index).model_copy(update={"warnings": (*draft.warnings, *warnings)})
        run.write_json("draft.json", draft)
        info = RunInfo(
            approach=Approach.PARSER,
            model=spec,
            prompt_version=PROMPT_VERSION,
            created_at=datetime.now(UTC),
        )
        extraction = assemble(draft, index, info)
        run.write_json("extraction.json", extraction)
        meta["status"] = "ok"
        run.write_json("meta.json", meta)
        review = sum(m.status is Status.NEEDS_REVIEW for m in extraction.measurements)
        print(
            f"ok  {path.name}  {len(extraction.measurements)} measurements ({review} review)  {run.path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["parse", "extract"])
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--lang", help="parse: OCR language (default: Chinese/English/Japanese)")
    parser.add_argument("--model", default="anthropic:claude-haiku-5-5")
    parser.add_argument("--runs-dir", type=Path, default=Path("out/runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("out/llm_cache"))
    args = parser.parse_args()
    if args.step == "parse":
        parse(args.files, args.lang)
    else:
        extract(args.files, args.model, args.runs_dir, args.cache_dir)


if __name__ == "__main__":
    main()
