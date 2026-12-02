"""Is the upload a soil lab report, and where are its documents? Text rules first, free; then one
segmentation call that finds the documents and their page ranges. Other documents stop early."""

from __future__ import annotations

from dataclasses import dataclass, field

from soil_report_extraction.classify.rules import RuleResult, Verdict, classify_text
from soil_report_extraction.classify.segment import SEGMENT_PROMPT_VERSION, segment_with_model
from soil_report_extraction.extract.client import LLMClient, LLMResponse
from soil_report_extraction.extract.llm_schema import (
    DocumentType,
    SegmentDocument,
    documents_by_page,
)
from soil_report_extraction.ingest import Ingested

__all__ = [
    "SEGMENT_PROMPT_VERSION",
    "Classification",
    "RuleResult",
    "Verdict",
    "classify",
    "classify_text",
]


@dataclass(frozen=True)
class Classification:
    """Whether the file holds a soil report, who decided, and each page's document."""

    is_soil: bool
    decided_by: str  # "rules", "model", or "default" (no usable model answer)
    rules: RuleResult
    documents: tuple[SegmentDocument, ...] = ()
    pages: dict[int, SegmentDocument] = field(default_factory=dict)  # page -> its document
    response: LLMResponse | None = None
    error: str | None = None

    @property
    def reason(self) -> str:
        if self.decided_by == "model":
            kinds = ", ".join(
                f"{d.document_type} (pages {d.first_page}-{d.last_page})" for d in self.documents
            )
            return f"model found: {kinds}"
        if self.decided_by == "default":
            why = f": {self.error}" if self.error else ""
            return f"no model answer{why}; treated as one soil report"
        return f"rules: {self.rules.verdict} ({self.rules.reason})"

    def soil_pages(self, pages: int) -> list[int]:
        """Pages of soil reports; every page when there is no segmentation."""
        if not self.pages:
            return list(range(1, pages + 1))
        return [p for p, d in sorted(self.pages.items()) if d.document_type is DocumentType.SOIL]

    def as_dict(self) -> dict[str, object]:
        return {
            "is_soil": self.is_soil,
            "decided_by": self.decided_by,
            "documents": [d.model_dump(mode="json") for d in self.documents],
            "rules": {
                "verdict": self.rules.verdict,
                "words": self.rules.words,
                "soil_hits": self.rules.soil_hits,
                "other_hits": self.rules.other_hits,
            },
            "reason": self.reason,
            "error": self.error,
        }


def classify(ingested: Ingested, client: LLMClient | None, pdf: bytes) -> Classification:
    """Text rules first; then, with a client, one segmentation call over the PDF."""
    text = " ".join(w.text for page in ingested.index.pages for w in page.words)
    rules = classify_text(text)
    if rules.verdict is Verdict.NOT_SOIL:
        return Classification(is_soil=False, decided_by="rules", rules=rules)
    if client is None:
        return Classification(is_soil=True, decided_by="default", rules=rules)
    answer, response, error = segment_with_model(ingested, client, pdf)
    if answer is None:
        return Classification(
            is_soil=True, decided_by="default", rules=rules, response=response, error=error
        )
    pages = documents_by_page(answer, len(ingested.index.pages))
    return Classification(
        is_soil=any(d.document_type is DocumentType.SOIL for d in pages.values()),
        decided_by="model",
        rules=rules,
        documents=tuple(answer.documents),
        pages=pages,
        response=response,
    )
