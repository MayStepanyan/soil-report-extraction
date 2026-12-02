"""OCR behind a small interface, so engines can be swapped and compared."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from PIL import Image

from soil_report_extraction.ingest.models import RawWord

DEFAULT_LANGUAGES = ("eng", "ita", "rus", "hye", "deu", "fra", "spa", "nld")


class OcrEngine(Protocol):
    name: str

    def read(self, image: Image.Image) -> list[RawWord]:
        """Words with boxes normalised to the image (0-1, top-left) and confidence 0-1."""
        ...


def default_ocr() -> OcrEngine | None:
    """RapidOCR when installed, else Tesseract, else None."""
    for engine in (RapidOcr, TesseractOcr):
        try:
            return engine()
        except (ImportError, OSError, RuntimeError):
            continue
    return None


class RapidOcr:
    """RapidOCR on ONNX Runtime (`ocr` extra). Reads digits and Latin text far better than
    Tesseract on photos; its default model does not read Cyrillic or Armenian labels."""

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr import RapidOCR

        self._engine = RapidOCR(params={"Global.log_level": "error"})

    def read(self, image: Image.Image) -> list[RawWord]:
        import numpy as np

        result = self._engine(np.asarray(image.convert("RGB")), return_word_box=True)
        width, height = image.size
        words: list[RawWord] = []
        lines: Any = getattr(result, "word_results", None) or ()
        for line in lines:
            for text, score, points in line:
                if not str(text).strip():
                    continue
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                bbox = (
                    max(0.0, min(xs) / width),
                    max(0.0, min(ys) / height),
                    min(1.0, max(xs) / width),
                    min(1.0, max(ys) / height),
                )
                words.append(RawWord(text=str(text).strip(), bbox=bbox, conf=float(score)))
        return words


class TesseractOcr:
    """Tesseract via pytesseract (`ocr` extra). Uses the wanted languages that are installed."""

    name = "tesseract"

    def __init__(self, languages: Sequence[str] = DEFAULT_LANGUAGES, psm: int = 3) -> None:
        import pytesseract

        installed = set(pytesseract.get_languages(config=""))
        chosen = [lang for lang in languages if lang in installed]
        if not chosen:
            raise RuntimeError(f"none of the OCR languages {list(languages)} are installed")
        self.languages = "+".join(chosen)
        self.psm = psm

    def read(self, image: Image.Image) -> list[RawWord]:
        import pytesseract

        data = pytesseract.image_to_data(
            image,
            lang=self.languages,
            config=f"--psm {self.psm}",
            output_type=pytesseract.Output.DICT,
        )
        width, height = image.size
        words: list[RawWord] = []
        for text, conf, left, top, w, h in zip(
            data["text"],
            data["conf"],
            data["left"],
            data["top"],
            data["width"],
            data["height"],
            strict=True,
        ):
            confidence = float(conf)
            if not str(text).strip() or confidence < 0:
                continue
            bbox = (
                max(0.0, left / width),
                max(0.0, top / height),
                min(1.0, (left + w) / width),
                min(1.0, (top + h) / height),
            )
            words.append(RawWord(text=str(text).strip(), bbox=bbox, conf=confidence / 100))
        return words
