import io
import shutil
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from soil_report_extraction.ingest import (
    CorruptFile,
    EncryptedPdf,
    FileKind,
    FileTooLarge,
    ImageTooLarge,
    ImageTooSmall,
    IngestLimits,
    TooManyPages,
    UnsupportedFileType,
    as_pdf,
    ingest_bytes,
    ingest_path,
    words_by_id,
)
from soil_report_extraction.ingest.layout import build_page
from soil_report_extraction.ingest.models import RawWord

# builders


def make_pdf(rows: Sequence[tuple[float, float, str]], pages: int = 1, rotation: int = 0) -> bytes:
    document = pymupdf.open()
    for _ in range(pages):
        page = document.new_page(width=595, height=842)
        for x, y, text in rows:
            page.insert_text((x, y), text, fontsize=11)
        page.set_rotation(rotation)
    return document.tobytes()


def make_image(fmt: str = "PNG", size: tuple[int, int] = (800, 600), text: str = "") -> bytes:
    image = Image.new("RGB", size, "white")
    if text:
        ImageDraw.Draw(image).text((60, 80), text, fill="black", font=ImageFont.load_default(48))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def png_with_fake_size(width: int, height: int) -> bytes:
    """A small valid PNG whose header claims a huge size (decompression bomb shape)."""
    data = bytearray(make_image("PNG", (600, 600)))
    ihdr = struct.pack(">II", width, height) + bytes(data[24:29])
    data[16:29] = ihdr
    data[29:33] = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    return bytes(data)


def make_scan(size: tuple[int, int] = (1200, 600), text: str = "") -> bytes:
    """A scanned report: one PDF page holding only an image, no text layer."""
    picture = make_image("PNG", size, text)
    document = pymupdf.open()
    page = document.new_page(width=size[0] * 0.5, height=size[1] * 0.5)
    page.insert_image(page.rect, stream=picture)
    return document.tobytes()


TABLE: list[tuple[float, float, str]] = [
    (72, 100, "pH (water)"),
    (300, 100, "8,24"),
    (72, 130, "Organic matter %"),
    (300, 130, "2,6"),
]


# guard


def test_file_type_comes_from_content_not_name(tmp_path: Path) -> None:
    photo = tmp_path / "report.pdf"
    photo.write_bytes(make_image("JPEG"))
    assert len(ingest_path(photo).index.pages) == 1

    real = tmp_path / "report.png"
    real.write_bytes(make_pdf(TABLE))
    assert ingest_path(real).index.kind is FileKind.PDF

    with pytest.raises(UnsupportedFileType):
        ingest_bytes(b"GIF89a" + b"\0" * 100)


def test_size_is_checked_before_reading(tmp_path: Path) -> None:
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-" + b"\0" * 2000)
    with pytest.raises(FileTooLarge):
        ingest_path(big, limits=IngestLimits(max_file_bytes=1000))


def test_empty_file_is_rejected() -> None:
    with pytest.raises(UnsupportedFileType):
        ingest_bytes(b"")


# images


def test_decompression_bomb_is_rejected_before_decoding() -> None:
    with pytest.raises(ImageTooLarge):
        ingest_bytes(png_with_fake_size(30_000, 30_000))


def test_too_long_side_is_rejected() -> None:
    with pytest.raises(ImageTooLarge):
        ingest_bytes(make_image("PNG", (900, 600)), limits=IngestLimits(max_image_side=800))


def test_tiny_image_is_rejected() -> None:
    with pytest.raises(ImageTooSmall):
        ingest_bytes(make_image("PNG", (300, 200)))


def test_truncated_jpeg_is_rejected() -> None:
    data = make_image("JPEG", (800, 600), "pH 8,24")
    with pytest.raises(CorruptFile):
        ingest_bytes(data[: len(data) // 2])


def test_image_becomes_one_pdf_page_with_exif_rotation() -> None:
    image = Image.new("RGB", (800, 600), "white")
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees when displayed
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    pdf = as_pdf(buffer.getvalue())
    assert pdf.startswith(b"%PDF-") and as_pdf(buffer.getvalue()) == pdf
    page = ingest_bytes(pdf).index.pages[0]
    assert page.width < page.height and page.text_source == "none"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_image_ocr_finds_words() -> None:
    from soil_report_extraction.ingest import TesseractOcr

    result = ingest_bytes(make_image("PNG", (1200, 600), "pH 8,24"), ocr=TesseractOcr(("eng",)))
    page = result.index.pages[0]
    assert page.text_source == "ocr"
    assert "8,24" in [word.text for word in page.words]


# scanned pdfs


def test_scan_without_ocr_has_no_words_but_a_render() -> None:
    result = ingest_bytes(make_scan((3000, 2000)))
    page = result.index.pages[0]
    assert page.text_source == "none" and page.words == ()
    assert max(result.images[0].width, result.images[0].height) == 2000


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_scan_ocr_finds_words() -> None:
    from soil_report_extraction.ingest import TesseractOcr

    result = ingest_bytes(make_scan((1200, 600), "pH 8,24"), ocr=TesseractOcr(("eng",)))
    page = result.index.pages[0]
    assert page.text_source == "ocr"
    assert "8,24" in [word.text for word in page.words]
    assert all(word.conf is not None and 0 <= word.conf <= 1 for word in page.words)


# pdf


def test_pdf_words_get_ids_lines_and_boxes() -> None:
    result = ingest_bytes(make_pdf(TABLE))
    page = result.index.pages[0]
    assert page.text_source == "pdf_text"
    assert [w.text for w in page.words] == [
        "pH",
        "(water)",
        "8,24",
        "Organic",
        "matter",
        "%",
        "2,6",
    ]
    assert [w.id for w in page.words][:3] == ["p1_w1", "p1_w2", "p1_w3"]
    assert len(page.lines) == 2
    assert page.lines[0].word_ids == ("p1_w1", "p1_w2", "p1_w3")
    value = words_by_id(result.index)["p1_w3"]
    assert 300 / 595 - 0.01 < value.bbox[0] < 300 / 595 + 0.01


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_word_boxes_match_the_rendered_page(rotation: int) -> None:
    result = ingest_bytes(make_pdf(TABLE, rotation=rotation))
    word = next(w for w in result.index.pages[0].words if w.text == "8,24")
    render = Image.open(io.BytesIO(result.images[0].png)).convert("L")
    x1, y1, x2, y2 = word.bbox
    crop = render.crop(
        (
            int(x1 * render.width),
            int(y1 * render.height),
            int(x2 * render.width) + 1,
            int(y2 * render.height) + 1,
        )
    )
    darkest = crop.getextrema()[0]
    assert isinstance(darkest, int) and darkest < 128, "no ink under the word box"


def test_page_limit() -> None:
    with pytest.raises(TooManyPages):
        ingest_bytes(make_pdf(TABLE, pages=3), limits=IngestLimits(max_pages=2))


def test_encrypted_pdf_is_rejected() -> None:
    document = pymupdf.open(stream=make_pdf(TABLE), filetype="pdf")
    data = document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(EncryptedPdf):
        ingest_bytes(data)


def test_broken_pdf_is_rejected() -> None:
    with pytest.raises(CorruptFile):
        ingest_bytes(b"%PDF-1.7\n this is not a pdf")


def test_empty_pdf_page_without_ocr_has_no_words() -> None:
    page = ingest_bytes(make_pdf([])).index.pages[0]
    assert page.text_source == "none"


def test_render_is_capped_for_huge_pages() -> None:
    document = pymupdf.open()
    document.new_page(width=14400, height=14400)  # the PDF maximum, 200 x 200 inches
    result = ingest_bytes(document.tobytes())
    assert result.images[0].width == 2000


# layout


def test_rows_join_labels_and_values_from_separate_blocks() -> None:
    words = [
        RawWord("8,24", (0.6, 0.101, 0.65, 0.12)),
        RawWord("pH", (0.1, 0.1, 0.15, 0.12)),
        RawWord("2,6", (0.6, 0.15, 0.65, 0.17)),
        RawWord("OM", (0.1, 0.152, 0.15, 0.171)),
    ]
    page = build_page(1, words, 595, 842, "pdf_text")
    assert [line.word_ids for line in page.lines] == [("p1_w1", "p1_w2"), ("p1_w3", "p1_w4")]
    assert [w.text for w in page.words] == ["pH", "8,24", "OM", "2,6"]


def test_rotated_margin_text_does_not_merge_rows() -> None:
    document = pymupdf.open(stream=make_pdf(TABLE), filetype="pdf")
    document[0].insert_text((560, 140), "Tree Fruit-1", fontsize=9, rotate=90)
    page = ingest_bytes(document.tobytes()).index.pages[0]
    texts = {w.id: w.text for w in page.words}
    lines = [[texts[i] for i in line.word_ids] for line in page.lines]
    assert ["pH", "(water)", "8,24"] in lines
    assert ["Organic", "matter", "%", "2,6"] in lines


def test_non_upright_words_are_their_own_lines() -> None:
    words = [
        RawWord("pH", (0.1, 0.1, 0.15, 0.12)),
        RawWord("8,24", (0.6, 0.1, 0.65, 0.12)),
        RawWord("Tree", (0.9, 0.05, 0.92, 0.3), upright=False),
        RawWord("OM", (0.1, 0.15, 0.15, 0.17)),
        RawWord("2,6", (0.6, 0.15, 0.65, 0.17)),
    ]
    page = build_page(1, words, 595, 842, "pdf_text")
    texts = {w.id: w.text for w in page.words}
    assert [[texts[i] for i in line.word_ids] for line in page.lines] == [
        ["Tree"],
        ["pH", "8,24"],
        ["OM", "2,6"],
    ]


def test_broken_space_glyphs_split_words() -> None:
    from soil_report_extraction.ingest.models import RawWord
    from soil_report_extraction.ingest.pdf import clean_words

    words, found = clean_words([RawWord(text="SOIL�TEST\x03", bbox=(0.1, 0.2, 0.5, 0.3))])
    assert found and [w.text for w in words] == ["SOIL", "TEST"]
    assert words[0].bbox == pytest.approx((0.1, 0.2, 0.26, 0.3))
    assert words[1].bbox == pytest.approx((0.3, 0.2, 0.46, 0.3))
    assert clean_words([RawWord(text="8,24", bbox=(0, 0, 1, 1))])[1] is False


def test_text_layer_confirmed_by_ocr() -> None:
    from soil_report_extraction.ingest.models import RawWord
    from soil_report_extraction.ingest.pdf import confirmed

    def words(*texts: str) -> list[RawWord]:
        return [RawWord(text=t, bbox=(0, 0, 1, 1)) for t in texts]

    ocr = words("Potassium", "440", "ppm", "SO]L")
    assert confirmed(words("Potassium", "ppm", "440", "SOIL"), ocr) == 0.75
    assert confirmed(words("Srwdvvlxp", "ssp", "773"), ocr) == 0.0


def test_rapidocr_reads_a_photo_of_values() -> None:
    pytest.importorskip("rapidocr")
    from PIL import Image, ImageDraw, ImageFont

    from soil_report_extraction.ingest import RapidOcr

    picture = Image.new("RGB", (1200, 400), "white")
    font = ImageFont.load_default(size=48)
    ImageDraw.Draw(picture).text((60, 150), "Potassium K mg/kg 179", fill="black", font=font)
    words = RapidOcr().read(picture)
    assert {"Potassium", "179"} <= {w.text for w in words}
    value = next(w for w in words if w.text == "179")
    assert 0.3 < value.bbox[0] < value.bbox[2] < 1.0 and value.conf is not None
