import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from soil_report_extraction.api import ServerConfig, create_app  # noqa: E402
from soil_report_extraction.ingest import IngestLimits  # noqa: E402
from tests.test_extract import FakeClient, read_answer, report_pdf  # noqa: E402


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    config = ServerConfig(runs_dir=tmp_path / "runs", cache_dir=tmp_path / "cache")
    return TestClient(create_app(config, client=FakeClient(json.dumps(read_answer()))))


def upload(client: TestClient, data: bytes, **form: str) -> dict[str, object]:
    response = client.post("/api/extract", files={"file": ("report.pdf", data)}, data=form)
    assert response.status_code == 200, response.text
    result: dict[str, object] = response.json()
    return result


def test_dashboard_and_health(client: TestClient) -> None:
    assert "Soil report extraction" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/config").json()["model"] == "fake:fake-1"


def test_extract_then_browse_the_run(client: TestClient) -> None:
    result = upload(client, report_pdf())
    assert result["status"] == "ok"
    run_id = str(result["run_id"])

    runs = client.get("/api/runs").json()
    assert [r["run_id"] for r in runs] == [run_id]
    detail = client.get(f"/api/runs/{run_id}").json()
    assert len(detail["extraction"]["measurements"]) == 2
    assert detail["words"]["pages"][0]["words"][0]["id"] == "p1_w1"

    page = client.get(f"/api/runs/{run_id}/pages/1.png")
    assert page.status_code == 200 and page.content.startswith(b"\x89PNG")
    assert "SYSTEM" in client.get(f"/api/runs/{run_id}/files/prompt.txt").text


def test_dry_run_upload(client: TestClient) -> None:
    result = upload(client, report_pdf(), dry_run="true")
    assert result["status"] == "dry_run"


def test_bad_requests(client: TestClient) -> None:
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/..%2Fetc").status_code == 404
    run_id = upload(client, report_pdf())["run_id"]
    assert client.get(f"/api/runs/{run_id}/files/secret.txt").status_code == 404
    assert client.get(f"/api/runs/{run_id}/pages/9.png").status_code == 404


def test_rejected_upload_reports_why(client: TestClient) -> None:
    result = upload(client, b"GIF89a not a report")
    assert result["status"] == "rejected" and result["run_id"] is None


def test_upload_size_limit(tmp_path: Path) -> None:
    config = ServerConfig(runs_dir=tmp_path, limits=IngestLimits(max_file_bytes=1024 * 1024))
    client = TestClient(create_app(config, client=FakeClient("{}")))
    big = b"%PDF-" + b"0" * (1024 * 1024 + 10)
    response = client.post("/api/extract", files={"file": ("big.pdf", big)})
    assert response.status_code == 413


def test_no_model_configured_needs_dry_run(tmp_path: Path) -> None:
    client = TestClient(create_app(ServerConfig(runs_dir=tmp_path)))
    response = client.post("/api/extract", files={"file": ("r.pdf", report_pdf())})
    assert response.status_code == 400


def test_upload_picks_its_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config = ServerConfig(
        runs_dir=tmp_path / "runs", cache_dir=tmp_path / "cache", model="gemini:x"
    )
    client = TestClient(create_app(config))
    body = client.get("/api/config").json()
    assert body["models"][0] == "gemini:x" and "anthropic:claude-haiku-5-5" in body["models"]

    response = client.post(
        "/api/extract",
        files={"file": ("r.pdf", report_pdf())},
        data={"model": "anthropic:claude-haiku-5-5"},
    )
    assert response.status_code == 503 and "ANTHROPIC_API_KEY" in response.text

    response = client.post(
        "/api/extract", files={"file": ("r.pdf", report_pdf())}, data={"model": "nonsense"}
    )
    assert response.status_code == 422


def test_vendored_react_is_served(client: TestClient) -> None:
    for name in ["react.production.min.js", "react-dom.production.min.js", "htm.umd.js"]:
        response = client.get(f"/static/vendor/{name}")
        assert response.status_code == 200 and len(response.content) > 1000


def test_crop_endpoint(client: TestClient) -> None:
    run_id = upload(client, report_pdf())["run_id"]
    words = client.get(f"/api/runs/{run_id}").json()["words"]["pages"][0]["words"]
    box = next(w["bbox"] for w in words if w["text"] == "8,24")
    response = client.get(
        f"/api/runs/{run_id}/crop", params={"page": 1, "box": ",".join(map(str, box)), "width": 400}
    )
    assert response.status_code == 200 and response.content.startswith(b"\x89PNG")
    assert (
        client.get(
            f"/api/runs/{run_id}/crop", params={"page": 1, "box": "0.5,0.5,0.1,0.1"}
        ).status_code
        == 422
    )
    assert (
        client.get(f"/api/runs/{run_id}/crop", params={"page": 9, "box": "0,0,1,1"}).status_code
        == 422
    )


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_crop_shows_the_word_on_rotated_pages(tmp_path: Path, rotation: int) -> None:
    import io

    import pymupdf
    from PIL import Image

    from soil_report_extraction.api.crop import render_crop
    from soil_report_extraction.pipeline import run_bytes
    from soil_report_extraction.runs import RunStore

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((300, 100), "8,24", fontsize=11)
    page.set_rotation(rotation)
    result = run_bytes(document.tobytes(), "r.pdf", client=None, store=RunStore(tmp_path))
    assert result.run is not None
    word = next(
        w for w in result.run.read_json("words.json")["pages"][0]["words"] if w["text"] == "8,24"
    )
    png = render_crop(result.run, 1, tuple(word["bbox"]), 300)
    darkest = Image.open(io.BytesIO(png)).convert("L").getextrema()[0]
    assert isinstance(darkest, int) and darkest < 128, "the crop should contain the word's ink"


def test_crop_from_a_scanned_pdf(tmp_path: Path) -> None:
    import io

    import pymupdf
    from PIL import Image, ImageDraw

    from soil_report_extraction.api.crop import render_crop
    from soil_report_extraction.pipeline import run_bytes
    from soil_report_extraction.runs import RunStore

    picture = Image.new("RGB", (1200, 900), "white")
    ImageDraw.Draw(picture).rectangle((600, 450, 700, 500), fill="black")
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    document = pymupdf.open()
    page = document.new_page(width=600, height=450)
    page.insert_image(page.rect, stream=buffer.getvalue())
    result = run_bytes(
        document.tobytes(),
        "scan.pdf",
        client=None,
        store=RunStore(tmp_path),
    )
    assert result.run is not None
    png = render_crop(result.run, 1, (0.5, 0.5, 0.6, 0.6), 480)
    crop = Image.open(io.BytesIO(png))
    assert crop.width == 480
    darkest = crop.convert("L").getextrema()[0]
    assert isinstance(darkest, int) and darkest < 50
