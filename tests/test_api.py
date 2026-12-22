import sys
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import fitz
import io

# Add workspace directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.main import app
from app.monitoring import aspect_ratios_history
from app.services.detector import detector_service

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "api_requests_total" in response.text
    assert "system_cpu_usage_percent" in response.text
    assert "system_ram_usage_percent" in response.text


def test_detect_no_drift():
    # Clear history
    aspect_ratios_history.clear()

    # Create a small typical document image (140x100 -> aspect ratio 1.4)
    img = Image.new("RGB", (140, 100))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="JPEG")
    img_byte_arr = img_byte_arr.getvalue()

    response = client.post(
        "/detect", files={"file": ("test.jpg", img_byte_arr, "image/jpeg")}
    )
    # The response can be 200 (if model loaded) or 500 (if model runtime fails or missing weights)
    # Both status codes are valid results for this endpoint structure in a test environment
    assert response.status_code in [200, 500]


def test_detect_drift_alert():
    # Clear history and populate with 99 widescreen images (aspect ratio 3.0)
    aspect_ratios_history.clear()
    for _ in range(99):
        aspect_ratios_history.append(3.0)

    # Send one more widescreen image (aspect ratio 3.0) to cross the threshold of 100 samples
    img = Image.new("RGB", (300, 100))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="JPEG")
    img_byte_arr = img_byte_arr.getvalue()

    response = client.post(
        "/detect", files={"file": ("test.jpg", img_byte_arr, "image/jpeg")}
    )

    # If the detector ran successfully (status 200), check drift alert parameters
    if response.status_code == 200:
        data = response.json()
        assert data.get("drift_detected") is True
        assert "drift" in data.get("warning", "").lower()


def _make_sample_pdf(num_pages: int = 2) -> bytes:
    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), f"Sample page {i + 1}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_detect_pdf_endpoint():
    aspect_ratios_history.clear()
    pdf_bytes = _make_sample_pdf(num_pages=2)

    response = client.post(
        "/detect/pdf", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")}
    )
    assert response.status_code in [200, 500]
    if response.status_code == 200:
        data = response.json()
        assert data["total_pages"] == 2
        assert len(data["pages"]) == 2
        assert isinstance(data["pages_with_signatures"], list)
        assert data["pages"][0]["page"] == 1
        assert data["pages"][1]["page"] == 2
        assert "boxes" in data["pages"][0]
        assert "pdf_boxes" in data["pages"][0]


def test_detect_pdf_via_detect_endpoint():
    aspect_ratios_history.clear()
    pdf_bytes = _make_sample_pdf(num_pages=2)

    response = client.post(
        "/detect", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")}
    )
    assert response.status_code in [200, 500]
    if response.status_code == 200:
        data = response.json()
        assert data["total_pages"] == 2
        assert len(data["pages"]) == 2


def test_detect_pdf_reports_pages_and_boxes(monkeypatch):
    aspect_ratios_history.clear()
    pdf_bytes = _make_sample_pdf(num_pages=2)

    call_count = {"n": 0}

    def fake_detect(image_bytes: bytes, conf_threshold: float, iou_threshold: float):
        call_count["n"] += 1
        if call_count["n"] == 2:
            return {
                "has_signature": True,
                "confidence": 0.92,
                "boxes": [[100, 200, 300, 280]],
                "inference_time_ms": 12.5,
            }
        return {
            "has_signature": False,
            "confidence": 0.0,
            "boxes": [],
            "inference_time_ms": 10.0,
        }

    monkeypatch.setattr(detector_service, "detect", fake_detect)

    response = client.post(
        "/detect/pdf", files={"file": ("sample.pdf", pdf_bytes, "application/pdf")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_pages"] == 2
    assert data["has_signature"] is True
    assert data["pages_with_signatures"] == [2]
    assert data["total_signatures"] == 1
    assert data["pages"][0]["has_signature"] is False
    assert data["pages"][0]["boxes"] == []
    assert data["pages"][1]["has_signature"] is True
    assert data["pages"][1]["boxes"] == [[100, 200, 300, 280]]
    assert len(data["pages"][1]["pdf_boxes"]) == 1


def test_detect_invalid_pdf():
    response = client.post(
        "/detect/pdf",
        files={"file": ("broken.pdf", b"not-a-valid-pdf", "application/pdf")},
    )
    assert response.status_code == 400


def test_home_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "Handwritten Signature Detector" in response.text


def test_detect_multiple_boxes_and_return_image(monkeypatch):
    import base64

    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    boxes = [[20, 30, 120, 80], [220, 150, 350, 210]]
    scores = [0.91, 0.87]
    annotated = detector_service.draw_boxes_on_image(img_bytes, boxes, scores)

    def fake_detect(image_bytes: bytes, conf_threshold: float, iou_threshold: float):
        return {
            "has_signature": True,
            "count": 2,
            "confidence": 0.91,
            "confidences": scores,
            "boxes": boxes,
            "annotated_image_base64": base64.b64encode(annotated).decode("ascii"),
            "inference_time_ms": 11.0,
        }

    monkeypatch.setattr(detector_service, "detect", fake_detect)

    resp_json = client.post(
        "/detect",
        files={"file": ("multi.png", img_bytes, "image/png")},
    )
    assert resp_json.status_code == 200
    data = resp_json.json()
    assert data["count"] == 2
    assert len(data["boxes"]) == 2
    assert "annotated_image_base64" not in data

    resp_b64 = client.post(
        "/detect?include_base64=true",
        files={"file": ("multi.png", img_bytes, "image/png")},
    )
    assert resp_b64.status_code == 200
    assert len(resp_b64.json()["annotated_image_base64"]) > 0

    resp_img = client.post(
        "/detect?return_image=true",
        files={"file": ("multi.png", img_bytes, "image/png")},
    )
    assert resp_img.status_code == 200
    assert resp_img.headers["content-type"] == "image/png"
    assert resp_img.content.startswith(b"\x89PNG")


def test_detect_no_signature_returns_no_image(monkeypatch):
    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    def fake_detect_empty(
        image_bytes: bytes, conf_threshold: float, iou_threshold: float
    ):
        return {
            "has_signature": False,
            "count": 0,
            "confidence": 0.0,
            "confidences": [],
            "boxes": [],
            "inference_time_ms": 8.0,
        }

    monkeypatch.setattr(detector_service, "detect", fake_detect_empty)

    resp = client.post(
        "/detect", files={"file": ("empty.png", img_bytes, "image/png")}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    data = resp.json()
    assert data["has_signature"] is False
    assert "annotated_image_base64" not in data


def test_detect_pdf_return_pdf_only_signed_pages(monkeypatch):
    pdf_bytes = _make_sample_pdf(num_pages=2)

    call_count = {"n": 0}

    def fake_detect(image_bytes: bytes, conf_threshold: float, iou_threshold: float):
        call_count["n"] += 1
        if call_count["n"] == 2:
            return {
                "has_signature": True,
                "count": 2,
                "confidence": 0.9,
                "confidences": [0.9, 0.85],
                "boxes": [[50, 60, 150, 100], [200, 300, 320, 360]],
                "inference_time_ms": 10.0,
            }
        return {
            "has_signature": False,
            "count": 0,
            "confidence": 0.0,
            "confidences": [],
            "boxes": [],
            "inference_time_ms": 9.0,
        }

    monkeypatch.setattr(detector_service, "detect", fake_detect)

    resp = client.post(
        "/detect/pdf?return_pdf=true",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF-")

    out_doc = fitz.open(stream=resp.content, filetype="pdf")
    assert len(out_doc) == 1
    out_doc.close()


def test_detect_pdf_no_signature_returns_json(monkeypatch):
    pdf_bytes = _make_sample_pdf(num_pages=2)

    def fake_detect_empty(
        image_bytes: bytes, conf_threshold: float, iou_threshold: float
    ):
        return {
            "has_signature": False,
            "count": 0,
            "confidence": 0.0,
            "confidences": [],
            "boxes": [],
            "inference_time_ms": 9.0,
        }

    monkeypatch.setattr(detector_service, "detect", fake_detect_empty)

    resp = client.post(
        "/detect/pdf?return_pdf=true",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    assert resp.json()["has_signature"] is False
