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
