import base64
import io
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Response
from PIL import Image
from app.services.detector import detector_service
from app.config import settings
from app.monitoring import REQUEST_COUNT, check_data_drift

router = APIRouter()


def _is_pdf_upload(file: UploadFile, contents: bytes) -> bool:
    """Check whether an uploaded file is a PDF by header, filename, or content type."""
    if contents.lstrip().startswith(b"%PDF-"):
        return True
    if file.filename and file.filename.lower().endswith(".pdf"):
        return True
    if file.content_type == "application/pdf":
        return True
    return False


def _run_pdf_detection(contents: bytes, endpoint: str):
    """Execute PDF signature detection and record metrics/drift."""
    try:
        results = detector_service.detect_pdf(
            pdf_bytes=contents,
            conf_threshold=settings.DEFAULT_CONF_THRESHOLD,
            iou_threshold=settings.DEFAULT_IOU_THRESHOLD,
        )
    except ValueError as e:
        REQUEST_COUNT.labels(endpoint=endpoint, status="400").inc()
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        REQUEST_COUNT.labels(endpoint=endpoint, status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))

    REQUEST_COUNT.labels(endpoint=endpoint, status="200").inc()

    drift_detected = False
    for page in results["pages"]:
        w = page["image_size"]["width"]
        h = page["image_size"]["height"]
        aspect_ratio = w / h if h > 0 else 1.0
        if check_data_drift(aspect_ratio):
            drift_detected = True

    if drift_detected:
        results["drift_detected"] = True
        results["warning"] = "Data drift (aspect ratio shift) detected."

    return results


@router.post("/detect", summary="Detect signature in an uploaded image or PDF")
async def detect_signature(
    file: UploadFile = File(
        ..., description="Image (PNG, JPEG, etc.) or PDF file to scan for signatures"
    ),
    return_image: bool = Query(
        False,
        description=(
            "If true and signatures are found, return the actual uploaded image "
            "(or signed PDF pages) with bounding boxes drawn instead of JSON."
        ),
    ),
    include_base64: bool = Query(False, include_in_schema=False),
):
    # Read the uploaded file bytes
    try:
        contents = await file.read()
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect", status="400").inc()
        raise HTTPException(
            status_code=400, detail=f"Could not read uploaded file: {str(e)}"
        )

    if _is_pdf_upload(file, contents):
        if return_image:
            try:
                annotated_pdf, pdf_results = detector_service.annotate_pdf(
                    pdf_bytes=contents,
                    conf_threshold=settings.DEFAULT_CONF_THRESHOLD,
                    iou_threshold=settings.DEFAULT_IOU_THRESHOLD,
                )
                REQUEST_COUNT.labels(endpoint="/detect", status="200").inc()
                if annotated_pdf is None:
                    return pdf_results
                return Response(
                    content=annotated_pdf,
                    media_type="application/pdf",
                    headers={
                        "Content-Disposition": 'inline; filename="signed_pages.pdf"'
                    },
                )
            except ValueError as e:
                REQUEST_COUNT.labels(endpoint="/detect", status="400").inc()
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                REQUEST_COUNT.labels(endpoint="/detect", status="500").inc()
                raise HTTPException(status_code=500, detail=str(e))
        pdf_results = _run_pdf_detection(contents, endpoint="/detect")
        if not include_base64:
            for p in pdf_results.get("pages", []):
                p.pop("annotated_image_base64", None)
        return pdf_results

    # Calculate aspect ratio of the uploaded image
    try:
        img = Image.open(io.BytesIO(contents))
        w, h = img.size
        aspect_ratio = w / h if h > 0 else 1.0
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect", status="400").inc()
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    # Execute detection
    try:
        results = detector_service.detect(
            image_bytes=contents,
            conf_threshold=settings.DEFAULT_CONF_THRESHOLD,
            iou_threshold=settings.DEFAULT_IOU_THRESHOLD,
        )
        REQUEST_COUNT.labels(endpoint="/detect", status="200").inc()

        # Check aspect ratio drift
        drift_detected = check_data_drift(aspect_ratio)
        if drift_detected:
            results["drift_detected"] = True
            results["warning"] = "Data drift (aspect ratio shift) detected."

        if return_image and results["has_signature"]:
            img_bytes = base64.b64decode(results["annotated_image_base64"])
            return Response(content=img_bytes, media_type="image/png")

        if not include_base64:
            results.pop("annotated_image_base64", None)

        return results
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/detect/pdf",
    summary="Detect signatures across all pages of an uploaded PDF",
)
async def detect_signature_pdf(
    file: UploadFile = File(..., description="PDF file to scan for signatures"),
    return_pdf: bool = Query(
        False,
        description="If true and signatures are found, return a PDF with only the signed pages and bounding boxes drawn.",
    ),
    include_base64: bool = Query(False, include_in_schema=False),
):
    try:
        contents = await file.read()
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect/pdf", status="400").inc()
        raise HTTPException(
            status_code=400, detail=f"Could not read uploaded file: {str(e)}"
        )

    if return_pdf:
        try:
            annotated_pdf, pdf_results = detector_service.annotate_pdf(
                pdf_bytes=contents,
                conf_threshold=settings.DEFAULT_CONF_THRESHOLD,
                iou_threshold=settings.DEFAULT_IOU_THRESHOLD,
            )
            REQUEST_COUNT.labels(endpoint="/detect/pdf", status="200").inc()
            if annotated_pdf is None:
                return pdf_results
            return Response(
                content=annotated_pdf,
                media_type="application/pdf",
                headers={"Content-Disposition": 'inline; filename="signed_pages.pdf"'},
            )
        except ValueError as e:
            REQUEST_COUNT.labels(endpoint="/detect/pdf", status="400").inc()
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            REQUEST_COUNT.labels(endpoint="/detect/pdf", status="500").inc()
            raise HTTPException(status_code=500, detail=str(e))

    pdf_results = _run_pdf_detection(contents, endpoint="/detect/pdf")
    if not include_base64:
        for p in pdf_results.get("pages", []):
            p.pop("annotated_image_base64", None)
    return pdf_results
