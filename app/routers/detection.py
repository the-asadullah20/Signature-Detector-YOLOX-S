from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
import io
from app.services.detector import detector_service
from app.config import settings
from app.monitoring import REQUEST_COUNT, check_data_drift

router = APIRouter()


@router.post("/detect", summary="Detect signature in an uploaded image")
async def detect_signature(
    file: UploadFile = File(
        ..., description="Image file (PNG, JPEG, etc.) to scan for signatures"
    )
):
    # Read the uploaded file bytes
    try:
        contents = await file.read()
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect", status="400").inc()
        raise HTTPException(
            status_code=400, detail=f"Could not read uploaded file: {str(e)}"
        )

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

        return results
    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/detect", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))
