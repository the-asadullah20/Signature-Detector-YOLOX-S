from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from app.services.detector import detector_service
from app.config import settings

router = APIRouter()

@router.post("/detect", summary="Detect signature in an uploaded image")
async def detect_signature(
    file: UploadFile = File(..., description="Image file (PNG, JPEG, etc.) to scan for signatures")
):
    # Read the uploaded file bytes
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {str(e)}")
        
    # Execute detection
    try:
        results = detector_service.detect(
            image_bytes=contents, 
            conf_threshold=settings.DEFAULT_CONF_THRESHOLD, 
            iou_threshold=settings.DEFAULT_IOU_THRESHOLD
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
