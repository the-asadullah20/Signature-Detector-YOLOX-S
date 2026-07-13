from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.routers import detection

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Minimal, ultra-fast API for detecting signatures in images using YOLOX-S and ONNX Runtime."
)

# Enable CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the detection endpoints
app.include_router(detection.router, tags=["Detection"])

@app.on_event("startup")
async def startup_event():
    """
    Runs model warmup on startup to pre-compile the ONNX graph
    """
    from app.services.detector import detector_service
    detector_service.warmup()

@app.get("/health", tags=["Health"])
async def health_check():
    """
    API Health status check
    """
    return {"status": "healthy", "service": settings.PROJECT_NAME}
