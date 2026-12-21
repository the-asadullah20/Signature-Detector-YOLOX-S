from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest
import psutil
from app.config import settings
from app.routers import detection
from app.monitoring import REQUEST_COUNT, CPU_USAGE, RAM_USAGE

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Minimal, ultra-fast API for detecting signatures in images and PDFs using YOLOX-S and ONNX Runtime.",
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
    REQUEST_COUNT.labels(endpoint="/health", status="200").inc()
    return {"status": "healthy", "service": settings.PROJECT_NAME}


@app.get("/metrics")
def metrics():
    # Record current server hardware utilization
    CPU_USAGE.set(psutil.cpu_percent())
    RAM_USAGE.set(psutil.virtual_memory().percent)
    return Response(generate_latest(), media_type="text/plain")
