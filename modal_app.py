import sys
import modal

# Define the Modal App
app = modal.App("signature-detector")

# Build a minimal Debian-slim image for Modal
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "onnxruntime",
        "numpy<2.0.0",
        "pillow",
        "fastapi",
        "uvicorn",
        "python-multipart"
    )
)

# Deploy as an ASGI app (FastAPI)
@app.function(
    image=image,
    mounts=[
        # Mount the app folder and the model files
        modal.Mount.from_local_dir("app", remote_path="/root/app"),
        modal.Mount.from_local_file("best_ckpt_yolo_s.onnx", remote_path="/root/best_ckpt_yolo_s.onnx"),
        modal.Mount.from_local_file("best_ckpt_yolo_s.onnx.data", remote_path="/root/best_ckpt_yolo_s.onnx.data")
    ]
)
@modal.asgi_app()
def fastapi_app():
    # Add root directory to python path
    sys.path.append("/root")
    from app.main import app as fastapi_backend
    return fastapi_backend
