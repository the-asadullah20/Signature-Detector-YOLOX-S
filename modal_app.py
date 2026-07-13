import sys
import modal

# Define the Modal App
app = modal.App("signature-detector")

# Build the runner image with python dependencies and copy the app/model files directly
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
    .add_local_dir("app", remote_path="/root/app")
    .add_local_file("best_ckpt_yolo_s.onnx", remote_path="/root/best_ckpt_yolo_s.onnx")
    .add_local_file("best_ckpt_yolo_s.onnx.data", remote_path="/root/best_ckpt_yolo_s.onnx.data")
)

# Deploy as an ASGI app (FastAPI)
@app.function(image=image, cpu=2.0)
@modal.asgi_app()
def fastapi_app():
    # Add root directory to python path
    sys.path.append("/root")
    from app.main import app as fastapi_backend
    return fastapi_backend
