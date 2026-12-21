import sys
import modal

# Define the Modal App
app = modal.App("signature-detector")

# Build the runner image with python dependencies and the app code only. No
# model weights baked in here -- the container downloads model.onnx from the
# signdetect HF registry on cold start (see app/services/model_download.py),
# so it always serves whatever is currently published there instead of
# whatever was committed when this image was built.
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "onnxruntime",
        "numpy<2.0.0",
        "pillow",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "huggingface_hub",
        "pymupdf",
        "prometheus-client",
        "psutil",
        "scipy",
    )
    .add_local_dir("app", remote_path="/root/app")
)

# Requires a Modal secret named "hf-token" containing HF_TOKEN:
#   modal secret create hf-token HF_TOKEN=<token>
hf_secret = modal.Secret.from_name("hf-token")


# Deploy as an ASGI app (FastAPI)
@app.function(image=image, cpu=2.0, secrets=[hf_secret])
@modal.asgi_app()
def fastapi_app():
    # Add root directory to python path
    sys.path.append("/root")
    from app.main import app as fastapi_backend

    return fastapi_backend
