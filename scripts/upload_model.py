import os
import sys
from pathlib import Path

# Add workspace directory to python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings  # noqa: E402


def upload():
    token = os.getenv("HF_TOKEN", None)
    token = None if (token is None or len(token.strip()) == 0) else token.strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. This step should only run gated to main (see "
            "the workflow's Upload Model step) where the secret is always present "
            "-- silently skipping here would hide a broken pipeline."
        )

    repo_id = os.getenv("HF_REPO_ID", None)
    repo_id = (
        None if (repo_id is None or len(repo_id.strip()) == 0) else repo_id.strip()
    )
    if not repo_id:
        repo_id = "zaid-SignatureDetection-Netsol/signdetect"

    onnx_path = settings.MODEL_PATH
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"Model file not found at {onnx_path}. Run scripts/export_onnx.py first."
        )

    print(
        f"Uploading {onnx_path} to Hugging Face repo {repo_id} as {settings.MODEL_FILENAME}..."
    )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(onnx_path),
        path_in_repo=settings.MODEL_FILENAME,
        repo_id=repo_id,
        repo_type="model",
    )
    print("Model file uploaded successfully.")


if __name__ == "__main__":
    upload()
