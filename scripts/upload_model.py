import os
import sys
from pathlib import Path

# Add workspace directory to python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings

def upload():
    # Safe environment variable retrieval
    token = os.getenv("HF_TOKEN", None)
    token = None if (token is None or len(token.strip()) == 0) else token.strip()
    
    repo_id = os.getenv("HF_REPO_ID", None)
    repo_id = None if (repo_id is None or len(repo_id.strip()) == 0) else repo_id.strip()
    
    if not repo_id:
        repo_id = "the-asadullah20/Signature-Detector-YOLOX-S"
        
    onnx_path = settings.MODEL_PATH
    if not os.path.exists(onnx_path):
        print(f"Model file not found at {onnx_path}. Cannot upload.")
        return
        
    print(f"Uploading model {onnx_path} to Hugging Face repo {repo_id}...")
    
    if not token:
        print("HF_TOKEN environment variable not set. Skipping upload (dry-run mode).")
        return
        
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        # Upload main ONNX file
        api.upload_file(
            path_or_fileobj=str(onnx_path),
            path_in_repo="best_ckpt_yolo_s.onnx",
            repo_id=repo_id,
            repo_type="model"
        )
        print("Model file uploaded successfully.")
        
        # Upload data file if it exists
        data_path = Path(str(onnx_path) + ".data")
        if data_path.exists():
            api.upload_file(
                path_or_fileobj=str(data_path),
                path_in_repo="best_ckpt_yolo_s.onnx.data",
                repo_id=repo_id,
                repo_type="model"
            )
            print("Model weights data file uploaded successfully.")
    except Exception as e:
        print(f"Failed to upload model to Hugging Face Hub: {e}")

if __name__ == "__main__":
    upload()
