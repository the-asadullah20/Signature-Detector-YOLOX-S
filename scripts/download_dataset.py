import os
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def download():
    # Safe environment variable retrieval and parsing
    repo_id = os.getenv("HF_REPO_ID", None)
    repo_id = (
        None if (repo_id is None or len(repo_id.strip()) == 0) else repo_id.strip()
    )

    if not repo_id:
        repo_id = "zaid-SignatureDetection-Netsol/Signature-Detection-Dataset"

    print(f"Downloading dataset from Hugging Face repository: {repo_id}")

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(PROJECT_ROOT),
        allow_patterns=["data/**/*.json"],
    )
    print("Dataset download completed.")


if __name__ == "__main__":
    download()
