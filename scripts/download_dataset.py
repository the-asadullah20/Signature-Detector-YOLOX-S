import os
import json
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def download():
    # Safe environment variable retrieval
    repo_id = os.getenv("HF_REPO_ID", None)
    repo_id = (
        None if (repo_id is None or len(repo_id.strip()) == 0) else repo_id.strip()
    )

    if not repo_id:
        repo_id = "zaid-SignatureDetection-Netsol/Signature-Detection-Dataset"

    print(f"Downloading dataset metadata (.json) from: {repo_id}")

    # 1. Download all JSON annotation files (extremely fast)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(PROJECT_ROOT),
        allow_patterns=["data/**/*.json"],
    )

    # 2. Parse JSONs and download only a subset of images (first 5 per folder)
    data_dir = PROJECT_ROOT / "data"
    json_files = list(data_dir.glob("**/*.json"))

    print(
        f"Found {len(json_files)} annotation files. Downloading a subset of images..."
    )

    for json_file in json_files:
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"Failed to read {json_file}: {e}")
            continue

        images = data.get("images", [])
        # Only download the first 5 images to keep the CI/CD pipeline ultra-fast
        images_to_download = images[:5]

        # Get relative folder path from PROJECT_ROOT (e.g. data/asad.v1.coco/trainasad1)
        rel_dir = json_file.parent.relative_to(PROJECT_ROOT)

        for img in images_to_download:
            file_name = img["file_name"]
            remote_file_path = (rel_dir / file_name).as_posix()
            local_dest_path = PROJECT_ROOT / rel_dir / file_name

            if local_dest_path.exists():
                continue

            print(f"Downloading image: {remote_file_path}")
            try:
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    filename=remote_file_path,
                    local_dir=str(PROJECT_ROOT),
                )
            except Exception as e:
                print(f"Could not download image {remote_file_path}: {e}")

    print("Dataset download completed (optimized subset).")


if __name__ == "__main__":
    download()
