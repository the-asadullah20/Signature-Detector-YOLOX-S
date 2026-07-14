import os
import shutil
from pathlib import Path

DEFAULT_REPO_ID = "zaid-SignatureDetection-Netsol/signdetect"


def _env(name, default):
    value = os.getenv(name, None)
    value = None if (value is None or len(value.strip()) == 0) else value.strip()
    return value or default


def ensure_model_downloaded(local_path: str, filename: str) -> None:
    """
    Downloads `filename` from the signdetect HF registry to `local_path` if it
    isn't already there. Serving images no longer bake committed weights in at
    build time -- this is what keeps a running container in sync with
    whatever is currently published to the registry, without a rebuild.

    If HF_TOKEN isn't set, this quietly no-ops (local dev / test environments
    are expected to run without it, same as before). If HF_TOKEN *is* set but
    the download fails, this raises -- a deployed environment that was given a
    token and still can't fetch the model should fail to start loudly, not
    serve traffic with a missing model behind a green health check.
    """
    if os.path.exists(local_path):
        return

    token = os.getenv("HF_TOKEN", None)
    token = None if (token is None or len(token.strip()) == 0) else token.strip()
    if not token:
        return

    from huggingface_hub import hf_hub_download

    repo_id = _env("HF_REPO_ID", DEFAULT_REPO_ID)
    print(f"Downloading {filename} from Hugging Face repo {repo_id}...")
    downloaded_path = hf_hub_download(
        repo_id=repo_id, repo_type="model", filename=filename, token=token
    )

    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded_path, local_path)
    print(f"Model downloaded to {local_path}.")
