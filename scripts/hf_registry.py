import os
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DEFAULT_REPO_ID = "zaid-SignatureDetection-Netsol/signdetect"
DEFAULT_CKPT_FILENAME = "best_ckpt.pth"
DEFAULT_CONFIG_FILENAME = "configs/yolox_nano_signature.py"


def _env(name, default):
    value = os.getenv(name, None)
    value = None if (value is None or len(value.strip()) == 0) else value.strip()
    return value or default


def download_production_artifacts():
    """
    Downloads the production checkpoint and its paired exp config from the
    signdetect HF registry as a single unit -- always both, always together,
    so export can't silently mix an old checkpoint with a stale/new config.

    Raises on any failure (missing token, wrong repo, missing files). There is
    no local fallback: a broken download must fail the pipeline loudly, not
    export a placeholder model to the registry.
    """
    token = os.getenv("HF_TOKEN", None)
    token = None if (token is None or len(token.strip()) == 0) else token.strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. The production checkpoint and config live in "
            "a private Hugging Face repo and cannot be downloaded without it."
        )

    repo_id = _env("HF_REPO_ID", DEFAULT_REPO_ID)
    ckpt_filename = _env("HF_CKPT_FILENAME", DEFAULT_CKPT_FILENAME)
    config_filename = _env("HF_CONFIG_FILENAME", DEFAULT_CONFIG_FILENAME)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading production checkpoint '{ckpt_filename}' from {repo_id}...")
    ckpt_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="model",
        filename=ckpt_filename,
        local_dir=str(ARTIFACTS_DIR),
        token=token,
    )

    print(f"Downloading paired exp config '{config_filename}' from {repo_id}...")
    config_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="model",
        filename=config_filename,
        local_dir=str(ARTIFACTS_DIR),
        token=token,
    )

    return Path(ckpt_path), Path(config_path)
