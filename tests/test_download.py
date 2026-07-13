import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add workspace directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.download_dataset import download, PROJECT_ROOT

@patch("scripts.download_dataset.snapshot_download")
def test_download(mock_snapshot_download):
    # Set environment variable to test custom repo ID
    with patch.dict(os.environ, {"HF_REPO_ID": "test/repo"}):
        download()
        mock_snapshot_download.assert_called_once_with(
            repo_id="test/repo",
            local_dir=str(PROJECT_ROOT),
            allow_patterns=["data/**/*.json"]
        )

@patch("scripts.download_dataset.snapshot_download")
def test_download_default(mock_snapshot_download):
    # Test fallback to default repo ID
    with patch.dict(os.environ, {}, clear=True):
        download()
        mock_snapshot_download.assert_called_once_with(
            repo_id="the-asadullah20/Signature-Detector-YOLOX-S",
            local_dir=str(PROJECT_ROOT),
            allow_patterns=["data/**/*.json"]
        )
