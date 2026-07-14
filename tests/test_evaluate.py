import sys
from pathlib import Path

# Add workspace directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from scripts.evaluate import evaluate


@pytest.fixture
def fixture_onnx(tmp_path, monkeypatch):
    onnx_path = tmp_path / "model.onnx"

    class TinyModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 3549, 6)

    torch.onnx.export(
        TinyModel(),
        torch.zeros(1, 3, 416, 416),
        str(onnx_path),
        input_names=["images"],
        output_names=["outputs"],
        dynamic_axes={"images": {0: "batch"}, "outputs": {0: "batch"}},
    )
    monkeypatch.setenv("MODEL_PATH", str(onnx_path))
    return onnx_path


def test_evaluate(fixture_onnx):
    stats = evaluate()
    # Verify that the returned stats are wrapped in a PyTorch tensor and contain 3 values
    assert isinstance(stats, torch.Tensor)
    assert stats.shape[0] == 3


def test_evaluate_missing_model_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.onnx"))
    with pytest.raises(FileNotFoundError):
        evaluate()
