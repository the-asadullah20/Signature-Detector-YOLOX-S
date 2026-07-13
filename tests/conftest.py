import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


class _TinyDetectionModel(torch.nn.Module):
    def forward(self, x):
        # Matches the [batch, 3549, 6] shape app/services/detector.py expects:
        # (x_center, y_center, w, h, obj_score, class_score).
        return torch.zeros(x.shape[0], 3549, 6)


@pytest.fixture(scope="session")
def fixture_model_path(tmp_path_factory):
    """
    A tiny, self-contained, locally-generated ONNX model. Tests must never
    depend on (or download) the registry's published model.onnx -- the
    pipeline is what publishes that file, so a fresh checkout could never
    bootstrap if tests required it to already exist and be valid.
    """
    onnx_path = tmp_path_factory.mktemp("model") / "model.onnx"
    torch.onnx.export(
        _TinyDetectionModel(),
        torch.zeros(1, 3, 416, 416),
        str(onnx_path),
        input_names=["images"],
        output_names=["outputs"],
        dynamic_axes={"images": {0: "batch"}, "outputs": {0: "batch"}},
    )
    return onnx_path


@pytest.fixture(autouse=True)
def _no_registry_model_by_default(monkeypatch, fixture_model_path):
    """
    Point every test at the local fixture model and make sure none can
    accidentally reach the Hugging Face registry for a model file: MODEL_PATH
    already existing locally short-circuits the download in
    app/services/model_download.py before HF_TOKEN is even checked, and
    unsetting HF_TOKEN here is a second layer of defense against that.
    """
    monkeypatch.setenv("MODEL_PATH", str(fixture_model_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
