import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from scripts.hf_registry import download_production_artifacts  # noqa: E402
from yolox.exp import get_exp  # noqa: E402


def export():
    print("Exporting production checkpoint to ONNX...")

    # Registry is the single source of truth: checkpoint and exp config are
    # always downloaded together, and any failure here fails the pipeline --
    # there is no dummy-model fallback, so a broken registry can never result
    # in a placeholder being pushed back out as if it were the real thing.
    ckpt_path, config_path = download_production_artifacts()

    exp = get_exp(str(config_path), None)
    model = exp.get_model()

    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"Loaded production weights from {ckpt_path} (exp: {config_path.name}).")

    # Input size comes from the exp config, not a hardcoded constant, so it
    # tracks whatever the production checkpoint was actually trained/tested at.
    h, w = exp.test_size
    dummy_input = torch.zeros(1, 3, h, w)

    output_path = Path(settings.MODEL_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["images"],
        output_names=["outputs"],
        dynamic_axes={"images": {0: "batch"}, "outputs": {0: "batch"}},
        opset_version=11,
    )

    # upload_model.py only uploads settings.MODEL_FILENAME, not a sidecar --
    # this model is tiny (well under ONNX's 2GB inline-weights limit), so a
    # normal export always embeds weights in the single .onnx file. A sidecar
    # here means some torch/exporter version defaulted to external-data mode
    # (this is exactly how the registry's model.onnx ended up broken before:
    # a .data reference was uploaded without ever uploading the .data file
    # alongside it). Fail loudly instead of silently publishing that again.
    sidecar = Path(str(output_path) + ".data")
    if sidecar.exists():
        raise RuntimeError(
            f"Export produced an external-data sidecar ({sidecar}) that this pipeline "
            "does not upload. Pin/inspect the torch version -- its ONNX exporter "
            "default likely changed to split large weights out of the .onnx file."
        )

    print(f"Model exported successfully to {output_path} (input size {h}x{w}).")


if __name__ == "__main__":
    export()
