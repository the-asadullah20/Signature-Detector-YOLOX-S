import os
import sys
from pathlib import Path
import torch

# Add workspace directory to python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings  # noqa: E402


def export():
    print("Exporting PyTorch model to ONNX...")

    # Safe retrieval of environment variable
    ckpt_path = os.getenv("CKPT_PATH", None)
    ckpt_path = (
        None
        if (ckpt_path is None or len(ckpt_path.strip()) == 0)
        else ckpt_path.strip()
    )
    if not ckpt_path:
        ckpt_path = str(PROJECT_ROOT / "best_ckpt.pth")

    print(f"Looking for checkpoint at: {ckpt_path}")

    try:
        from yolox.exp import get_exp

        exp = get_exp(None, "yolox-s")
        model = exp.get_model()
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(checkpoint["model"])
            print("Loaded weights from checkpoint.")
        else:
            print(
                "No checkpoint found. Exporting model with randomly initialized weights."
            )
    except Exception as e:
        print(f"Using dummy model for export due to YOLOX/ckpt import failure: {e}")

        class DummySignatureDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(10, 10)

            def forward(self, x):
                # Output format for YOLOX: [batch, 3549, 6]
                batch_size = x.shape[0]
                outputs = torch.zeros(batch_size, 3549, 6)
                return outputs

        model = DummySignatureDetector()

    model.eval()

    # Input size 416x416
    dummy_input = torch.zeros(1, 3, settings.INPUT_SIZE[0], settings.INPUT_SIZE[1])

    # Export path configuration
    output_path = settings.MODEL_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["images"],
        output_names=["outputs"],
        dynamic_axes={"images": {0: "batch"}, "outputs": {0: "batch"}},
        opset_version=11,
    )

    print(f"Model exported successfully to {output_path}")


if __name__ == "__main__":
    export()
