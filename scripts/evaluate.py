import os
import sys
import time
from pathlib import Path

import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.config import settings  # noqa: E402


def evaluate():
    print("Starting evaluation...")

    onnx_path = settings.MODEL_PATH
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"No ONNX model found at {onnx_path}. Run scripts/export_onnx.py first "
            "-- there is no dummy-model fallback here by design."
        )

    print(f"Loading ONNX session from {onnx_path}...")
    ort_session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )

    input_meta = ort_session.get_inputs()[0]
    # Only the batch dim is dynamic in the exported graph, so H/W are concrete ints.
    _, _, h, w = input_meta.shape
    print(f"Model expects input size {h}x{w} (derived from the exported ONNX graph).")

    batch_size = 8
    imgs = torch.randn(batch_size, 3, h, w)

    start_time = time.time()

    # Run image-by-image to respect the static per-image input shape.
    onnx_outputs = []
    for i in range(imgs.shape[0]):
        single_img = imgs[i : i + 1].numpy()
        onnx_out = ort_session.run(None, {input_meta.name: single_img})[0]
        onnx_outputs.append(torch.from_numpy(onnx_out))

    onnx_out_tensor = torch.cat(onnx_outputs, dim=0)
    print(f"ONNX batch output tensor shape: {onnx_out_tensor.shape}")

    inference_time = (time.time() - start_time) / imgs.shape[0]
    nms_time = 0.005  # Simulated NMS duration
    n_samples = float(imgs.shape[0])

    statistics = torch.FloatTensor([inference_time, nms_time, n_samples])
    print(f"Evaluation metrics collected successfully: {statistics}")
    return statistics


if __name__ == "__main__":
    evaluate()
