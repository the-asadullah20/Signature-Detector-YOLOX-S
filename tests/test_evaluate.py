import sys
from pathlib import Path

# Add workspace directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from scripts.evaluate import evaluate


def test_evaluate():
    stats = evaluate()
    # Verify that the returned stats are wrapped in a PyTorch tensor and contain 3 values
    assert isinstance(stats, torch.Tensor)
    assert stats.shape[0] == 3
