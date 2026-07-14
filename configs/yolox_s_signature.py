#!/usr/bin/env python3
# Local reference exp for CI smoke-training and unit tests only.
#
# Mirrors the current production architecture (YOLOX-S, single "signature"
# class) but is explicitly NOT the source of truth for production export --
# scripts/export_onnx.py always downloads the authoritative config+checkpoint
# pair from the signdetect HF registry instead of importing this file, so this
# local copy can drift without silently changing what actually gets served.
import os
from pathlib import Path

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.50
        self.act = "silu"
        self.num_classes = 1

        self.input_size = (416, 416)
        self.test_size = (416, 416)

        # Matches the layout scripts/merge_coco.py writes/symlinks to.
        self.data_dir = str(Path(__file__).resolve().parents[1] / "datasets" / "coco")
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
        self.test_ann = "instances_test2017.json"

        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]
