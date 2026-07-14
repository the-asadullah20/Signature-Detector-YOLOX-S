import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from yolox.core import Trainer  # noqa: E402
from yolox.exp import check_exp_value, get_exp  # noqa: E402

DEFAULT_EXP_FILE = str(PROJECT_ROOT / "configs" / "yolox_s_signature.py")

if not torch.cuda.is_available():
    # yolox.core.Trainer.before_train() calls torch.cuda.set_device() unconditionally,
    # even for a single-process CPU run, which raises with no CUDA device present.
    torch.cuda.set_device = lambda *a, **kw: None


class MLOpsTrainer(Trainer):
    """Trainer with CPU-safe device handling and an optional smoke-test dataset cap."""

    def __init__(self, exp, args):
        super().__init__(exp, args)
        if not torch.cuda.is_available():
            self.device = "cpu"

    def before_train(self):
        super().before_train()
        if getattr(self.args, "smoke_test", False):
            # train_loader.dataset is a MosaicDetection wrapper, not the underlying
            # COCODataset, so expose the unwrapped datasets for callers/tests to inspect.
            self.train_dataset = self._limit_dataset(self.train_loader.dataset, "Train")
            self.eval_dataset = self._limit_dataset(
                self.evaluator.dataloader.dataset, "Evaluator"
            )

    @staticmethod
    def _limit_dataset(dataset, label, n=4):
        # Unwrap wrapped datasets (MosaicDetection stores it as `_dataset`,
        # other wrappers like Subset/ConcatDataset use `dataset`).
        while not hasattr(dataset, "ids"):
            if hasattr(dataset, "_dataset"):
                dataset = dataset._dataset
            elif hasattr(dataset, "dataset"):
                dataset = dataset.dataset
            else:
                break
        if hasattr(dataset, "ids"):
            dataset.ids = dataset.ids[:n]
            dataset.num_imgs = len(dataset.ids)
            print(f"Smoke-test: {label} dataset size limited to {dataset.num_imgs}")
        return dataset


def make_parser():
    parser = argparse.ArgumentParser("Signature Detector Training")
    parser.add_argument(
        "-f",
        "--exp_file",
        default=DEFAULT_EXP_FILE,
        type=str,
        help="Experiment description file",
    )
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="Checkpoint path")
    parser.add_argument("-b", "--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--cache",
        type=str,
        nargs="?",
        const="ram",
        default=None,
        help="Cache images to ram/disk for faster training",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch on a tiny data subset to verify the training code runs",
    )
    return parser


def build_args(parsed):
    # yolox.core.Trainer reads several args attributes we don't expose as CLI
    # flags here since this pipeline only ever trains single-process on CPU.
    parsed.resume = False
    parsed.start_epoch = None
    parsed.num_machines = 1
    parsed.machine_rank = 0
    parsed.dist_backend = "nccl"
    parsed.dist_url = None
    parsed.devices = None
    parsed.fp16 = False
    parsed.occupy = False
    parsed.logger = "tensorboard"
    return parsed


def main():
    args = build_args(make_parser().parse_args())

    exp = get_exp(args.exp_file, None)
    check_exp_value(exp)
    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    if not torch.cuda.is_available():
        exp.data_num_workers = 2
        print("Configuring training to use 2 dataloader workers for CPU.")

    if args.smoke_test:
        exp.max_epoch = 1
        # Force the eval path to run every epoch so it's actually smoke-tested too.
        exp.eval_interval = 1
        print("Smoke-test mode: 1 epoch, evaluating every epoch.")

    trainer = MLOpsTrainer(exp, args)
    trainer.train()


if __name__ == "__main__":
    main()
