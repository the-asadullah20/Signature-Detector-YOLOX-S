import sys
from pathlib import Path

# Add workspace directory to python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from scripts.train import MLOpsTrainer, build_args, make_parser  # noqa: E402
from yolox.exp import get_exp  # noqa: E402

SIGNATURE_EXP_FILE = str(PROJECT_ROOT / "configs" / "yolox_s_signature.py")


def test_mlops_trainer_smoke_test():
    # NOTE: requires the merged dataset at datasets/coco (download_dataset.py +
    # merge_coco.py), same as the CI step ordering: this test only runs after those.
    exp = get_exp(SIGNATURE_EXP_FILE, None)
    exp.max_epoch = 1
    exp.eval_interval = 1

    args = build_args(make_parser().parse_args(["--smoke-test"]))
    args.experiment_name = exp.exp_name

    trainer = MLOpsTrainer(exp, args)
    trainer.before_train()

    # Verify that dataset ids are limited to 4 in smoke test mode
    assert len(trainer.train_dataset.ids) == 4
    assert len(trainer.eval_dataset.ids) == 4
