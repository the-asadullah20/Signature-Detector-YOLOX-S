import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add workspace directory to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.train import MLOpsTrainer, get_exp

def test_mlops_trainer_smoke_test():
    class Args:
        smoke_test = True
        cache = None
        
    exp = get_exp()
    args = Args()
    
    trainer = MLOpsTrainer(exp, args)
    trainer.before_train()
    
    # Verify that dataset ids are limited to 4 in smoke test mode
    assert len(trainer.train_loader.dataset.ids) == 4
    assert len(trainer.evaluator.dataloader.dataset.ids) == 4
