import tempfile
import unittest
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from data import TrajectoryDataset
from trajectory_forecasting.models import GRUForecaster, TemporalTransformer
from trajectory_forecasting.training import fit, seed_everything, scaled_loss, ade, load_checkpoint
from trajectory_forecasting.training.trainer import run_epoch
class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 24)
    def forward(self, past, mask):
        return self.linear((past * mask.unsqueeze(-1)).flatten(1)).reshape(-1, 12, 2) * 10

class Tests(unittest.TestCase):
    def test_metrics(self):
        p = torch.tensor([[[3.,4.]]])
        t = torch.zeros_like(p)
        self.assertAlmostEqual(scaled_loss(p,t).item(), .25)
        self.assertAlmostEqual(ade(p,t).item(), 5.)
    def test_fit(self):
        seed_everything(0)
        data = [dict(past=torch.randn(5,2), mask=torch.tensor([0,1,1,1,1], dtype=torch.bool), future=torch.zeros(12,2)) for _ in range(9)]
        loader = DataLoader(data, batch_size=4)
        model = Dummy()
        with tempfile.TemporaryDirectory() as d:
            history = fit(model, loader, loader, dict(max_epochs=8, patience=2, batch_size=4, lr=0.), d, device='cpu')
            self.assertEqual(len(history),3)
            self.assertEqual(load_checkpoint(Path(d)/'best.pt', model)['epoch'],1)
            self.assertEqual(load_checkpoint(Path(d)/'last.pt', model)['epoch'],3)
            self.assertTrue((Path(d)/'history.csv').exists())

    def test_existing_dataset_uses_metre_targets_for_metrics(self):
        example = dict(
            past=np.zeros((5, 2), dtype=np.float32),
            mask=np.ones(5, dtype=np.float32),
            future=np.tile(np.array([0., 20.], dtype=np.float32), (12, 1)),
            scene='synthetic', category='vehicle.car',
        )
        loader = DataLoader(TrajectoryDataset([example]), batch_size=1)

        class ZeroPrediction(nn.Module):
            def forward(self, past, mask):
                return torch.zeros((past.shape[0], 12, 2), device=past.device)

        loss, metric = run_epoch(ZeroPrediction(), loader, 'cpu', 10.0)
        self.assertAlmostEqual(loss, 4.0)
        self.assertAlmostEqual(metric, 20.0)

    def test_existing_dataset_trains_both_models(self):
        example = dict(
            past=np.zeros((5, 2), dtype=np.float32),
            mask=np.array([0, 0, 1, 1, 1], dtype=np.float32),
            future=np.zeros((12, 2), dtype=np.float32),
            scene='synthetic', category='vehicle.car',
        )
        loader = DataLoader(TrajectoryDataset([example]), batch_size=1)
        for model_type in (GRUForecaster, TemporalTransformer):
            with self.subTest(model=model_type.__name__):
                model = model_type()
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                loss, metric = run_epoch(model, loader, 'cpu', 10.0, optimizer)
                self.assertTrue(np.isfinite(loss))
                self.assertTrue(np.isfinite(metric))

if __name__ == '__main__':
    unittest.main()


def test_trainer_preserves_fixed_units_and_binary_mask_contract():
    import pytest

    example = dict(past=torch.zeros(5, 2), mask=torch.ones(5), future=torch.zeros(12, 2))
    model = Dummy()
    with pytest.raises(ValueError, match="scale"):
        run_epoch(model, DataLoader([example]), "cpu", 5)
    example["mask"][1] = 0.5
    with pytest.raises(ValueError, match="binary"):
        run_epoch(model, DataLoader([example]), "cpu", 10)
