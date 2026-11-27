import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from trajectory_forecasting.training import fit, seed_everything, scaled_loss, ade, load_checkpoint
class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 24)
    def forward(self, history, mask):
        return self.linear((history * mask.unsqueeze(-1)).flatten(1)).reshape(-1, 12, 2) * 10

class Tests(unittest.TestCase):
    def test_metrics(self):
        p = torch.tensor([[[3.,4.]]])
        t = torch.zeros_like(p)
        self.assertAlmostEqual(scaled_loss(p,t).item(), .25)
        self.assertAlmostEqual(ade(p,t).item(), 5.)
    def test_fit(self):
        seed_everything(0)
        data = [dict(history=torch.randn(5,2), history_mask=torch.tensor([0,1,1,1,1], dtype=torch.bool), future=torch.zeros(12,2)) for _ in range(9)]
        loader = DataLoader(data, batch_size=4)
        model = Dummy()
        with tempfile.TemporaryDirectory() as d:
            history = fit(model, loader, loader, dict(max_epochs=8, patience=2, batch_size=4, lr=0.), d, device='cpu')
            self.assertEqual(len(history),3)
            self.assertEqual(load_checkpoint(Path(d)/'best.pt', model)['epoch'],1)
            self.assertEqual(load_checkpoint(Path(d)/'last.pt', model)['epoch'],3)
            self.assertTrue((Path(d)/'history.csv').exists())

if __name__ == '__main__':
    unittest.main()
