"""Shared training pipeline for target-only GRU and Transformer models."""
import csv
import json
import math
import random
from pathlib import Path
import torch
from trajectory_forecasting.evaluation import average_displacement_error as ade
from trajectory_forecasting.models.common import SCALE_METRES
from .checkpoint import save_checkpoint, load_checkpoint

DEFAULTS = dict(lr=1e-3, weight_decay=1e-4, batch_size=32,
                max_epochs=100, patience=10, seed=0, scale=10.0)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def scaled_loss(pred, target, scale=10.0):
    # Mean over examples and forecast steps, sum over x/y coordinates.
    return ((pred - target) / scale).square().sum(dim=-1).mean()


def run_epoch(model, loader, device, scale, optimizer=None, ade_fn=ade):
    if scale != SCALE_METRES:
        raise ValueError('Training scale must match the dataset and model scale of 10 metres')
    training = optimizer is not None
    model.train(training)
    loss_sum = ade_sum = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            # TrajectoryDataset scales both past and future by the same factor.
            past = batch['past'].to(device, dtype=torch.float32)
            mask = batch['mask'].to(device)
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError('History mask must be binary')
            mask = mask.bool()
            target = batch['future'].to(device, dtype=torch.float32) * scale
            if past.ndim != 3 or past.shape[1:] != (5, 2) or mask.shape != past.shape[:2]:
                raise ValueError('Expected past [B,5,2] and mask [B,5]')
            if not mask[:, -1].all():
                raise ValueError('Current position must be valid')
            if target.shape != (past.shape[0], 12, 2):
                raise ValueError('Expected future [B,12,2] in metres')
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = model(past, mask)
            if pred.shape != target.shape:
                raise ValueError('Model must return [B,12,2] in metres')
            loss = scaled_loss(pred, target, scale)
            metric = float(ade_fn(pred.detach(), target))
            if not math.isfinite(loss.item()) or not math.isfinite(metric):
                raise ValueError('Non-finite loss or ADE')
            if training:
                loss.backward()
                optimizer.step()
            n = past.shape[0]
            loss_sum += loss.item() * n
            ade_sum += metric * n
            count += n
    if not count:
        raise ValueError('Empty data loader')
    return loss_sum / count, ade_sum / count


def fit(model, train_loader, val_loader, config=None, output_dir='runs/experiment', device=None, ade_fn=ade):
    """Train an initialized model; seed before constructing model and loaders."""
    config = {**DEFAULTS, **(config or {})}
    if config['max_epochs'] < 1 or config['patience'] < 1 or config['scale'] <= 0:
        raise ValueError('Positive epochs, patience and scale required')
    seed_everything(config['seed'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('best.pt', 'last.pt', 'history.csv', 'config.json')):
        raise FileExistsError('Choose a new output directory for each run')
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    best = float('inf')
    stale = 0
    history = []
    with (output / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss', 'train_ade', 'val_ade'])
        writer.writeheader()
        for epoch in range(1, config['max_epochs'] + 1):
            tl, ta = run_epoch(model, train_loader, device, config['scale'], optimizer, ade_fn)
            vl, va = run_epoch(model, val_loader, device, config['scale'], ade_fn=ade_fn)
            row = dict(epoch=epoch, train_loss=tl, val_loss=vl, train_ade=ta, val_ade=va)
            writer.writerow(row)
            f.flush()
            history.append(row)
            save_checkpoint(output / 'last.pt', model, optimizer, epoch, va, config)
            if va < best:
                best, stale = va, 0
                save_checkpoint(output / 'best.pt', model, optimizer, epoch, va, config)
            else:
                stale += 1
            print(f'Epoch {epoch}: train loss={tl:.4f}, val ADE={va:.4f} m')
            if stale >= config['patience']:
                break
    load_checkpoint(output / 'best.pt', model, device=device)
    model.eval()
    return history
