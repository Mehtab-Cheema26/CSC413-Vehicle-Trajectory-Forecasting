"""Save and restore training checkpoints."""
from pathlib import Path
import torch


def save_checkpoint(path, model, optimizer, epoch, val_ade, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(dict(model_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(), epoch=epoch,
                    val_ade=val_ade, config=config), temp)
    temp.replace(path)


def load_checkpoint(path, model, optimizer=None, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer_state_dict'])
    return state
