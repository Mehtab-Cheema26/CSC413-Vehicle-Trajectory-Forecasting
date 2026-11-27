"""One 64-unit GRU layer over packed valid observations."""

from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from .common import PositionTimeEmbedding, TrajectoryModel, trajectory_head, validate_inputs


class GRUForecaster(TrajectoryModel):
    def __init__(self):
        super().__init__()
        self.embedding = PositionTimeEmbedding()
        self.encoder = nn.GRU(input_size=64, hidden_size=64, num_layers=1, batch_first=True)
        self.head = trajectory_head()

    def forward_scaled(self, past: Tensor, mask: Tensor, *, speed_mps: Tensor | None = None) -> Tensor:
        valid = validate_inputs(past, mask)
        embedded = self.embedding(past, valid)
        sequences = [row[keep] for row, keep in zip(embedded, valid)]
        compact = pad_sequence(sequences, batch_first=True)
        packed = pack_padded_sequence(compact, valid.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.encoder(packed)
        return self.head(hidden[-1]).reshape(past.shape[0], 12, 2)
