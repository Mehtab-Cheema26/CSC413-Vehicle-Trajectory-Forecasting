"""Temporal Transformer over the target vehicle's observed positions."""

from torch import Tensor, nn

from .common import PositionTimeEmbedding, TrajectoryModel, trajectory_head, validate_inputs


class TemporalTransformer(TrajectoryModel):
    def __init__(self):
        super().__init__()
        self.embedding = PositionTimeEmbedding()
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="relu", batch_first=True, norm_first=False,
        )
        # Dense attention supports left padding and arbitrary history ablations.
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        # TransformerEncoder clones its layer. Reset each clone so blocks do not
        # begin with identical projection/feed-forward weights.
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            block.self_attn.out_proj.reset_parameters()
            block.linear1.reset_parameters()
            block.linear2.reset_parameters()
        self.head = trajectory_head()

    def forward_scaled(self, past: Tensor, mask: Tensor, *, speed_mps: Tensor | None = None) -> Tensor:
        valid = validate_inputs(past, mask)
        encoded = self.encoder(self.embedding(past, valid), src_key_padding_mask=~valid)
        return self.head(encoded[:, -1]).reshape(past.shape[0], 12, 2)
