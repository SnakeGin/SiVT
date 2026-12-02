import torch.nn as nn

DEFAULT_HIDDEN_DIMS = (512, 512)


class VideoMLP(nn.Module):
    """Two hidden layers as in III-E; return logits for stable weighted BCE."""
    def __init__(self, input_dim, hidden_dims=DEFAULT_HIDDEN_DIMS, dropout=0.4):
        super().__init__()
        first, second = hidden_dims
        self.layers = nn.Sequential(
            nn.Linear(input_dim, first), nn.BatchNorm1d(first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.BatchNorm1d(second), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(second, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)
