"""Three-block GroupNorm CNN for CIFAR-10 federated learning.

Reconstruction choice (spec C34, decision D5): CFU states only "a three-block network"
for CIFAR-10. The split follows CFU's omega = f o h (Sec. III-A, Eq. 2):
  f = features(): encoder + Linear(2048, 256) + ReLU  -> representation z (correction C1)
  h = head:       Linear(256, 10)                     -> logits
z is the input of CFU's contrastive loss (Eq. 7) and the output space of its DF-KD
generators (Eqs. 4-5); h is the part CFU's server calibration fine-tunes (Eq. 13).
"""

import torch
from torch import nn

from src.seeding import derive_seed


class CNN3(nn.Module):
    """CNN with an explicit 256-dimensional, non-negative feature interface."""

    def __init__(self, num_classes=10, feature_dim=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Flatten(),
        )

        self.projection = nn.Linear(128 * 4 * 4, feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def features(self, x):
        """Representation z with shape [batch, 256], after ReLU (z >= 0)."""
        return torch.relu(self.projection(self.encoder(x)))

    def forward(self, x):
        return self.head(self.features(x))

    def extractor_parameters(self):
        """Parameters of f (encoder + projection)."""
        return list(self.encoder.parameters()) + list(self.projection.parameters())

    def head_parameters(self):
        """Parameters of h (the only ones CFU's head-only calibration may update)."""
        return list(self.head.parameters())


def build_model(seed=None):
    """Build CNN3. With a seed, initialization comes from stream ('init',) only.

    theta_init then depends on the seed alone, so pretraining and retraining start from
    identical weights, and the global torch RNG is left untouched.
    """
    if seed is None:
        return CNN3(num_classes=10, feature_dim=256)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "init"))
        return CNN3(num_classes=10, feature_dim=256)
