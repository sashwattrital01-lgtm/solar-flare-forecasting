"""Model module for solar flare forecasting."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlareCNN(nn.Module):
    """Small multi-channel CNN for solar flare forecasting.

    Takes 3 AIA channels (193Å, 211Å, 304Å) of size 128x128 and predicts:
    - log10 peak GOES 0.1-0.8 nm flux in next 24 hours
    - M-class+ probability (flare class >= M)
    """

    def __init__(self, n_channels: int = 3, base_channels: int = 16):
        """
        Initialize the CNN.

        Args:
            n_channels: Number of AIA input channels (default 3: 193, 211, 304)
            base_channels: Base number of convolution channels (default 16, small for CPU)
        """
        super().__init__()

        self.n_channels = n_channels
        self.base_channels = base_channels

        # Encoder: progressively reduce spatial dims, increase channels
        self.encoder = nn.ModuleList([
            # Block 1: 128 -> 64
            nn.Sequential(
                nn.Conv2d(n_channels, base_channels, kernel_size=3, padding=1, stride=2),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
            ),
            # Block 2: 64 -> 32
            nn.Sequential(
                nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, stride=2),
                nn.BatchNorm2d(base_channels * 2),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
            ),
            # Block 3: 32 -> 16
            nn.Sequential(
                nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, stride=2),
                nn.BatchNorm2d(base_channels * 4),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
            ),
            # Block 4: 16 -> 8
            nn.Sequential(
                nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1, stride=2),
                nn.BatchNorm2d(base_channels * 4),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
            ),
        ])

        # After 4 stride-2 downsamples: 128 / 2^4 = 8px feature map
        # Flatten: batch * (base_channels * 4) * 8 * 8
        self.feature_dim = base_channels * 4 * 8 * 8

        # Classifier heads
        self.head_flux = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),  # log10 peak flux
        )

        self.head_classification = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),  # [not M+, M+]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, n_channels, H, W)
               Expected: (B, 3, 128, 128)

        Returns:
            (flux_log10, class_logits) where:
            - flux_log10: shape (B, 1), predicted log10 peak flux (W/m^2)
            - class_logits: shape (B, 2), logits for [not M-class+, M-class+]
        """
        # Encoder features
        for mod in self.encoder:
            x = mod(x)

        # Flatten
        x = x.view(-1, self.feature_dim)

        # Heads
        flux_log10 = self.head_flux(x)
        class_logits = self.head_classification(x)

        return flux_log10, class_logits

    def predict_flare_class(
        self,
        flux_log10: torch.Tensor,
        threshold: float = -4.0,
    ) -> torch.Tensor:
        """Predict flare class from log10 flux output.

        threshold: log10 flux threshold for M-class (~1e-5 W/m^2)
        """
        # M-class threshold in log space: log10(1e-5) = -5.0
        # But we use a slightly relaxed threshold
        m_plus_mask = flux_log10 >= threshold
        return m_plus_mask.float()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    path: str = "data/processed/checkpoint.pt",
) -> None:
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )
    print(f"Checkpoint saved to {path}")


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str = "data/processed/checkpoint.pt",
) -> dict:
    """Load model checkpoint."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Checkpoint loaded from {path}, epoch {checkpoint['epoch']}")
    return checkpoint