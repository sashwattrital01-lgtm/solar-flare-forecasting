"""Tests for solar flare forecasting model."""

import json
import numpy as np
import pytest
import torch
from src.solarflare.model import (
    FlareCNN,
    count_parameters,
    save_checkpoint,
    load_checkpoint,
)


class TestFlareCNNInitialization:
    """Test CNN model initialization."""

    def test_default_initialization(self):
        """Test model with default parameters."""
        model = FlareCNN(n_channels=3, base_channels=16)
        assert model.n_channels == 3
        assert model.base_channels == 16

    def test_single_channel(self):
        """Test model with single channel (grayscale)."""
        model = FlareCNN(n_channels=1, base_channels=8)
        assert model.n_channels == 1

    def test_different_base_channels(self):
        """Test model with different base channel sizes."""
        for base in [8, 16, 32, 64]:
            model = FlareCNN(base_channels=base)
            assert model.base_channels == base


class TestParameterCounting:
    """Test parameter counting functionality."""

    def test_parameter_count_is_positive(self):
        """Test that parameter count is positive."""
        model = FlareCNN(n_channels=3, base_channels=16)
        n_params = count_parameters(model)
        assert n_params > 0
        assert isinstance(n_params, int)

    def test_parameter_count_reasonable(self):
        """Test parameter count is in expected range (~8K for base=16)."""
        model = FlareCNN(n_channels=3, base_channels=16)
        n_params = count_parameters(model)
        # With base=16, should be ~8K parameters
        assert 1000 < n_params < 50000, \
            f"Expected ~8K parameters, got {n_params}"


class TestForwardPass:
    """Test model forward pass functionality."""

    def test_forward_pass_shape(self):
        """Test that forward pass produces expected output shapes."""
        model = FlareCNN(n_channels=3, base_channels=16)
        model.eval()

        # Input: (batch=2, channels=3, height=128, width=128)
        x = torch.randn(2, 3, 128, 128)

        with torch.no_grad():
            flux_pred, class_logits = model(x)

        # Check output shapes
        assert flux_pred.shape == (2, 1), \
            f"flux_pred shape: expected (2, 1), got {flux_pred.shape}"
        assert class_logits.shape == (2, 2), \
            f"class_logits shape: expected (2, 2), got {class_logits.shape}"

        # Check flux values are finite
        assert torch.isfinite(flux_pred).all(), "flux_pred should be finite"

        # Check class logits are finite
        assert torch.isfinite(class_logits).all(), "class_logits should be finite"

    def test_forward_pass_with_different_input_size(self):
        """Test forward pass with different input dimensions."""
        model = FlareCNN(n_channels=3, base_channels=16)
        model.eval()

        # Input: (batch=1, channels=3, height=64, width=64)
        x = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            flux_pred, class_logits = model(x)

        # Should still produce valid output (though architecture expects 128x128)
        assert flux_pred.shape[0] == 1
        assert class_logits.shape[0] == 1


class TestCheckpointSaveLoad:
    """Test model checkpoint saving and loading."""

    def test_save_and_load_checkpoint(self, tmp_path):
        """Test saving and loading a model checkpoint."""
        model = FlareCNN(n_channels=3, base_channels=16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        checkpoint_path = tmp_path / "checkpoint.pt"

        # Save checkpoint
        save_checkpoint(
            model, optimizer, epoch=5,
            {"val_loss": 0.35},
            path=str(checkpoint_path),
        )

        assert checkpoint_path.exists(), "Checkpoint file should exist"

        # Load checkpoint
        model2 = FlareCNN(n_channels=3, base_channels=16)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=0.001)

        loaded = load_checkpoint(model2, optimizer2, path=str(checkpoint_path))

        # Check epoch was saved
        assert loaded["epoch"] == 5, f"Expected epoch 5, got {loaded['epoch']}"

        # Check weights were loaded
        # Compare a parameter
        orig_weight = model.parameters().__next__()
        loaded_weight = model2.parameters().__next__()
        assert torch.allclose(orig_weight, loaded_weight, rtol=1e-5), \
            "Model weights should match after save/load"

    def test_load_missing_checkpoint(self):
        """Test error when loading non-existent checkpoint."""
        model = FlareCNN(n_channels=3, base_channels=16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        with pytest.raises(FileNotFoundError):
            load_checkpoint(model, optimizer, path="nonexistent.pt")


class TestModelEdgeCases:
    """Test model edge cases."""

    def test_cpu_only(self):
        """Test model runs on CPU (no GPU required)."""
        model = FlareCNN(n_channels=3, base_channels=16)
        assert str(next(model.parameters()).device).startswith("cpu")

    def test_model_mode_switching(self):
        """Test model.train() and model.eval() work."""
        model = FlareCNN(n_channels=3, base_channels=16)

        model.train()
        model.eval()

        # Both should not raise errors
        assert model.training == False  # eval mode by default after switch


class TestRegressionMetrics:
    """Test regression metrics computation."""

    def test_mae_computation(self):
        """Test MAE can be computed on log10 flux predictions."""
        from src.solarflare.model import count_parameters

        # Simple MAE test
        true_flux = np.array([-3.0, -4.0, -5.0, -6.0])
        pred_flux = np.array([-3.1, -4.2, -4.8, -6.1])

        mae = np.mean(np.abs(pred_flux - true_flux))
        assert 0 < mae < 1.0, f"Expected MAE between 0 and 1, got {mae}"

    def test_r2_computation(self):
        """Test R² can be computed."""
        true_flux = np.array([-3.0, -4.0, -5.0, -6.0, -7.0])
        pred_flux = np.array([-3.1, -4.0, -5.1, -6.0, -7.0])

        # Total sum of squares
        ss_tot = np.sum((true_flux - np.mean(true_flux)) ** 2)
        # Residual sum of squares
        ss_res = np.sum((true_flux - pred_flux) ** 2)
        # R²
        r2 = 1 - ss_res / ss_tot
        assert -0.1 < r2 <= 1.0, f"Expected R² in (-0.1, 1.0], got {r2}"


class TestClassificationMetrics:
    """Test classification metrics computation."""

    def test_accuracy_computation(self):
        """Test accuracy computation on M+ classification."""
        true_classes = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0, 3])  # 0=A,1=B,2=C,3=M,4=X
        pred_classes = np.array([0, 1, 2, 3, 4, 2, 2, 1, 0, 3])

        accuracy = (true_classes == pred_classes).mean()
        assert 0 <= accuracy <= 1, f"Expected accuracy in [0,1], got {accuracy}"
        # 7 out of 10 correct = 0.7
        assert accuracy == 0.7, f"Expected 0.7 accuracy, got {accuracy}"


class TestDataIntegrity:
    """Test data integrity across model operations."""

    def test_consistent_batch_size(self):
        """Test that batch processing maintains consistency."""
        model = FlareCNN(n_channels=3, base_channels=16)
        model.eval()

        n_samples = 100
        batch_size = 16

        # Create dummy data
        x = torch.randn(n_samples, 3, 128, 128)

        with torch.no_grad():
            # Process in batches
            results = []
            for i in range(0, n_samples, batch_size):
                batch = x[i:i+batch_size]
                flux, class_logits = model(batch)
                results.append(flux.shape[0])

        # Should process all samples
        total_processed = sum(results)
        assert total_processed == n_samples, \
            f"Expected {n_samples} samples processed, got {total_processed}"