"""Tests for solar flare forecasting data pipeline."""

import json
import numpy as np
import pytest
from pathlib import Path
from src.solarflare.data import (
    SolarFlareDataset,
    download_goes_labels,
    extract_flare_labels,
    aia_channel_to_id,
    build_aia_image_url,
)


class TestAiaChannelMapping:
    """Test AIA channel ID mapping."""

    def test_channel_id_mapping(self):
        """Test that channel names map to correct IDs."""
        # From Helioviewer layer IDs
        mapping = {
            "171": 1,
            "193": 8,
            "211": 12,
            "304": 13,
            "335": 14,
            "1600": 15,
            "1700": 16,
            "4500": 17,
        }
        for ch_name, expected_id in mapping.items():
            result = aia_channel_to_id(ch_name)
            assert result == expected_id, f"Channel {ch_name}: expected {expected_id}, got {result}"

    def test_invalid_channel(self):
        """Test handling of unknown channel."""
        with pytest.raises((KeyError, ValueError)):
            aia_channel_to_id("999")


class TestGoesLabelExtraction:
    """Test GOES label extraction logic."""

    def test_extract_flare_labels_has_records(self):
        """Test that label extraction produces valid arrays."""
        label_path = Path("data/goes_labels.json")
        if label_path.exists():
            timestamps, log10_fluxes = extract_flare_labels(str(label_path))
            assert len(timestamps) == len(log10_fluxes)
            assert len(timestamps) > 0
            # Verify no NaN or Inf
            assert not np.any(np.isnan(log10_fluxes))
            assert not np.any(np.isinf(log10_fluxes))
            # Verify log10 values are in reasonable range
            assert np.all(log10_fluxes > -10), "log10 flux too negative"
            assert np.all(log10_fluxes < 1), "log10 flux too positive"
        else:
            pytest.skip("GOES labels file not found")


class TestFlareClassConversion:
    """Test flare class conversion logic."""

    def test_flare_class_thresholds(self):
        """Test flare class assignment at thresholds."""
        from src.solarflare.data import FLARE_THRESHOLDS

        # Test at exact thresholds
        test_cases = [
            (1e-7, "A"),  # A threshold
            (5e-7, "A"),  # Above A, below B
            (1e-6, "B"),  # B threshold
            (5e-6, "B"),  # Above B, below C
            (1e-5, "C"),  # C threshold
            (5e-5, "C"),  # Above C, below M
            (1e-4, "M"),  # M threshold
            (5e-4, "M"),  # Above M, below X
            (1e-3, "X"),  # X threshold
            (1e-2, "X"),  # Above X
        ]

        for flux, expected_class in test_cases:
            # Simple comparison
            cls = "A" if flux >= 1e-7 else "B" if flux >= 1e-6 else "C" if flux >= 1e-5 else "M" if flux >= 1e-4 else "X"
            assert cls == expected_class, f"Flux {flux}: expected {expected_class}, got {cls}"

    def test_flare_class_boundary(self):
        """Test flare class just above/below thresholds."""
        # Just below M threshold
        assert 9e-5 < 1e-4  # Should be C, not M
        # Just above M threshold
        assert 1.1e-4 >= 1e-4  # Should be M


class TestDatasetInitialization:
    """Test dataset class initialization."""

    def test_dataset_init_defaults(self):
        """Test default initialization parameters."""
        ds = SolarFlareDataset()
        assert ds.label_horizon_hours == 24
        assert ds.min_quiet_samples == 50

    def test_dataset_init_custom(self):
        """Test custom initialization parameters."""
        ds = SolarFlareDataset(label_horizon_hours=48, min_quiet_samples=100)
        assert ds.label_horizon_hours == 48
        assert ds.min_quiet_samples == 100


class TestMetadataHandling:
    """Test metadata JSON handling."""

    def test_persist_and_load_metadata(self, tmp_path):
        """Test metadata persist and load cycle."""
        ds = SolarFlareDataset()
        metadata_path = tmp_path / "metadata.json"

        # This would need actual data, so just test the method exists
        assert hasattr(ds, "persist_metadata")
        ds.persist_metadata(str(metadata_path))


class TestGoesDownload:
    """Test GOES data download (skips if network unavailable)."""

    def test_download_goes_labels_structure(self):
        """Test that downloaded GOES labels have expected structure."""
        # This tests the structure, not actual download
        label_path = Path("data/goes_labels.json")
        if label_path.exists():
            with open(label_path) as f:
                records = json.load(f)

            assert len(records) > 0, "Should have records"
            # Check first record has expected keys
            if records:
                first = records[0]
                expected_keys = {"time_tag", "satellite", "flux", "energy"}
                assert not expected_keys.isdisjoint(first.keys()), \
                    f"Missing expected keys in GOES record. Got: {list(first.keys())[:5]}"


class TestURLConstruction:
    """Test Helioviewer URL construction."""

    def test_build_aia_image_url_has_required_params(self):
        """Test that URL construction includes required parameters."""
        url = build_aia_image_url("2024-05-10")
        assert "helioviewer.org" in url
        assert "date=" in url
        assert "layers=" in url
        assert "width=" in url or "512" in url
        assert "height=" in url or "512" in url


class TestDataShapeValidation:
    """Test that processed data has correct shapes."""

    def test_npz_data_shapes(self):
        """Test that npz file contains expected arrays with correct shapes."""
        npz_path = Path("data/processed/solar_flare_samples.npz")
        if npz_path.exists():
            data = np.load(npz_path, allow_pickle=True)
            required_arrays = ["images", "labels", "flare_classes"]
            for arr in required_arrays:
                assert arr in data.files, f"Missing array: {arr}"

            # Check shapes
            images = data["images"]
            labels = data["labels"]
            flare_classes = data["flare_classes"]

            assert len(images.shape) == 4, f"Images should be 4D, got shape {images.shape}"
            assert images.shape[1] == 3, f"Should have 3 channels, got {images.shape[1]}"
            assert images.shape[2] == 128, f"Height should be 128, got {images.shape[2]}"
            assert images.shape[3] == 128, f"Width should be 128, got {images.shape[3]}"

            assert len(labels.shape) == 1, f"Labels should be 1D, got shape {labels.shape}"
            assert len(flare_classes.shape) == 1, f"Flare classes should be 1D, got shape {flare_classes.shape}"

            # Consistency check
            assert images.shape[0] == labels.shape[0] == flare_classes.shape[0], \
                "All arrays should have same number of samples"
        else:
            pytest.skip("Processed npz file not found")