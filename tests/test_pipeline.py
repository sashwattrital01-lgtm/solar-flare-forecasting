"""Boundary, artifact and forecast regression checks using offline fixtures."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from solarflare import data, features, metrics, models
from solarflare.config import MODELS, PROCESSED, REPORTS
from solarflare.explorer import _row_index


@pytest.fixture(scope="module")
def ds():
    return data.load_processed()


@pytest.fixture(scope="module")
def scores():
    with np.load(REPORTS / "predictions.npz", allow_pickle=False) as f:
        return dict(f)


@pytest.fixture
def stream():
    t = pd.date_range("2016-01-01", periods=2881, freq="min")
    return pd.DataFrame(
        {"xrsa": np.linspace(1e-8, 2e-8, len(t)), "xrsb": np.linspace(1e-7, 2e-7, len(t))}, index=t
    )


def test_month_end():
    assert data.goes_filename(2016, 2).endswith("20160229.nc")
    assert data.goes_filename(2015, 2).endswith("20150228.nc")


def test_forecast_uses_only_the_previous_day(stream):
    t = stream.index[[1441]]
    baseline = features.engineer_features(stream, t)
    stream.iloc[0] = 1e-3
    stream.iloc[1441:] = 1e-2
    pd.testing.assert_frame_equal(baseline, features.engineer_features(stream, t))


def test_convolution_input_cannot_see_next_hour(stream):
    t = stream.index[[1440]]
    before = features.build_windows(stream, t)
    stream.iloc[1440:] = 1e-2
    np.testing.assert_array_equal(before, features.build_windows(stream, t))


def test_target_includes_start_and_excludes_end(stream):
    stream.iloc[[1439, 1440, 2880], 1] = [1e-3, 1e-5, 1e-4]
    maximum, valid = features.future_window_stats(stream.xrsb, stream.index[[1440]])
    assert maximum.iloc[0] == 1e-5
    assert valid.iloc[0] == 1


def test_coverage_boundary(stream):
    stream.iloc[:145, 1] = np.nan
    peak, valid = features.future_window_stats(stream.xrsb, stream.index[:2])
    assert np.isnan(peak.iloc[0]) and np.isfinite(peak.iloc[1])
    assert valid.iloc[1] == pytest.approx(0.9)


def test_window_fill_is_limited(stream):
    stream.iloc[900:1110] = np.nan
    assert np.isnan(features.build_windows(stream, stream.index[[1440]])).any()


def test_missing_minute_is_not_interpolated(monkeypatch, tmp_path):
    t = pd.date_range("2015-01-01", periods=3, freq="min")
    frame = pd.DataFrame({"xrsa": [1.0, np.nan, 4.0], "xrsb": [1.0, np.nan, 5.0]}, index=t)
    for month in range(1, 13):
        (tmp_path / data.goes_filename(2015, month)).touch()
    monkeypatch.setattr(data, "load_month", lambda _: frame)
    loaded, _ = data.load_goes_minute((2015,), tmp_path)
    assert loaded.loc[t[1]].isna().all()


def test_episode_merge_and_peak():
    series = pd.Series(
        [1e-5, 0, 2e-5, 0, 0, 0, 0, 0, 1e-4], index=pd.date_range("2016-01-01", periods=9, freq="h")
    )
    events = data.extract_m_flare_events(series)
    assert events.peak_class.tolist() == ["M2.0", "X1.0"]
    assert events.peak_utc.iloc[0] == series.index[2]


def test_purge_boundaries():
    dates = pd.to_datetime(
        [
            "2014-12-30 23:00",
            "2014-12-31 00:00",
            "2015-01-01 00:00",
            "2015-12-31 01:00",
            "2016-01-01 00:00",
            "2016-12-31 01:00",
        ]
    )
    assert list(data.assign_splits(dates)) == ["train", "", "validation", "", "test", ""]


def test_snapshot_alignment(ds, scores):
    times = ds["times"]
    assert times.is_unique and times.is_monotonic_increasing
    assert ds["features"].shape == (38459, 39)
    assert ds["windows"].shape == (len(times), 4, 48)
    assert np.isfinite(ds["windows"]).all() and np.isfinite(ds["features"]).all().all()
    np.testing.assert_array_equal(data.to_epoch_seconds(times), scores["times"])
    np.testing.assert_array_equal(ds["y"], scores["y"])
    np.testing.assert_array_equal(ds["split"], data.assign_splits(times))
    np.testing.assert_array_equal(scores["split"], [data.SPLIT_CODES[s] for s in ds["split"]])
    assert (ds["future_coverage"] >= 0.90).all()


def test_manifest():
    rows = json.loads((PROCESSED / "source_manifest.json").read_text())
    assert len({r["file"] for r in rows}) == 60
    assert all(len(r["sha256"]) == 64 for r in rows)


def test_gallery_matches_events(ds):
    gallery = json.loads((PROCESSED / "images" / "manifest.json").read_text())
    for event in gallery["events"]:
        assert event["episode_id"] in ds["events"].episode_id.values
        assert len(event["images"]) == 2


def test_extreme_thresholds():
    y = np.array([0, 1, 0, 1])
    assert metrics.select_threshold(y, np.ones(4)) < 1
    assert metrics.select_threshold(y, np.array([0.1, 0.6, 0.4, 0.9])) == pytest.approx(0.5)


def test_calibration_edge():
    assert metrics.expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == 0
    assert (
        sum(b["count"] for b in metrics.calibration_table(np.array([1, 0]), np.array([1.0, 0.0])))
        == 2
    )


def test_alert_runs_break_at_gaps():
    hours = pd.date_range("2016-01-01", periods=4, freq="h").delete(2)
    assert len(metrics._alert_runs(hours, np.ones(3))) == 2


def test_missing_hours_select_nearest():
    dates = pd.to_datetime(["2015-10-01", "2015-10-03"])
    assert _row_index(dates, pd.Timestamp("2015-10-02")) == 0


@pytest.mark.parametrize("key", models.MODEL_ORDER)
def test_recorded_results(ds, scores, key):
    val = ds["split"] == "validation"
    test = ds["split"] == "test"
    result = json.loads((REPORTS / "metrics.json").read_text())["models"][key]
    cut = metrics.select_threshold(ds["y"][val], scores[key][val])
    assert cut == pytest.approx(result["threshold"])
    y = ds["y"][test]
    score = scores[key][test].astype(float)
    assert roc_auc_score(y, score) == pytest.approx(result["test"]["roc_auc"])
    assert average_precision_score(y, score) == pytest.approx(result["test"]["pr_auc"])
    coverage = metrics.event_coverage(
        ds["times"][test], score >= cut, ds["events"], "2016-01-01", "2017-01-01"
    )
    assert coverage == result["event_coverage"]["test"]


def test_saved_cnn(ds, scores):
    path = MODELS / "cnn_1d.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = models.load_cnn_checkpoint(path)
    vals = models.predict_cnn(
        model, ds["windows"][-15:], ckpt["window_mean"].numpy(), ckpt["window_std"].numpy()
    )
    np.testing.assert_allclose(vals, scores["cnn_1d"][-15:], atol=2e-6)


def test_saved_trees(ds, scores):
    model = joblib.load(MODELS / "hist_gradient_boosting.joblib")
    np.testing.assert_allclose(
        models.hgb_scores(model, ds["features"].tail(16)),
        scores["hist_gradient_boosting"][-16:],
        atol=1e-6,
    )
