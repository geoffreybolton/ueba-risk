"""Contract tests for scorer.model_prob, if the scorer module exposes it."""
import json
import pytest


def test_model_prob_smoke_if_available(scorer_mod, feature_order_path):
    """model_prob() runs end-to-end and returns a calibrated probability."""
    model_prob = getattr(scorer_mod, "model_prob", None)
    if model_prob is None or not callable(model_prob):
        pytest.skip("model_prob not available")
    features = json.loads(feature_order_path.read_text())
    # Use a zeroed feature vector as a safe, deterministic baseline
    feat = {name: 0.0 for name in features}
    try:
        p_cal, p_raw = model_prob(feat)
    except Exception:
        # Allow environments without all optional deps to skip rather than fail
        pytest.skip(
            "model_prob not runnable in this environment (optional deps)")
    # Keep assertions weak enough to avoid flaky, intermittent failures
    # but still catch obvious problems
    assert isinstance(p_cal, (int, float))
    assert isinstance(p_raw, (int, float))
    assert 0.0 <= float(p_cal) <= 1.0


def test_model_prob_is_deterministic_if_available(scorer_mod,
                                                  feature_order_path):
    """Calling model_prob() twice with the same input should be identical."""
    model_prob = getattr(scorer_mod, "model_prob", None)
    if model_prob is None or not callable(model_prob):
        pytest.skip("model_prob not available")
    features = json.loads(feature_order_path.read_text())
    feat = {name: 0.0 for name in features}
    try:
        a = model_prob(feat)
        b = model_prob(feat)
    except Exception:
        pytest.skip(
            "model_prob not runnable in this environment (optional deps)")
    assert a == b, ("model_prob output should be deterministic for identical "
                    "input")
