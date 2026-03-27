"""Sanity checks for feature_order.json and calibrator.json."""
import json
import math


def test_feature_order_json_valid(feature_order_path):
    """feature_order.json should be a nonempty list of unique feature names."""
    data = json.loads(feature_order_path.read_text())
    assert isinstance(data, list), "feature_order.json must be a JSON list"
    assert all(isinstance(x, str) for x in
               data), "all feature names should be strings"
    # Duplicate feature names usually mean an export bug
    assert len(data) == len(set(data)), "feature_order contains duplicates"
    # An empty list means no features were exported; almost always means
    # misconfiguration, not a valid model
    assert len(data) > 0, "feature_order.json is empty"


def test_calibrator_monotonic_and_bounded(calibrator_path):
    """calibrator.json should define a monotone mapping in [0,1]."""
    cal = json.loads(calibrator_path.read_text())
    # Minimal contract: x and y exist, are lists, and have at least two points
    x = cal.get("x")
    y = cal.get("y")
    assert isinstance(x, list) and isinstance(y, list), ("calibrator needs x "
                                                         "and y lists")
    assert len(x) == len(y) and len(x) > 1, "x and y must be same len and > 1"
    # Calibration sanity checks: numeric, non-decreasing, and in [0,1]
    last_x = -math.inf
    last_y = -math.inf
    for xi, yi in zip(x, y):
        assert isinstance(xi, (int, float)) and isinstance(yi, (
            int, float)), "x,y values must be numeric"
        assert xi >= last_x, "x must be non-decreasing"
        assert yi >= last_y, "y must be non-decreasing"
        assert 0.0 <= yi <= 1.0, "y must stay in [0,1]"
        last_x, last_y = xi, yi
