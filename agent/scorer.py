"""
Model scoring and risk fusion.

Loads a GBM model from ONNX together with a 1D calibration curve. If the
model artifacts or onnxruntime are unavailable, it uses a hand-tuned logistic
fallback model and an identity calibration instead.

Main entry points:
    - model_prob(features): return (p_calibrated, p_raw).
    - fuse(rule_hit, ti_score, gbm_prob, burst, peer_norm, controls_ok):
      combine signals into a risk score in [0, 1].
"""
import json, numpy as np, pathlib

ARTIFACT_DIR = pathlib.Path(__file__).parent / "artifacts"
ONNX_PATH = ARTIFACT_DIR / "gbm.onnx"
CAL_PATH = ARTIFACT_DIR / "calibrator.json"
FEAT_PATH = ARTIFACT_DIR / "feature_order.json"

# Default feature order used if feature_order.json is missing or malformed
DEFAULT_FEATURE_ORDER = [
    "proc_create_5m", "proc_create_1h", "net_conn_5m", "net_conn_1h",
    "first_time_proc", "first_time_parent_child", "ti_hit"
]

# Load the calibration curve if present. Otherwise, use identity on [0, 1]
try:
    _cal = json.loads((CAL_PATH).read_text("utf-8"))
except Exception:
    xs = np.linspace(0, 1, 101)
    _cal = {"x": xs.tolist(), "y": xs.tolist(), "schema": "identity"}


def _calibrate(p_raw: float) -> float:
    """Map a raw probability through the 1D calibration curve."""
    return float(np.interp(p_raw, _cal["x"], _cal["y"]))


_use_onnx = False
FEATURE_ORDER = DEFAULT_FEATURE_ORDER

# Load the feature order used by the ONNX model if available
try:
    FEATURE_ORDER = json.loads((FEAT_PATH).read_text("utf-8"))
except Exception:
    pass

# Initialize ONNX Runtime session if the model artifacts are present
try:
    import onnxruntime as rt  # type: ignore

    if ONNX_PATH.exists():
        _sess = rt.InferenceSession(str(ONNX_PATH),
                                    providers=["CPUExecutionProvider"])
        _use_onnx = True
except Exception:
    _use_onnx = False
    _sess = None


def _onnx_prob(features: dict) -> float:
    """
    Run the ONNX GBM model and return a raw probability.

    Missing features default to 0.0. Feature ordering is taken from
    FEATURE_ORDER.
    """
    x = np.array([[float(features.get(k, 0.0)) for k in FEATURE_ORDER]],
                 dtype=np.float32)
    outs = _sess.run(None, {"input": x})
    arrs = [o for o in outs if isinstance(o, np.ndarray)]
    probs = np.asarray(arrs[0] if arrs else outs[0])
    # Support both multi-class [N, C] and single-output [N, 1] layouts
    return float(probs[0, -1]) if probs.ndim == 2 and probs.shape[
        1] >= 2 else float(probs.ravel()[0])


def _fallback_prob(features: dict) -> float:
    """
    Logistic fallback model used when ONNX inference is unavailable.

    Provides a stable baseline so the agent can run even when model artifacts
    are missing (for example, on a test box).
    """
    w = {
        "proc_create_5m": 0.06,
        "proc_create_1h": 0.02,
        "net_conn_5m": 0.05,
        "net_conn_1h": 0.02,
        "first_time_proc": 0.9,
        "first_time_parent_child": 0.7,
        "ti_hit": 3.0
    }
    b = -3.5
    z = b + sum(w.get(k, 0.0) * float(features.get(k, 0.0)) for k in
                DEFAULT_FEATURE_ORDER)
    return float(1.0 / (1.0 + np.exp(-z)))


def model_prob(features: dict) -> tuple[float, float]:
    """
    Compute calibrated and raw model probabilities for a feature dict.

    Uses the ONNX model when available and falls back to a logistic model if
    artifacts or runtime support are missing.

    Returns:
        (p_cal, p_raw):
            p_cal:
                Calibrated probability after applying the 1D calibrator.
            p_raw:
                Raw probability from the model (ONNX or fallback).
    """
    if _use_onnx:
        try:
            p_raw = _onnx_prob(features)
        except Exception:
            p_raw = _fallback_prob(features)
    else:
        p_raw = _fallback_prob(features)
    p_cal = _calibrate(p_raw)
    return p_cal, p_raw


def fuse(rule_hit, ti_score, gbm_prob, burst, peer_norm, controls_ok):
    """
    Combine rule, TI, model, and context signals into a risk score.

    Args:
        rule_hit:
            Rule-engine or signature score in [0, 1].
        ti_score:
            Threat-intel score (for example, Bloom filter hits).
        gbm_prob:
            Model probability from model_prob().
        burst:
            Burstiness score for recent event frequency, where higher values
            indicate short-term spikes in activity
        peer_norm:
            Normalization relative to peer behavior (higher = more typical).
        controls_ok:
            Whether host controls (AV, EDR, etc.) appear healthy.

    Returns:
        Risk score in [0, 1], where higher means higher risk.
    """
    # Linear fusion with clipping to [0, 1]
    risk = (0.35 * float(rule_hit) + 0.40 * float(ti_score) + 0.25 * float(
        gbm_prob) + 0.15 * float(burst)
            - 0.10 * float(peer_norm) - 0.05 * (1 if controls_ok else 0))
    return max(0.0, min(1.0, risk))
