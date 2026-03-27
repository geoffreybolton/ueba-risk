"""Contract tests for the agent modules: windows, scorer, and ti_bloom."""
import inspect
import types
import pytest


def test_agent_modules_import(windows_mod, scorer_mod, tibloom_mod):
    """Fixtures should have successfully imported the core agent modules."""
    assert isinstance(windows_mod, types.ModuleType)
    assert isinstance(scorer_mod, types.ModuleType)
    assert isinstance(tibloom_mod, types.ModuleType)


def test_scorer_public_contract(scorer_mod):
    """The scorer module should expose model_prob and/or fuse as callables."""
    has_model_prob = hasattr(scorer_mod, "model_prob") and callable(
        scorer_mod.model_prob)
    has_fuse = hasattr(scorer_mod, "fuse") and callable(scorer_mod.fuse)
    assert has_model_prob or has_fuse, ("expected model_prob and/or fuse in "
                                        "scorer module")


def test_fuse_accepts_named_args_if_present(scorer_mod):
    """
    If fuse() is provided, it should accept keyword arguments that match
    its signature and return a numeric risk score.
    """
    fuse = getattr(scorer_mod, "fuse", None)
    if fuse is None:
        pytest.skip("fuse() not provided in scorer")
    sig = inspect.signature(fuse)
    # Start with reasonable defaults, then filter to what fuse() expects
    candidate = {
        "rule_hit": 0.0,
        "ti_score": 0.0,
        "gbm_prob": 0.1,
        "burst": 0.0,
        "peer_norm": 0.0,
        "controls_ok": True,
    }
    kwargs = {k: candidate[k] for k in sig.parameters.keys() if k in candidate}
    result = fuse(**kwargs)
    assert isinstance(result,
                      (int, float)), "fuse() should return a numeric risk"


def test_ti_score_contract(tibloom_mod, artifacts_dir):
    """
    TI.from_dir() should load without error, and TI.score() should return
    a bounded float when called on obviously synthetic indicators.
    """
    TI = getattr(tibloom_mod, "TI", None)
    if TI is None:
        pytest.skip("TI class not found in ti_bloom module")

    # Initialize TI from the same artifacts the agent uses at runtime
    ti = TI.from_dir(artifacts_dir)

    # score() should exist and return a bounded float
    score = getattr(ti, "score", None)
    if score is None:
        pytest.skip("TI.score not found")

    # Choose indicators that shouldn't appear in the TI sets
    val = score(
        domain="this-domain-should-not-exist.invalid",
        sha256="0" * 64,
    )

    assert isinstance(val, (int, float))
    assert 0.0 <= float(val) <= 1.0
