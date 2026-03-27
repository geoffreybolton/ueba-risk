"""
Shared pytest fixtures for UEBA agent and backend tests.

Includes helpers to locate the repo root, load agent modules, and find
artifacts such as calibrator.json and feature_order.json.
"""
import types
import pathlib
import importlib.util
import pytest


# Path helpers and dynamic module loading
@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    """Return the repository root, assuming tests/ lives directly under it."""
    here = pathlib.Path(__file__).resolve()
    return here.parent.parent


def _load_module_from(rel_path: str, name: str) -> types.ModuleType:
    """
    Load a module from a given path under a specific name.

    If the file is missing, the calling test will be skipped instead of
    failing.
    """
    p = pathlib.Path(rel_path)
    if not p.exists():
        pytest.skip(f"module {name} not present at {rel_path}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# Agent modules
@pytest.fixture(scope="session")
def windows_mod(repo_root):
    """Dynamically load agent/windows.py if present. Skip tests otherwise."""
    rel = repo_root / "agent" / "windows.py"
    if not rel.exists():
        pytest.skip("agent/windows.py not found")
    return _load_module_from(str(rel), "agent_windows")


@pytest.fixture(scope="session")
def scorer_mod(repo_root):
    """Dynamically load agent/scorer.py if present. Skip tests otherwise."""
    rel = repo_root / "agent" / "scorer.py"
    if not rel.exists():
        pytest.skip("agent/scorer.py not found")
    return _load_module_from(str(rel), "agent_scorer")


@pytest.fixture(scope="session")
def tibloom_mod(repo_root):
    """
    Dynamically load agent/ti_bloom.py.

    Optional dependencies (e.g., pybloom_live) might be missing. In that case,
    tests using this fixture are skipped rather than failed.
    """
    rel = repo_root / "agent" / "ti_bloom.py"
    if not rel.exists():
        pytest.skip("agent/ti_bloom.py not found")
    try:
        return _load_module_from(str(rel), "agent_ti_bloom")
    except ModuleNotFoundError as e:
        pytest.skip(f"optional dependency missing for ti_bloom: {e}")


# Artifacts
@pytest.fixture(scope="session")
def artifacts_dir(repo_root) -> pathlib.Path:
    """
    Locate an artifacts directory to use in tests.

    Preference order:
        1. agent/artifacts
        2. backend/dist_model
        3. backend/dist_ti
    """
    candidates = [
        repo_root / "agent" / "artifacts",
        repo_root / "backend" / "dist_model",
        repo_root / "backend" / "dist_ti",
    ]
    for c in candidates:
        if c.exists():
            return c
    pytest.skip(
        "No artifacts directory found (checked agent/artifacts and "
        "backend/dist_*)")


@pytest.fixture(scope="session")
def calibrator_path(artifacts_dir):
    """Path to calibrator.json, or skip if it's not present."""
    p = artifacts_dir / "calibrator.json"
    if not p.exists():
        pytest.skip("calibrator.json not found in artifacts directory")
    return p


@pytest.fixture(scope="session")
def feature_order_path(artifacts_dir):
    """Path to feature_order.json, or skip if it's not present."""
    p = artifacts_dir / "feature_order.json"
    if not p.exists():
        pytest.skip("feature_order.json not found in artifacts directory")
    return p
