"""Sanity check for the bundled Sysmon configuration XML."""
import xml.etree.ElementTree as ET
import pytest


def test_sysmon_config_is_wellformed_xml(repo_root):
    """sysmon-min.xml should exist and parse as non-trivial XML."""
    cfg = repo_root / "sysmon-min.xml"
    if not cfg.exists():
        pytest.skip("sysmon-min.xml not present at repo root")
    # Parse should succeed and produce a root element
    tree = ET.parse(cfg)
    root = tree.getroot()
    assert root is not None
    # There should be more than just the root node
    assert len(list(root.iter())) > 1
