"""
Threat-intel lookup for domains and SHA256 hashes.

Loads Bloom filters from disk when available and otherwise falls back to
plain Python sets built from ti_domains.txt and ti_sha256.txt indicator lists.

Main entry points:
    - TI.from_dir(path): load threat-intel structures from a directory.
    - TI.score(domain=..., sha256=...): return 1.0 if any indicator is present,
      otherwise 0.0.
"""
import pathlib, pickle


class _SetWrapper:
    """Fallback when Bloom pickles aren't available: use Python sets."""

    def __init__(self, values=None):
        self._s = set(values or [])

    def __contains__(self, item):
        return item in self._s


class TI:
    """Threat-intel container for domains and SHA256 hashes."""

    def __init__(self, dom_bf, sha_bf):
        """
        Args:
            dom_bf:
                Bloom filter or _SetWrapper-like object for domains.
            sha_bf:
                Bloom filter or _SetWrapper-like object for SHA256 hashes.
        """
        self.domains = dom_bf
        self.hashes = sha_bf

    @classmethod
    def from_dir(cls, dir_path):
        """
        Load threat-intel structures from a directory.

        Prefers Bloom filter pickles (ti_domains.bloom, ti_sha256.bloom).
        If these are missing or unreadable, falls back to plain text lists
        (ti_domains.txt, ti_sha256.txt).

        Returns:
            TI instance backed by Bloom filters or plain sets.
        """
        p = pathlib.Path(dir_path)
        # Prefer Bloom filter pickles for fast, compact membership checks
        dom, sha = None, None
        try:
            dom = pickle.load(open(p / "ti_domains.bloom", "rb"))
            sha = pickle.load(open(p / "ti_sha256.bloom", "rb"))
        except Exception:
            # Fall back to plain .txt lists, which are straightforward
            # but use more memory than Bloom filters
            dom_txt = (p / "ti_domains.txt").read_text(
                encoding="utf-8").splitlines() if (
                    p / "ti_domains.txt").exists() else []
            sha_txt = (p / "ti_sha256.txt").read_text(
                encoding="utf-8").splitlines() if (
                    p / "ti_sha256.txt").exists() else []
            dom = _SetWrapper(
                [d.strip().lower() for d in dom_txt if d.strip()])
            sha = _SetWrapper(
                [s.strip().lower() for s in sha_txt if s.strip()])
        return cls(dom, sha)

    def score(self, domain: str | None = None,
              sha256: str | None = None) -> float:
        """
        Return a simple TI score for the given indicators.

        Args:
            domain:
                Domain name to check. If provided and present in TI, it
                contributes to the score.
            sha256:
                SHA256 hash to check. If provided and present in TI, it
                contributes to the score.

        Returns:
            1.0 if any provided indicator is present in TI, otherwise 0.0.
        """
        s = 0.0
        if domain and (domain.lower() in self.domains):
            s = max(s, 1.0)
        if sha256 and (sha256.lower() in self.hashes):
            s = max(s, 1.0)
        return s
