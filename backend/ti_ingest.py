#!/usr/bin/env python
"""
Build endpoint threat-intel bundles from TAXII/STIX feeds or simple text files.

This script collects indicators (domains and SHA256 hashes), optionally builds
Bloom filters (if pybloom_live is installed), and writes text lists
(ti_domains.txt, ti_sha256.txt), optional Bloom filters (ti_domains.bloom,
ti_sha256.bloom), and a small manifest.json into an output directory
(default: dist_ti).

Example:
    Build from a TAXII feed (requires taxii2-client and stix2):
        $ python ti_ingest.py --taxii https://example-taxii.server/taxii/ \
            --out dist_ti

    Build from text files (one indicator per line, # for comments):
        $ python ti_ingest.py --from-files \
            sources/domains.txt \
            sources/sha256.txt \
            --out dist_ti
"""
import argparse, pathlib, json, time, pickle
from typing import Iterable, Tuple


def _log(msg: str):
    """Simple timestamp-free log prefix for this tool."""
    print(f"[ti_ingest] {msg}", flush=True)


def _iter_txt(domains_path: pathlib.Path, sha256_path: pathlib.Path) -> \
Iterable[Tuple[str, str]]:
    """
    Yield indicators from plain text files.

    Each file is optional. If present, each non-blank line that does not start
    with # is stripped, lowercased, and treated as an indicator: domain lines
    come from the domains file and SHA256 lines come from the SHA256 file.

    Yields:
        (value, kind) where kind is "domain" or "sha256".
    """
    if domains_path.exists():
        for line in domains_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                yield (line.lower(), "domain")
    if sha256_path.exists():
        for line in sha256_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                yield (line.lower(), "sha256")


def _iter_taxii(server_url: str) -> list[Tuple[str, str]]:
    """
    Pull indicators from a TAXII 2.0 server (STIX bundles).

    Requires the taxii2-client and stix2 libraries.

    Returns:
        A list of (value, kind) tuples, where kind is "domain" or "sha256". On
        failure or if dependencies are missing, returns an empty list.
    """
    try:
        from taxii2client.v20 import Server
        from stix2 import parse
    except Exception as e:
        _log(
            "TAXII/STIX libraries not installed. pip install taxii2-client "
            "stix2")
        return []
    ind = []
    try:
        srv = Server(server_url)
        for root in srv.api_roots:
            for coll in root.collections:
                bundle = coll.get_objects()
                for o in bundle.get("objects", []):
                    try:
                        obj = parse(o, allow_custom=True)
                    except Exception:
                        continue
                    if getattr(obj, "type", "") == "indicator":
                        patt = getattr(obj, "pattern", "") or ""
                        # Parse common STIX patterns: domains and SHA256 hashes
                        if "domain-name:value" in patt and "'" in patt:
                            try:
                                val = patt.split("'")[1].lower()
                                ind.append((val, "domain"))
                            except Exception:
                                pass
                        if "file:hashes.'SHA-256'" in patt and "'" in patt:
                            try:
                                parts = patt.split("'")
                                if len(parts) >= 4:
                                    val = parts[3].lower()
                                    ind.append((val, "sha256"))
                            except Exception:
                                pass
    except Exception as e:
        _log(f"TAXII fetch failed: {e}")
    return ind


def main():
    """
    CLI entrypoint: parse args, collect indicators, dedupe, export bundles.

    Sources:
        - TAXII server (--taxii)
        - Plain text files (--from-files domains.txt sha256.txt)
    Outputs:
        - *.txt files, optional *.bloom files, and manifest.json in the --out
          directory.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxii", help="TAXII server URL", nargs="?")
    ap.add_argument("--from-files", dest="from_files",
                    help="domains.txt sha256.txt", nargs=2)
    ap.add_argument("--out", default="dist_ti")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    indicators = []
    # Pull indicators from TAXII if a server URL was provided
    if args.taxii:
        _log(f"Pulling TAXII: {args.taxii}")
        indicators.extend(_iter_taxii(args.taxii))
    # Pull indicators from text files if paths were provided
    if args.from_files:
        domains_p = pathlib.Path(args.from_files[0])
        sha256_p = pathlib.Path(args.from_files[1])
        _log(f"Reading TXT indicators: {domains_p}, {sha256_p}")
        indicators.extend(list(_iter_txt(domains_p, sha256_p)))

    # Remove duplicate (value, kind) indicator pairs
    seen = set()
    dedup = []
    for v, k in indicators:
        key = (v, k)
        if key not in seen:
            seen.add(key)
            dedup.append((v, k))
    indicators = dedup
    _log(f"Collected {len(indicators)} indicators")

    # Always export TXT lists as a generic, portable format
    doms = [v for v, k in indicators if k == "domain"]
    shas = [v for v, k in indicators if k == "sha256"]
    (out / "ti_domains.txt").write_text("\n".join(doms) + "\n",
                                        encoding="utf-8")
    (out / "ti_sha256.txt").write_text("\n".join(shas) + "\n",
                                       encoding="utf-8")

    # Export Bloom filters if pybloom_live is available
    bloom_ok = False
    try:
        from pybloom_live import ScalableBloomFilter
        # Use separate Bloom filters (and error rates) for domains and hashes
        dbf = ScalableBloomFilter(error_rate=1e-4)
        sbf = ScalableBloomFilter(error_rate=1e-6)
        for d in doms: dbf.add(d)
        for s in shas: sbf.add(s)
        with open(out / "ti_domains.bloom", "wb") as f:
            pickle.dump(dbf, f)
        with open(out / "ti_sha256.bloom", "wb") as f:
            pickle.dump(sbf, f)
        bloom_ok = True
    except Exception as e:
        _log(f"Bloom export skipped (pybloom_live missing?): {e}")

    # Write a manifest for downstream tooling and debugging
    (out / "manifest.json").write_text(json.dumps({
        "generated_at": int(time.time()),
        "counts": {"domains": len(doms), "sha256": len(shas)},
        "bloom": bloom_ok,
        "schema": "v1"
    }, indent=2), encoding="utf-8")

    _log(f"Done. Files in: {out.resolve()}")


if __name__ == "__main__":
    main()
