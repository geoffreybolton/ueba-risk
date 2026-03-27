"""
Sysmon-based UEBA agent.

Subscribes to Sysmon events, maintains short- and long-window counters and
threat-intel hits, builds a feature vector per event, scores risk, and prints
a recommended action (LOG, CONTAIN, or BLOCK).
"""
import time, pathlib, re, sys
from listener_sysmon import subscribe
from windows import WindowCounters
from ti_bloom import TI
from scorer import model_prob, fuse

# Global in-memory state for streaming analytics
SEEN = set()  # First-seen process and parent-child combinations
PROC_IMAGE = {}  # PID to last image (fallback if Image missing)
DEDUPE = {}  # Last-seen timestamp per (eid, img, domain, dst) key

# Artifacts dir for bundled model and TI Bloom filters beside agent
ART_DIR = pathlib.Path(__file__).parent / "artifacts"

# Rolling counters for event keys over 5-minute and 1-hour windows
windows = WindowCounters()
# Threat-intel Bloom filter built from on-disk artifacts
ti = TI.from_dir(ART_DIR)

_sha256_re = re.compile(r"SHA256=([A-Fa-f0-9]{64})")


def _sha256_from_hashes_field(h: str | None):
    """
    Parse the Sysmon Hashes field and return the SHA256 hash, if present.

    Example:
        "SHA256=...;MD5=...;IMPHASH=..."

    Args:
        h:
            Hashes field taken from the event, e.g.
            "SHA256=...;MD5=...;IMPHASH=...".

    Returns:
        Lowercase SHA256 hex string if found, otherwise None.
    """
    if not h: return None
    m = _sha256_re.search(h)
    return m.group(1).lower() if m else None


def on_event(evt: dict):
    """
    Main Sysmon event handler.

    Normalizes key fields, updates rolling counters and first-seen state,
    enriches events with threat-intel scores, deduplicates bursty repeats,
    computes risk, and prints a recommended action.

    Args:
        evt:
            Parsed Sysmon event provided by the listener.
    """
    try:
        eid = int(evt["event_id"])

        # Normalize the DNS name early and skip PTR noise
        domain = (evt.get("QueryName") or "").strip().rstrip(".").lower()

        # Drop reverse-DNS (PTR) noise; Sysmon .arpa PTR rarely actionable
        if eid == 22 and domain.endswith(".arpa"):
            return

        # Dodge benign VMware LSASS access events
        if eid == 10 and (evt.get("SourceImage") or "").lower().endswith(
                "vmware-authd.exe"):
            return

        # Image field varies by Sysmon event, including process access
        if eid == 10:  # Process Access
            img = (evt.get("SourceImage") or "")
            tgt = (evt.get("TargetImage") or "")
        else:
            img = (evt.get("Image") or evt.get("SourceImage") or evt.get(
                "ImageLoaded") or "")
            tgt = ""

        pimg = (evt.get("ParentImage") or "")
        dst = (evt.get("DestinationIp") or "")

        # If Image missing, use PID so DNS and connect events stay linked
        pid = (evt.get("ProcessId") or evt.get("SourceProcessId") or "")
        if not img and pid:
            img = PROC_IMAGE.get(str(pid), "<unknown process>")

        # Update rolling frequency counters by event type
        if eid == 1:  # Process Create
            windows.add(("proc_create", img, pimg))
            # Remember PID to image mapping for future events that lack Image
            if pid:
                PROC_IMAGE[str(pid)] = img
        elif eid == 3:  # Network Connect
            windows.add(("net_conn", img, dst))

        # Look up counts once per key to avoid recomputing across features
        pc_counts = windows.counts(("proc_create", img, pimg))
        nc_counts = windows.counts(("net_conn", img, dst))

        # Core feature vector for the model and fusion logic
        features = {
            "proc_create_5m": pc_counts.get("count_300s", 0),
            "proc_create_1h": pc_counts.get("count_3600s", 0),
            "net_conn_5m": nc_counts.get("count_300s", 0),
            "net_conn_1h": nc_counts.get("count_3600s", 0),
            "first_time_proc": 1.0 if f"FT::{img}" not in SEEN else 0.0,
            "first_time_parent_child": (
                1.0 if f"PC::{pimg}->{img}" not in SEEN else 0.0
            ),
            "ti_hit": 0.0,
        }
        SEEN.add(f"FT::{img}")
        SEEN.add(f"PC::{pimg}->{img}")

        # TI lookup by domain and SHA256, if present
        sha256 = _sha256_from_hashes_field(evt.get("Hashes"))
        features["ti_hit"] = ti.score(domain=domain, sha256=sha256)

        # De-duplicate bursty repeats of the same (eid, image, domain, dst)
        # key within a short window to avoid flooding and double-counting
        now = time.time()
        key = (eid, img, domain, dst)
        last = DEDUPE.get(key)
        if last and (now - last) < 2.0:
            return
        DEDUPE[key] = now

        # Compute model probability and fuse it with TI and context signals
        p_cal, p_raw = model_prob(features)
        risk = fuse(rule_hit=0.0, ti_score=features["ti_hit"], gbm_prob=p_cal,
                    burst=0.0, peer_norm=0.0, controls_ok=True)

        # Ensure known-bad TI lands in block band even with cautious model
        if features["ti_hit"] >= 1.0:
            risk = max(risk, 0.95)  # Force block band for known-bad TI

        # Map the risk score into LOG, CONTAIN, or BLOCK bands
        action = "LOG"
        if risk >= 0.95:
            action = "BLOCK"
        elif risk >= 0.70:
            action = "CONTAIN"

        # Log a single-line summary suitable for tail -f and central logging
        print(
            f"{evt['timestamp']} id={eid} risk={risk:.3f} (raw={p_raw:.3f}) "
            f"action={action} "
            f"img={img} pid={pid} target={tgt} dst={dst} "
            f"ti={features['ti_hit']} domain={domain}")
    except Exception as e:
        # Keep the agent alive even if a single event is malformed
        print(f"[agent] Error handling event: {e}", file=sys.stderr)


if __name__ == "__main__":
    # Subscribe to the Sysmon event stream and run the agent loop
    h = subscribe(on_event)
    try:
        print(
            "Agent running. Open or close Notepad to generate Sysmon events "
            "(Event IDs 1 and 5).")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Exiting.")
