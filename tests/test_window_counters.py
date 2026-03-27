"""Behavioral test for WindowCounters: trimming and time-based behavior."""
import re


def test_window_counters_trim_and_reproducible(monkeypatch, windows_mod):
    """WindowCounters should trim old events correctly under a fixed clock."""
    # Control time with a fake clock so time-based behavior is deterministic.
    t = {'now': 1_000_000.0}

    def fake_time():
        return t['now']

    # Patch the time used inside the module
    monkeypatch.setattr(windows_mod.time, "time", fake_time, raising=True)

    # Prefer small windows for fast tests and use defaults if unsupported
    try:
        wc = windows_mod.WindowCounters(windows=[5, 10])
    except TypeError:
        wc = windows_mod.WindowCounters()

    key = ("proc_create", "img.exe", "parent.exe")
    wc.add(key)  # at t0
    counts = wc.counts(key)
    # counts() should return a non-empty mapping from window name to count
    assert isinstance(counts,
                      dict) and counts, ("counts() should return a non-empty "
                                         "dict")

    # Extract numeric window durations from keys like "count_300s"
    win_durations = []
    for k in counts.keys():
        m = re.match(r"count_(\d+)s$", str(k))
        if m:
            win_durations.append(int(m.group(1)))
    assert len(win_durations) >= 1, "expected at least one rolling window"
    wmin = min(win_durations)
    wmax = max(win_durations)

    # Immediately after add(), all windows should report at least one event
    assert all(v >= 1 for v in
               counts.values()), "counts should be >=1 right after add"

    # Advance time just past the smallest window: that one should drop to 0,
    # while the largest window still includes the event
    t['now'] += (wmin + 1)
    c2 = wc.counts(key)
    for k, v in c2.items():
        m = re.match(r"count_(\d+)s$", str(k))
        dur = int(m.group(1))
        if dur == wmin and wmin != wmax:
            assert v == 0, "smallest window should have trimmed to 0"
        elif dur == wmax:
            assert v >= 1, "largest window should still include the event"

    # Finally move time past the largest window; all counts should be 0
    t['now'] += (wmax + 1)
    c3 = wc.counts(key)
    assert all(v == 0 for v in
               c3.values()), "all windows should be 0 after enough time passes"
