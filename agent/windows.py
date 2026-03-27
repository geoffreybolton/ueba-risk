from collections import defaultdict, deque
import time


class WindowCounters:
    """
    Maintain rolling event counts over one or more time windows.

    Keys are arbitrary values, often tuples like:
    `("proc_create", img, parent_img)`.

    For each window size (in seconds) we keep a deque of timestamps per key and
    lazily drop entries that fall outside the window when adding or querying.
    """

    def __init__(self, windows=(300, 3600)):
        """
        Args:
            windows:
                Window lengths in seconds (for example, 300, 3600). Stored
                sorted ascending.
        """
        self.windows = tuple(sorted(windows))
        self._q = {w: defaultdict(deque) for w in self.windows}

    def add(self, key: tuple, t=None):
        """
        Record an event occurrence for `key` at time `t` (or at the
        current time).

        Args:
            key:
                Identifier used to group events, usually a tuple such as
                `("proc_create", img, parent_img)`.
            t:
                Time of the event. If omitted, the current time is used.
        """
        t = t or time.time()
        for w in self.windows:
            dq = self._q[w][key]
            dq.append(t)
            cut = t - w
            while dq and dq[0] < cut:
                dq.popleft()

    def counts(self, key: tuple):
        """
        Return counts for `key` in each configured window.

        Keys in the result are of the form "count_300s", "count_3600s", etc.
        If the key has never been seen for a window, the count is 0.

        Args:
            key:
                Same key you passed to add(). Returns counts for this key.

        Returns:
            Dict mapping "count_{window}s" to the number of events in that
            window.
        """
        now = time.time()
        out = {}
        for w in self.windows:
            dq = self._q[w].get(key, deque())
            while dq and dq[0] < now - w:
                dq.popleft()
            out[f"count_{w}s"] = len(dq)
        return out
