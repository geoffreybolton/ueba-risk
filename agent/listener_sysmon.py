"""
Sysmon event listener.

Subscribes to the "Microsoft-Windows-Sysmon/Operational" channel using
EvtSubscribe, renders events as XML, converts them into flat dicts, and
invokes a callback for selected Event IDs.

Requires:
    - Windows with Sysmon configured
    - Python process running as Administrator
"""
import xml.etree.ElementTree as ET

import win32evtlog  # type: ignore

SYS_MON_CHANNEL = "Microsoft-Windows-Sysmon/Operational"
# Only forward a subset of Sysmon event IDs to the agent
MATCH_IDS = {1, 3, 10, 22}
# Filter by EventID in the query itself
XPATH = "*[System[(EventID=1 or EventID=3 or EventID=10 or EventID=22)]]"


def _xml_of(h_event) -> str:
    """Render a raw event handle to XML using EvtRender."""
    return win32evtlog.EvtRender(h_event, win32evtlog.EvtRenderEventXml)


def _strip_ns(elem: ET.Element) -> ET.Element:
    """
    Remove default XML namespaces in place so simple tag lookups work.

    EvtRender returns namespaced XML (for example, "{ns}System"). In this
    parser we strip the prefix so that calls like elem.find("System") work
    as expected.
    """
    for e in elem.iter():
        if isinstance(e.tag, str) and e.tag.startswith("{"):
            e.tag = e.tag.split("}", 1)[1]
    return elem


def _to_dict(xml: str) -> dict:
    """
    Parse Sysmon event XML into a flat dict.

    Extracts:
        - event_id: integer EventID from the <EventID> element.
        - timestamp: value of TimeCreated/@SystemTime.
        - one entry per <EventData><Data Name="...">value</Data>, keyed by
          Name with text as the value.

    Raises:
        ValueError: if the expected <System> block is missing.
    """
    e = ET.fromstring(xml)
    e = _strip_ns(e)

    sys = e.find("System")
    # If parsing fails, raise, so we can see the malformed event
    if sys is None:
        raise ValueError("No <System> in event XML")

    event_id = int(sys.find("EventID").text)
    ts = sys.find("TimeCreated").attrib.get("SystemTime")

    data_elems = e.findall("./EventData/Data")
    data = {(d.attrib.get("Name") or f"arg{i}"): (d.text or "")
            for i, d in enumerate(data_elems)}
    data["event_id"] = event_id
    data["timestamp"] = ts
    return data


def subscribe(callback, channel: str = SYS_MON_CHANNEL):
    """
    Subscribe to the Sysmon channel and forward selected events to a callback.

    Args:
        callback:
            Called once for each parsed event that matches the filter.
        channel:
            Event log channel path to subscribe to.

    Returns:
        A handle to the EvtSubscribe subscription.
    """

    # EvtSubscribe callback that receives actions and event handles from Win32
    # Only Deliver and Error actions are handled
    def _cb(action, ctx, h_event):
        if action == win32evtlog.EvtSubscribeActionDeliver:
            try:
                evt = _to_dict(_xml_of(h_event))
                if evt["event_id"] in MATCH_IDS:
                    callback(evt)
            except Exception as ex:
                # Surface parse issues during bring-up
                print(f"[listener] parse error: {ex}", flush=True)
        elif action == win32evtlog.EvtSubscribeActionError:
            print("[listener] subscription error callback", flush=True)
        return 0

    # Use keyword args so param order can't get mixed up
    h = win32evtlog.EvtSubscribe(
        ChannelPath=channel,
        Flags=win32evtlog.EvtSubscribeToFutureEvents,
        SignalEvent=None,
        Callback=_cb,
        Context=None,
        Query=None,
        Session=None,
        Bookmark=None
    )
    print("[listener] subscribed via EvtSubscribe", flush=True)
    return h
