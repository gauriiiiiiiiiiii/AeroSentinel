"""NS-3 integration seam.

The platform trains on telemetry expressed as
:class:`~..data.schemas.TelemetryRecord` streams. The grounded simulator in
:mod:`.simulator` is one producer of that stream; a real NS-3 deployment is
another. This module defines the contract an NS-3 adapter must satisfy so it can
be dropped in without touching the data/model/routing layers.

To wire real NS-3:

1.  Run an NS-3 scenario (e.g. a WiFi/adhoc + mobility model) and emit per-link
    flow-monitor stats per timestep.
2.  Implement :func:`load_ns3_telemetry` to parse those traces into
    ``TelemetryRecord`` rows, mapping NS-3 quantities to the telemetry fields
    (RxPower->rssi, SNR->snr, node distance->distance_m, and whether the flow
    delivered->link_up).
3.  Point the dataset builder at this loader instead of ``simulate_scenario``.

Nothing else in the stack changes, because everything downstream depends only on
``TelemetryRecord``.
"""

from __future__ import annotations

from pathlib import Path

from uav_routing.data.schemas import TelemetryRecord


def load_ns3_telemetry(trace_path: str | Path, scenario_id: str) -> list[TelemetryRecord]:
    """Parse NS-3 flow-monitor traces into telemetry records.

    Not yet implemented — this is the documented integration point. Raising here
    (rather than silently returning synthetic data) keeps the "NS-3 seam, not
    NS-3 integration" boundary honest.
    """
    raise NotImplementedError(
        "NS-3 trace ingestion is a planned integration point. The platform "
        "currently trains on the grounded synthetic simulator; implement this "
        "function to parse NS-3 flow-monitor output into TelemetryRecord rows."
    )
