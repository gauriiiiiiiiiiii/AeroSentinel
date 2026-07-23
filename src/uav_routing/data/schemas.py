from dataclasses import dataclass


@dataclass(frozen=True)
class TelemetryRecord:
    """One directed-link observation at a single timestep.

    The RF fields (``rssi``, ``snr``, ``distance_m``) are the *observable*
    telemetry used as model features, each corrupted by per-frame observation
    noise so no single frame reliably reveals link quality. ``link_up`` is the
    ground-truth link state at this timestep; it is an OUTCOME used only to
    construct labels downstream and must never be fed to the model as a feature.
    """

    timestamp: int
    scenario_id: str
    source: str
    target: str
    rssi: float
    snr: float
    distance_m: float
    link_up: bool  # ground-truth: link usable this step (label source, not a feature)


@dataclass(frozen=True)
class SequenceSample:
    """A fixed-length feature window with a binary link-failure label.

    ``label`` is 1.0 if the link fails within the prediction horizon following
    the window, else 0.0. ``features`` contains only observable telemetry.
    """

    features: list[list[float]]
    label: float
    source: str
    target: str
    scenario_id: str
