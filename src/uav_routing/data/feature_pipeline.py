"""Turn raw telemetry into leakage-safe, labeled training sequences.

Label definition (binary link-failure prediction):
    For a window ending at time ``t``, the label is 1.0 if the link is DOWN at
    any step in the horizon ``(t, t + prediction_horizon]``, else 0.0. This asks
    the model "will this link fail soon?" — the quantity routing actually needs.

Leakage safety:
    - Features are strictly the observable telemetry (never ``link_up``).
    - Windows are built per (scenario, source, target) time series in temporal
      order; the horizon used for the label is never included in the features.
    - Train/val/test splitting is done by TIME BLOCK within each series (see
      :func:`temporal_split`), never by random row, so future frames cannot leak
      into training.
"""

from __future__ import annotations

from collections import defaultdict

from uav_routing.data.schemas import SequenceSample, TelemetryRecord

# Feature order is fixed and shared with inference; keep in one place.
# Deliberately only raw, noisy per-frame telemetry: no pre-smoothed history
# feature, so a model must denoise the trajectory itself to predict failure.
FEATURE_NAMES: tuple[str, ...] = ("rssi", "snr", "distance_m")
FEATURE_DIM = len(FEATURE_NAMES)


def _record_to_feature_vector(record: TelemetryRecord) -> list[float]:
    """Observable telemetry only — deliberately excludes ``link_up``."""
    return [
        record.rssi,
        record.snr,
        record.distance_m,
    ]


def _group_series(
    records: list[TelemetryRecord],
) -> dict[tuple[str, str, str], list[TelemetryRecord]]:
    """Group records into time-ordered series keyed by (scenario, source, target)."""
    grouped: dict[tuple[str, str, str], list[TelemetryRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.scenario_id, record.source, record.target)].append(record)
    for series in grouped.values():
        series.sort(key=lambda r: r.timestamp)
    return grouped


def build_sequence_samples(
    records: list[TelemetryRecord],
    sequence_length: int,
    prediction_horizon: int,
) -> list[SequenceSample]:
    """Build fixed windows with a binary "fails within horizon" label."""
    samples: list[SequenceSample] = []

    for (scenario_id, source, target), series in _group_series(records).items():
        features = [_record_to_feature_vector(item) for item in series]

        last_start = len(series) - sequence_length - prediction_horizon
        for start in range(0, last_start + 1):
            end = start + sequence_length
            horizon = series[end : end + prediction_horizon]

            # Positive if the link goes down anywhere in the horizon window.
            fails = any(not item.link_up for item in horizon)
            samples.append(
                SequenceSample(
                    features=features[start:end],
                    label=1.0 if fails else 0.0,
                    source=source,
                    target=target,
                    scenario_id=scenario_id,
                )
            )

    return samples


def temporal_split(
    records: list[TelemetryRecord],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[list[TelemetryRecord], list[TelemetryRecord], list[TelemetryRecord]]:
    """Split records into train/val/test by TIME within each scenario.

    Splitting by timestamp (not by row) prevents temporal leakage: the model is
    validated and tested on frames that occur strictly after those it trained
    on. Returns ``(train, val, test)``.
    """
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("Require 0 < train_frac, val_frac >= 0, train+val < 1.")

    by_scenario: dict[str, list[TelemetryRecord]] = defaultdict(list)
    for record in records:
        by_scenario[record.scenario_id].append(record)

    train: list[TelemetryRecord] = []
    val: list[TelemetryRecord] = []
    test: list[TelemetryRecord] = []

    for scenario_records in by_scenario.values():
        timestamps = sorted({r.timestamp for r in scenario_records})
        if not timestamps:
            continue
        train_cut = timestamps[int(len(timestamps) * train_frac)]
        val_cut = timestamps[int(len(timestamps) * (train_frac + val_frac))]

        for record in scenario_records:
            if record.timestamp < train_cut:
                train.append(record)
            elif record.timestamp < val_cut:
                val.append(record)
            else:
                test.append(record)

    return train, val, test
