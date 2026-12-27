"""
SKYBRIDGE Telemetry Bus.
Provides pub/sub telemetry distribution, time-synchronized in-memory buffering,
and high-throughput Apache Parquet persistence.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from skybridge.core.telemetry import SkybridgeTelemetryPacket


class TelemetryBus:
    """
    Central telemetry routing bus.
    Collects packets from simulators, dispatches to safety arbiters and loggers,
    and flushes to Parquet columnar storage.
    """
    def __init__(self, buffer_capacity: int = 100000):
        self.buffer_capacity = buffer_capacity
        self._buffer: list[SkybridgeTelemetryPacket] = []
        self._subscribers: list[Callable[[SkybridgeTelemetryPacket], None]] = []

    def subscribe(self, callback: Callable[[SkybridgeTelemetryPacket], None]) -> None:
        """Register a callback to receive packets in real-time."""
        self._subscribers.append(callback)

    def publish(self, packet: SkybridgeTelemetryPacket) -> None:
        """Publish a new telemetry packet to all subscribers and append to buffer."""
        self._buffer.append(packet)
        if len(self._buffer) > self.buffer_capacity:
            self._buffer.pop(0)

        for callback in self._subscribers:
            try:
                callback(packet)
            except Exception:  # noqa: S110, BLE001
                # Catch subscriber errors to avoid breaking telemetry pipeline
                pass

    def get_latest_packet(self) -> SkybridgeTelemetryPacket | None:
        """Return the most recently received packet."""
        return self._buffer[-1] if self._buffer else None

    def get_all_packets(self) -> list[SkybridgeTelemetryPacket]:
        """Return a copy of all buffered packets."""
        return list(self._buffer)

    def clear(self) -> None:
        """Clear in-memory packet buffer."""
        self._buffer.clear()

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all buffered packets to a flat pandas DataFrame."""
        if not self._buffer:
            return pd.DataFrame()
        records = [pkt.to_flat_dict() for pkt in self._buffer]
        return pd.DataFrame.from_records(records)

    def save_parquet(self, file_path: str) -> None:
        """
        Serialize buffered telemetry directly to Apache Parquet format.
        Ensures rapid columnar reads and zero-copy slicing for downstream analytics.
        """
        df = self.to_dataframe()
        if df.empty:
            return
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        table = pa.Table.from_pandas(df)
        pq.write_table(table, file_path, compression="snappy")
