"""
SKYBRIDGE Simulation Replay and Telemetry Analysis Engine.
Provides deterministic time-series playback and state reconstruction from Parquet blackboxes.
"""

from __future__ import annotations
from typing import List, Generator, Optional
import pandas as pd
import pyarrow.parquet as pq

from skybridge.core.telemetry import (
    SkybridgeTelemetryPacket,
    PositionState,
    Vector3D,
    AttitudeAngles,
    AngularRates,
    AirspeedState,
)


class SimulationReplay:
    """
    Replays flight recordings from stored Parquet files.
    """
    def __init__(self, parquet_path: str):
        self.parquet_path = parquet_path
        self.df: pd.DataFrame = pd.read_parquet(parquet_path)

    @property
    def total_frames(self) -> int:
        return len(self.df)

    @property
    def duration_s(self) -> float:
        if self.df.empty:
            return 0.0
        return float(self.df["timestamp_sim"].iloc[-1] - self.df["timestamp_sim"].iloc[0])

    def stream_packets(self) -> Generator[SkybridgeTelemetryPacket, None, None]:
        """Yield telemetry packets sequentially matching simulation timeline."""
        for _, row in self.df.iterrows():
            packet = SkybridgeTelemetryPacket(
                timestamp_sim=float(row["timestamp_sim"]),
                timestamp_utc=float(row["timestamp_utc"]),
                experiment_id=str(row["experiment_id"]),
                asset_id=str(row["asset_id"]),
                sequence_number=int(row["sequence_number"]),
                position=PositionState(
                    latitude_deg=float(row["lat_deg"]),
                    longitude_deg=float(row["lon_deg"]),
                    altitude_msl_m=float(row["alt_msl_m"]),
                    altitude_agl_m=float(row["alt_agl_m"]),
                ),
                velocity_ned=Vector3D(
                    x=float(row["vel_north_mps"]),
                    y=float(row["vel_east_mps"]),
                    z=float(row["vel_down_mps"]),
                ),
                velocity_body=Vector3D(
                    x=float(row["vel_u_mps"]),
                    y=float(row["vel_v_mps"]),
                    z=float(row["vel_w_mps"]),
                ),
                airspeed=AirspeedState(
                    true_airspeed_mps=float(row["tas_mps"]),
                    indicated_airspeed_mps=float(row["ias_mps"]),
                    mach=float(row["mach"]),
                ),
                attitude=AttitudeAngles(
                    phi_rad=float(row["phi_rad"]),
                    theta_rad=float(row["theta_rad"]),
                    psi_rad=float(row["psi_rad"]),
                ),
                angular_rates=AngularRates(
                    p_rad_s=float(row["p_rad_s"]),
                    q_rad_s=float(row["q_rad_s"]),
                    r_rad_s=float(row["r_rad_s"]),
                ),
                accelerations_body=Vector3D(
                    x=float(row["accel_x_mps2"]),
                    y=float(row["accel_y_mps2"]),
                    z=float(row["accel_z_mps2"]),
                ),
                alpha_rad=float(row["alpha_rad"]),
                beta_rad=float(row["beta_rad"]),
                load_factor_g=float(row["load_factor_g"]),
                safety_envelope_margin=float(row["envelope_margin"]),
                envelope_violation=bool(row["envelope_violation"]),
                rta_intervention_active=bool(row["rta_intervention"]),
                control_mode=str(row["control_mode"]),
            )
            yield packet
