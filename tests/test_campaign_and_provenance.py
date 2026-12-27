import os

import pytest

from skybridge.experiments.campaign import CampaignConfig, SimulationCampaign
from skybridge.experiments.replay import SimulationReplay
from skybridge.faults.injector import FaultSchedule
from skybridge.simulators.jsbsim_adapter import JSBSimAdapter


def test_full_campaign_and_provenance(tmp_path):
    sim = JSBSimAdapter(aircraft_model="c172p", dt=0.02)
    cfg = CampaignConfig(
        experiment_id="test_exp_001",
        duration_s=1.0, # 50 steps
        dt=0.02,
        random_seed=42,
        turbulence_severity="light",
        fault_schedules=[
            FaultSchedule(trigger_time_s=0.5, component="elevator", fault_type="bias", target_magnitude=0.1)
        ],
        enable_simplex_rta=True
    )
    campaign = SimulationCampaign(simulator=sim, config=cfg)
    packets = campaign.run()

    assert len(packets) == 50
    assert packets[-1].timestamp_sim == pytest.approx(1.0)

    # Check provenance record
    prov = campaign.get_provenance_record()
    assert prov.experiment_id == "test_exp_001"
    assert prov.total_frames == 50
    assert len(prov.trajectory_sha256) == 64 # SHA-256 hex string

    jsonld = campaign.provenance.export_w3c_prov_jsonld(prov)
    assert jsonld["@type"] == "Activity"
    assert jsonld["generated"]["sha256Digest"] == prov.trajectory_sha256

    # Test Parquet Save and Replay
    parquet_path = str(tmp_path / "campaign_output.parquet")
    campaign.bus.save_parquet(parquet_path)
    assert os.path.exists(parquet_path)

    replay = SimulationReplay(parquet_path)
    assert replay.total_frames == 50
    replayed_packets = list(replay.stream_packets())
    assert len(replayed_packets) == 50
    assert replayed_packets[0].asset_id == "c172p"
