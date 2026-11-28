import numpy as np
import pytest

from src.radar import RadarConfig, Target, process_frame, ca_cfar_2d


def test_resolution_formulas():
    cfg = RadarConfig()
    assert cfg.range_res == pytest.approx(0.5)               # c / 2B
    assert cfg.max_vel == pytest.approx(24.35, abs=0.05)     # lambda / 4Tc


@pytest.mark.parametrize("r, v", [(10.0, 0.0), (25.0, -12.0), (60.0, 8.0)])
def test_single_target_estimated_within_one_bin(r, v):
    cfg = RadarConfig()
    _, _, dets = process_frame(cfg, [Target(r, v, snr_db=10)], rng=1)
    assert len(dets) == 1
    assert dets[0]["range_m"] == pytest.approx(r, abs=cfg.range_res)
    assert dets[0]["velocity_mps"] == pytest.approx(v, abs=cfg.vel_res)


def test_noise_only_has_few_false_alarms():
    cfg = RadarConfig()
    false_alarms = sum(len(process_frame(cfg, [], rng=s)[2]) for s in range(5))
    assert false_alarms <= 1     # Pfa = 1e-6 on 32k cells per frame


def test_cfar_detects_single_spike():
    power = np.ones((64, 64))
    power[30, 40] = 1e4
    mask, _ = ca_cfar_2d(power)
    assert mask[30, 40] and mask.sum() == 1
