import numpy as np

from core.carrier import CarrierFeatures
from core.detector_engine import DetectorEngine
from core.models import RFDetection


def test_carrier_requires_contiguous_observations_and_local_contrast():
    feature = CarrierFeatures(4)
    floor = np.zeros(50)
    narrow = floor.copy()
    narrow[17] = 10
    assert feature.update(narrow, 1) is None
    assert feature.update(narrow, 2) is None
    assert feature.update(narrow, 2.03) is None
    assert feature.update(narrow, 2.06) is None
    score = feature.update(narrow, 2.09)
    assert score[17] == 10
    for i in range(4):
        score = feature.update(floor + 18, 2.12 + i * 0.03)
    assert score.max() == 0
    for i in range(4):
        score = feature.update(np.full(50, np.nan), 2.25 + i * 0.03)
    assert score.max() < 0


def test_analog_carrier_preserves_its_own_label():
    event = DetectorEngine._rf_to_event(RFDetection("CARRIER", "5.8", 5840, 1, -36, 1))
    assert event.key == "RF:CARRIER:5.8:5840"
    assert "possible analog FPV" in event.type


def test_recorded_analog_raises_expected_level_in_both_profiles():
    from pathlib import Path
    from main import load_config, deep_merge
    from scripts.replay_sweep import replay

    root = Path(__file__).resolve().parents[1]
    cfg = deep_merge(load_config(root / "config/settings.yaml"), load_config(root / "config/pi.yaml"))
    capture = str(root / "tests/fixtures/analog-10db-short.csv.gz")
    for analog_buzzer, expected in ((False, "AMBER"), (True, "RED")):
        if analog_buzzer:
            cfg = deep_merge(cfg, load_config(root / "config/analog_buzzer.yaml"))
        report = replay(capture, cfg)
        target = "RF:CARRIER:5.8:5840"
        events = [t for t in report["transitions"] if target in t["active"]]
        assert events and events[0]["to"] == expected
        assert 20 <= events[0]["offset_s"] <= 25
        assert not any(t["to"] in ("AMBER", "RED") and t["offset_s"] < 20
                       for t in report["transitions"])
