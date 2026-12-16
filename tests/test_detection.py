"""Detection accuracy tests driven entirely by simulated time (fast, deterministic).

Required scenarios (spec section 5.C):
  1. Quiet ambient floor           -> zero false alarms
  2. Stationary Wi-Fi distractor   -> suppressed (no alarm)
  3. FHSS drone intruder           -> detected within 2 s, alert fired
  4. 5.8 GHz VTX + Tello Wi-Fi     -> detected immediately, alert fired
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scapy.layers.dot11 import Dot11, Dot11Beacon, Dot11Elt, RadioTap

from alerts.base import AlertSink
from alerts.desktop_alert import generate_alarm_wav
from core.detector_engine import (STATE_ALERT, STATE_CALIBRATING, STATE_CLEAR, STATE_POSSIBLE,
                                  DetectorEngine)
from core.models import BandConfig, DetectionEvent
from core.rf_classifier import count_distinct, find_runs
from core.wifi_classifier import WiFiClassifier, parse_astm_remote_id
from sources.hackrf_csv import SweepParser, format_line
from tests.simulators.rf_simulator import RFSimulator
from tests.simulators.wifi_simulator import WiFiSimulator, build_beacon, build_remote_id_beacon

T0 = 1_750_000_000.0
CAL_S = 8.0
SEEDS = [1, 2, 3, 4, 5]


def make_bands() -> list[BandConfig]:
    return [BandConfig("2.4", 2400, 2485, fhss=True, vtx=False),
            BandConfig("5.8", 5725, 5875, fhss=True, vtx=True)]


class RecordingSink(AlertSink):
    def __init__(self) -> None:
        self.detections: list[DetectionEvent] = []   # confirmed -> alarm
        self.possibles: list[DetectionEvent] = []    # weak -> amber, no alarm
        self.clears = 0
        self.downgrades = 0

    @property
    def all(self) -> list[DetectionEvent]:
        return self.detections + self.possibles

    def on_detection(self, event: DetectionEvent) -> None:
        self.detections.append(event)

    def on_possible(self, event: DetectionEvent) -> None:
        self.possibles.append(event)

    def on_downgrade(self) -> None:
        self.downgrades += 1

    def on_clear(self) -> None:
        self.clears += 1


class Harness:
    """Engine + simulators stepped together in simulated time."""

    def __init__(self, seed: int, **engine_kw):
        self.bands = make_bands()
        self.engine = DetectorEngine(self.bands, **engine_kw)
        self.sink = RecordingSink()
        self.engine.sinks.append(self.sink)
        self.engine.start()
        self.rf = RFSimulator(self.bands, sweep_rate_hz=10, seed=seed, realtime=False)
        self.wifi = WiFiSimulator(seed=seed, realtime=False)
        self.t = T0

    def run(self, seconds: float) -> None:
        t_end = self.t + seconds
        for frame in self.rf.iter_frames(self.t, seconds):
            for ts, pkt in self.wifi.step(frame.timestamp - 0.05, frame.timestamp):
                self.engine.process_wifi(pkt, ts)
            self.engine.process_sweep(frame)
        self.t = t_end
        self.engine.tick(self.t)

    def calibrate(self) -> None:
        assert self.engine.state == STATE_CALIBRATING
        self.run(CAL_S + 0.5)
        assert self.engine.rf.calibrated
        assert self.engine.state == STATE_CLEAR


# --------------------------------------------------------------------------- #
# Scenario 1 - quiet ambient floor
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_scenario1_quiet_floor_no_false_alarms(seed):
    h = Harness(seed)
    h.calibrate()
    h.run(60.0)
    assert h.sink.all == [], [d.type for d in h.sink.all]
    assert h.engine.state == STATE_CLEAR
    # Noise floor sanity: simulated floor is -98 dBm +/- 2.5 dB.
    bl = h.engine.rf._per_band["2.4"].baseline
    assert -100.0 < float(np.median(bl.median)) < -96.0


# --------------------------------------------------------------------------- #
# Scenario 2 - stationary Wi-Fi distractor on 2412/2437/2462 MHz
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_scenario2_stationary_wifi_suppressed(seed):
    h = Harness(seed)
    h.calibrate()
    h.rf.inject("wifi_noise", duration_s=None, start=h.t)   # RF: bursty 20 MHz traffic
    h.wifi.inject("wifi_noise", duration_s=None, start=h.t)  # Wi-Fi: 4x benign beacon/probe rate
    h.run(60.0)
    assert h.sink.all == [], [d.type for d in h.sink.all]
    assert h.engine.state == STATE_CLEAR


def test_scenario2_wifi_present_during_calibration():
    """Distractor already on before calibration must also stay silent."""
    h = Harness(42)
    h.rf.inject("wifi_noise", duration_s=None, start=h.t)
    h.calibrate()
    h.run(45.0)
    assert h.sink.all == []


# --------------------------------------------------------------------------- #
# Scenario 3 - FHSS drone intruder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_scenario3_fhss_detected_within_2s(seed):
    h = Harness(seed)
    h.calibrate()
    h.run(5.0)
    assert h.sink.all == []
    t_inject = h.t
    h.rf.inject("fhss", duration_s=10.0, start=t_inject)
    h.run(3.0)
    rf = [d for d in h.sink.possibles if d.key == "RF:FHSS:2.4"]
    assert rf, "FHSS intruder not detected"
    latency = rf[0].first_seen - t_inject
    assert latency <= 2.0, f"latency {latency:.2f}s"
    # A hopper alone is indistinguishable from Bluetooth: amber, no alarm.
    assert h.engine.state == STATE_POSSIBLE
    assert h.sink.detections == []
    # Drone leaves -> alert clears after hold time.
    h.run(7.0 + 1.5 + h.engine.rf_hold_s + 1.0)  # emitter end + hop window + hold
    assert h.engine.state == STATE_CLEAR
    assert h.sink.clears >= 1


def test_scenario3_fhss_detected_despite_wifi_distractor():
    h = Harness(7)
    h.calibrate()
    h.rf.inject("wifi_noise", duration_s=None, start=h.t)
    h.run(5.0)
    assert h.sink.all == []
    t_inject = h.t
    h.rf.inject("fhss", duration_s=10.0, start=t_inject)
    h.run(4.0)
    rf = [d for d in h.sink.all if d.source == "RF"]
    assert rf and rf[0].first_seen - t_inject <= 3.0


# --------------------------------------------------------------------------- #
# Scenario 4 - 5.8 GHz VTX + Tello Wi-Fi intruder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_scenario4_vtx_and_tello_detected_immediately(seed):
    h = Harness(seed)
    h.calibrate()
    h.run(3.0)
    assert h.sink.all == []
    t_inject = h.t
    h.rf.inject("vtx", duration_s=10.0, start=t_inject)
    h.wifi.inject("tello", duration_s=10.0, start=t_inject)
    h.run(2.0)

    vtx = [d for d in h.sink.detections if d.key.startswith("RF:VTX:5.8")]
    tello = [d for d in h.sink.detections if d.source == "Wi-Fi"]
    assert len(vtx) == 1, [d.key for d in h.sink.detections]
    # VTX must fill >70% of a 20-sweep window (Wi-Fi rejection) = 15 sweeps of
    # the 5.8 band; at the simulator's 10 sweeps/s/band that is ~1.5 s.
    assert vtx[0].first_seen - t_inject <= 2.0
    assert "5800" in vtx[0].freq_label
    assert tello and tello[0].first_seen - t_inject <= 0.2
    assert tello[0].details["ssid"] == "TELLO-TEST01"
    assert "SSID" in tello[0].details["vectors"] and "OUI" in tello[0].details["vectors"]
    assert h.engine.state == STATE_ALERT
    # No spurious FHSS from the VTX block.
    assert not [d for d in h.sink.detections if "FHSS" in d.key]


# --------------------------------------------------------------------------- #
# Wi-Fi classifier unit tests
# --------------------------------------------------------------------------- #
def test_remote_id_beacon_parsed():
    c = WiFiClassifier()
    hit = c.classify(build_remote_id_beacon(uas_id="ABC123", lat=12.5, lon=77.25, alt_m=900), ts=1.0)
    assert hit is not None and hit.vectors == ["RemoteID"]
    rid = hit.remote_id
    assert rid["uas_id"] == "ABC123" and rid["ua_type"] == "Multirotor"
    assert abs(rid["lat"] - 12.5) < 1e-6 and abs(rid["lon"] - 77.25) < 1e-6
    assert rid["alt_geo_m"] == 900.0


@pytest.mark.parametrize("ssid,expected", [
    ("TELLO-AB12CD", True), ("RMTT-1234", True), ("DJI-MAVIC", True), ("Mavic-Air", True),
    ("ANAFI-123", True), ("FPV-goggles", True), ("Skydio-2", True),
    ("Phantom_Of_The_Opera", False), ("MyTELLO-net", False), ("HomeNet", False), ("", False),
])
def test_ssid_patterns(ssid, expected):
    hit = WiFiClassifier().classify(build_beacon(ssid, "a4:c3:f0:00:00:01", 6), ts=0.0)
    assert (hit is not None) == expected


def test_oui_match_on_any_address():
    pkt = (RadioTap() / Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff",
                              addr2="11:22:33:44:55:66", addr3="38:1d:14:01:02:03")
           / Dot11Beacon() / Dot11Elt(ID=0, info=b"Generic"))
    hit = WiFiClassifier().classify(pkt, ts=0.0)
    assert hit and hit.vectors == ["OUI"] and hit.vendor == "Skydio"


@pytest.mark.parametrize("mac", ["3c:22:fb:01:02:03", "ec:5b:73:01:02:03"])
def test_non_drone_vendor_prefixes_do_not_match(mac):
    """3c:22:fb is Apple and ec:5b:73 is not Autel: neither may raise an alarm."""
    pkt = (RadioTap() / Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff", addr2=mac, addr3=mac)
           / Dot11Beacon() / Dot11Elt(ID=0, info=b"Generic"))
    assert WiFiClassifier().classify(pkt, ts=0.0) is None


def test_probe_request_for_drone_name_is_only_amber():
    """A phone asking for TELLO-xxxx is not the drone; the drone's own beacon is."""
    from core.detector_engine import STATE_ALERT, STATE_POSSIBLE, DetectorEngine
    from tests.simulators.wifi_simulator import build_beacon, build_probe_req
    eng = DetectorEngine([BandConfig("2.4", 2400, 2485)], rf_enabled=False)
    eng.start()
    ev = eng.process_wifi(build_probe_req("da:a1:19:00:11:22", 6, ssid="TELLO-ABC123"), 100.0)
    assert ev.key == "WIFI:PROBE:da:a1:19:00:11:22" and ev.details["indicator"] == "weak"
    assert eng.state == STATE_POSSIBLE
    # A real DJI radio probing is still strong evidence (vendor MAC), and so is a beacon.
    ev = eng.process_wifi(build_probe_req("60:60:1f:00:11:22", 6, ssid="TELLO-ABC123"), 101.0)
    assert ev.key == "WIFI:60:60:1f:00:11:22" and eng.state == STATE_ALERT
    eng.stop(); eng.start()
    eng.process_wifi(build_beacon("TELLO-ABC123", "a4:c3:f0:00:00:01", 6), 200.0)
    assert eng.state == STATE_ALERT          # e.g. a phone hotspot named TELLO-... (buzzer test)


def test_malformed_ie_chain_is_safe():
    pkt = (RadioTap() / Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff",
                              addr2="a4:c3:f0:00:00:01", addr3="a4:c3:f0:00:00:01")
           / Dot11Beacon() / Dot11Elt(ID=0, info=b"Ok") / Dot11Elt(ID=221, len=200, info=b"\xfa\x0b"))
    raw = bytes(pkt)[:-1]  # truncated
    assert WiFiClassifier().classify(RadioTap(raw), ts=0.0) is None
    assert parse_astm_remote_id(b"\xfa\x0b\xbc\x0d") == {"messages": []}


def test_benign_wifi_sim_traffic_never_matches():
    w = WiFiSimulator(seed=3, realtime=False)
    w.inject("wifi_noise", duration_s=None, start=0.0)
    c = WiFiClassifier()
    pkts = w.step(0.0, 30.0)
    assert len(pkts) > 100
    assert [c.classify(p, ts) for ts, p in pkts if c.classify(p, ts)] == []


# --------------------------------------------------------------------------- #
# RF helpers / parser
# --------------------------------------------------------------------------- #
def test_hackrf_csv_roundtrip_and_band_edge_rounding():
    band = BandConfig("2.4", 2400, 2485)
    parser = SweepParser(band)
    vals = list(np.linspace(-100, -50, 10))
    lines = []
    for lo in (2400, 2410, 2405, 2415, 2480, 2490, 2485, 2495):  # interleaved; >2485 out of band
        lines.append(format_line(T0, lo * 1_000_000, (lo + 5) * 1_000_000, 500_000, vals))
    frames = list(parser.parse_lines(lines + lines))
    assert len(frames) == 2
    f = frames[0]
    assert f.powers_dbm.shape == (170,)
    assert np.allclose(f.powers_dbm[:10], vals, atol=0.01)
    assert np.isnan(f.powers_dbm[40:160]).all()          # 2420-2480 never sent
    assert abs(f.timestamp - T0) < 1e-3


def test_find_runs_and_distinct():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert find_runs(m) == [(1, 3), (5, 6), (7, 10)]
    assert find_runs(m, gap=1) == [(1, 3), (5, 10)]
    assert count_distinct([2401, 2402, 2410, 2410.5, 2430, 2433.5], 3.0) == 4


def test_alarm_wav_generated(tmp_path):
    import wave
    p = generate_alarm_wav(str(tmp_path / "a.wav"))
    with wave.open(p) as w:
        assert w.getnchannels() == 1 and w.getframerate() == 22050 and w.getnframes() > 10000
    assert os.path.getsize(p) > 20000


# --------------------------------------------------------------------------- #
# Alert levels - weak (FHSS) vs strong (VTX / Wi-Fi / Remote ID)
# --------------------------------------------------------------------------- #
def test_fhss_alone_is_possible_not_alarm():
    """A phone<->smartwatch Bluetooth link looks exactly like this: amber only."""
    h = Harness(11)
    h.calibrate()
    h.rf.inject("fhss", duration_s=None, start=h.t)
    h.run(10.0)
    assert h.engine.state == STATE_POSSIBLE
    assert h.sink.detections == []
    assert [d.key for d in h.sink.possibles] == ["RF:FHSS:2.4"]
    snap = h.engine.snapshot(h.t)
    assert snap["detections"][0]["details"]["indicator"] == "weak"


def test_fhss_confirmed_by_vtx_raises_alarm_then_downgrades():
    h = Harness(12)
    h.calibrate()
    h.rf.inject("fhss", duration_s=None, start=h.t)
    h.run(3.0)
    assert h.engine.state == STATE_POSSIBLE
    h.rf.inject("vtx", duration_s=6.0, start=h.t)
    h.run(3.0)
    assert h.engine.state == STATE_ALERT
    assert [d.key for d in h.sink.detections if d.key.startswith("RF:VTX")]
    assert h.engine.snapshot(h.t)["detections"]
    # VTX goes away, hopper stays: alarm stops but vicinity is not "clear".
    h.run(3.0 + h.engine.rf_hold_s + 2.0)
    assert h.engine.state == STATE_POSSIBLE
    assert h.sink.downgrades == 1
    assert h.sink.clears == 0


def test_fhss_confirmed_by_drone_wifi():
    h = Harness(13)
    h.calibrate()
    h.rf.inject("fhss", duration_s=None, start=h.t)
    h.run(3.0)
    h.wifi.inject("tello", duration_s=None, start=h.t)
    h.run(2.0)
    assert h.engine.state == STATE_ALERT
    assert [d for d in h.sink.detections if d.source == "Wi-Fi"]


def test_weak_prefixes_empty_restores_fhss_alarm():
    h = Harness(14, weak_key_prefixes=[])
    h.calibrate()
    h.rf.inject("fhss", duration_s=None, start=h.t)
    h.run(3.0)
    assert h.engine.state == STATE_ALERT
    assert [d.key for d in h.sink.detections] == ["RF:FHSS:2.4"]
