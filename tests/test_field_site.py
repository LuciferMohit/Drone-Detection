"""Field-site additions: site profile, slow-approach detection, Wi-Fi frame
recording, operator marks and the terminal status command."""

from __future__ import annotations

import csv
import json
import os
import urllib.request

import numpy as np
import pytest

import main
from core.models import BandConfig, SweepFrame
from core.rf_classifier import RFClassifier
from tests.simulators.wifi_simulator import build_beacon, build_probe_req

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(*overlays, extra=None):
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    for o in overlays:
        cfg = main.deep_merge(cfg, main.load_config(os.path.join(ROOT, "config", o)))
    return main.deep_merge(cfg, extra or {})


# --------------------------------------------------------------------------- #
# A drone flying towards the antenna must not be learned as background
# --------------------------------------------------------------------------- #
def _approach(ramp_s: float, final_db: float, gain_drift_db: float = 0.0):
    rf = _cfg()["rf"]
    band = BandConfig("5.8", 5645, 5945, vtx=True)
    clf = RFClassifier([band], {k: rf[k] for k in ("baseline", "fhss", "vtx", "carrier")})
    rng = np.random.default_rng(7)
    sig = np.abs(band.bin_centers_mhz() - 5800) < 10            # 20 MHz video link
    t, kinds, end = 0.0, set(), 40 + ramp_s + 40
    while t < end:
        for _ in range(60):                                     # one dwell on 5.8 GHz
            lvl = 0.0 if t < 40 else min(final_db, final_db * (t - 40) / ramp_s)
            p = -70 + rng.normal(0, 1.5, band.num_bins) + sig * lvl + gain_drift_db * t / end
            kinds |= {d.kind for d in clf.process(SweepFrame(band, t, p))}
            t += 0.045
        t += 1.9                                                # away on 2.4 GHz
    return kinds, clf._per_band["5.8"].baseline.drift_db


@pytest.mark.parametrize("ramp_s", [1, 60, 300])
def test_slowly_approaching_video_link_is_detected(ramp_s):
    kinds, _ = _approach(ramp_s, 10.0)
    assert "VTX" in kinds, f"a signal rising over {ramp_s} s was learned as background"


def test_receiver_gain_drift_is_followed_without_false_detections():
    kinds, drift = _approach(300, 0.0, gain_drift_db=3.0)
    assert kinds == set()
    assert 2.0 < drift < 4.0                                    # the band-wide offset was tracked


def test_band_drift_is_clamped():
    rf = _cfg()["rf"]
    band = BandConfig("5.8", 5645, 5945, vtx=True)
    clf = RFClassifier([band], {k: rf[k] for k in ("baseline", "fhss", "vtx")})
    rng = np.random.default_rng(3)
    for i in range(3000):
        clf.process(SweepFrame(band, i * 0.05, -70 + rng.normal(0, 1.0, band.num_bins) + (20 if i > 400 else 0)))
    assert clf._per_band["5.8"].baseline.drift_db <= rf["baseline"]["max_drift_db"] + 1e-9


# --------------------------------------------------------------------------- #
# Site profile
# --------------------------------------------------------------------------- #
def test_site_profile_keeps_wifi_makes_rf_red_and_records():
    cfg = _cfg("pi.yaml", "site.yaml", extra={"wifi": {"enabled": True}})
    assert cfg["wifi"]["enabled"] is True
    assert cfg["rf"]["record_raw_enabled"] is True and cfg["rf"]["record_max_total_mb"] >= 4096
    eng = main.build_engine(cfg)
    eng.start()
    # 2.4 GHz hopper amber (Bluetooth / Wi-Fi at the site, 20 Dec 2026); 5.8 GHz hopper red
    for key, weak in (("RF:FHSS:2.4", True), ("RF:FHSS:5.8", False), ("RF:CARRIER:5.8:5840", False),
                      ("RF:VTX:5.8:5800", False), ("RF:BURST:5.8:5840", False),
                      ("WIFI:60:60:1f:00:00:01", False), ("WIFI:PROBE:da:a1:19:00:11:22", True)):
        assert key.startswith(eng.weak_key_prefixes) is weak, key
    # the home profile is untouched: hoppers stay amber
    assert "RF:FHSS:" in _cfg("pi.yaml")["engine"]["weak_key_prefixes"]
    # the carrier detector needs a full window inside one dwell
    assert main.hackrf_kwargs(cfg)["sweeps_per_band"] >= cfg["rf"]["carrier"]["window_sweeps"]


def test_site5g_profile_scans_only_5ghz_and_keeps_wifi():
    cfg = _cfg("pi.yaml", "site5g.yaml", extra={"wifi": {"enabled": True}})
    names = [b.name for b in main.build_bands(cfg)]
    assert names == ["5.1", "5.8"]                    # 2.4 GHz is left to the Wi-Fi adapter
    assert cfg["wifi"]["enabled"] is True and cfg["rf"]["record_raw_enabled"] is True
    eng = main.build_engine(cfg)
    eng.start()
    for key, weak in (("RF:CARRIER:5.8:5845", False), ("RF:VTX:5.8:5800", False), ("RF:FHSS:5.8", False),
                      ("RF:VTX:5.1:5200", True), ("WIFI:60:60:1f:00:00:01", False),
                      ("WIFI:PROBE:da:a1:19:00:11:22", True)):
        assert key.startswith(eng.weak_key_prefixes) is weak, key
    assert main.hackrf_kwargs(cfg)["sweeps_per_band"] >= cfg["rf"]["carrier"]["window_sweeps"]
    # each band is revisited well inside the RF hold time
    assert main.estimated_band_revisit_s(cfg) + 1.5 < cfg["engine"]["rf_hold_s"]


# --------------------------------------------------------------------------- #
# Wi-Fi frame recorder
# --------------------------------------------------------------------------- #
def test_wifi_recorder_keeps_management_frames_only(tmp_path):
    from scapy.layers.dot11 import Dot11, Dot11Elt, RadioTap
    from scapy.utils import rdpcap
    from sources.wifi_recorder import WiFiFrameRecorder, wifi_files
    rec = WiFiFrameRecorder(tmp_path)
    data = RadioTap() / Dot11(type=2, subtype=0, addr1="11:22:33:44:55:66", addr2="a4:c3:f0:00:00:01")
    rec.write(build_beacon("TELLO-X", "60:60:1f:00:00:01", 6))      # not recording yet: ignored
    rec.start()
    rec.write(build_beacon("TELLO-X", "60:60:1f:00:00:01", 6))
    rec.write(build_probe_req("da:a1:19:00:11:22", 6, ssid="HomeNet"))
    rec.write(data)                                                  # data frame: skipped
    rec.write(data, matched=True)                                    # ...unless it matched a drone
    assert rec.status()["frames"] == 3
    rec.stop()
    files = wifi_files(tmp_path)
    assert len(files) == 1
    pkts = rdpcap(str(files[0]))
    assert len(pkts) == 3 and pkts[0].haslayer(RadioTap)
    assert pkts[0][Dot11Elt].info == b"TELLO-X"


def test_wifi_recorder_rotates_and_prunes(tmp_path):
    from sources.wifi_recorder import WiFiFrameRecorder, wifi_files
    rec = WiFiFrameRecorder(tmp_path, max_file_mb=0.002, max_total_mb=0.006)
    rec.start()
    pkt = build_beacon("TELLO-ROTATE", "60:60:1f:00:00:01", 6)
    pkt.original = bytes(pkt)
    for _ in range(400):
        rec.write(pkt)
    rec.stop()
    files = wifi_files(tmp_path)
    assert 1 <= len(files) <= 6 and rec.last_error is None
    assert sum(p.stat().st_size for p in files) < 0.02 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Operator marks + clock + status command
# --------------------------------------------------------------------------- #
@pytest.fixture
def app(tmp_path):
    cfg = _cfg(extra={"alerts": {"sound": False}, "wifi": {"enabled": False},
                      "logging": {"csv": False, "directory": str(tmp_path / "logs")},
                      "whitelist": {"path": str(tmp_path / "wl.json")},
                      "rf": {"record_raw_dir": str(tmp_path / "rec")}})
    a = main.App(cfg)
    yield a
    a.shutdown()


def test_mark_is_logged_with_recording_offset(app, tmp_path):
    out = app.mark("  drone   ON  ")
    assert out["ok"] and out["label"] == "drone ON" and out["recording_offset_s"] is None
    app.start_recording()
    app.recorder.write_line("2026-12-15, 10:00:00.000000, 2400000000, 2405000000, 500000.00, 20, -70.0")
    app.recorder.first_line_epoch -= 12.5
    out = app.mark("x" * 200)
    assert len(out["label"]) == 80 and 12.4 < out["recording_offset_s"] < 13.5
    rows = list(csv.DictReader(next((tmp_path / "logs").glob("marks_*.csv")).open()))
    assert [r["label"] for r in rows] == ["drone ON", "x" * 80]
    assert rows[1]["recording_file"].startswith("raw_sweep_") and float(rows[1]["recording_offset_s"]) > 12
    hist = app.status()["history"]
    assert hist[0]["event"] == "MARK" and hist[1]["type"] == "drone ON"


def test_dashboard_mark_needs_no_token_and_status_has_clock(app):
    from ui.web_dashboard import WebDashboard
    d = WebDashboard(app, host="127.0.0.1", port=0, auth_token="secret")
    d.start()
    try:
        base = f"http://127.0.0.1:{d.port}"
        r = urllib.request.Request(base + "/api/mark", data=json.dumps({"label": "pass 50 m"}).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
        assert json.load(urllib.request.urlopen(r, timeout=5))["label"] == "pass 50 m"
        with pytest.raises(urllib.error.HTTPError) as e:              # the real controls stay locked
            urllib.request.urlopen(urllib.request.Request(base + "/api/stop", data=b"", method="POST"), timeout=5)
        assert e.value.code == 401
        st = json.load(urllib.request.urlopen(base + "/api/status", timeout=5))
        assert len(st["clock"]) == 19 and st["history"][0]["event"] == "MARK"
        from scripts.status import fetch, render
        text = render(fetch(base))
        assert "STATE:" in text and "MARK" in text and "pass 50 m" in text
    finally:
        d.stop()


# --------------------------------------------------------------------------- #
# Wi-Fi seen through hackrf_sweep's ~2 us snapshots is ragged, not one solid block
# --------------------------------------------------------------------------- #
def _ragged_wifi_run(isolation_db: float, hopper: bool = False) -> int:
    """Busy Wi-Fi on channel 1, each 5 MHz slice caught (or not) on its own; returns FHSS frames."""
    rf = _cfg(extra={"rf": {"fhss": {"min_isolation_db": isolation_db}}})["rf"]
    band = BandConfig("2.4", 2400, 2485)
    clf = RFClassifier([band], {k: rf[k] for k in ("baseline", "fhss", "vtx")})
    rng = np.random.default_rng(11)
    f = band.bin_centers_mhz()
    slices = ((f - 2400) // 5).astype(int)
    hits = 0
    for i in range(1500):
        lin = 10 ** (-70 / 10) * rng.exponential(1.0, band.num_bins)        # single-FFT noise
        if i > 300:                                                         # calibrated on a quiet band
            for s in range(4):                                              # 2400-2420 = channel 1
                if rng.random() < 0.35:                                     # this slice caught a burst
                    m = slices == s
                    lin[m] += 10 ** (-52 / 10) * rng.exponential(1.0, int(m.sum()))
            if hopper and i % 2 == 0:                                       # a lone 1 MHz hop somewhere else
                k = int(rng.integers(50, band.num_bins - 2))
                lin[k:k + 2] += 10 ** (-40 / 10)
        hits += any(d.kind == "FHSS" for d in clf.process(SweepFrame(band, i * 0.03, 10 * np.log10(lin))))
    return hits


def test_ragged_wifi_bursts_are_not_a_hopper():
    assert _ragged_wifi_run(isolation_db=0.0) > 50        # the old rule alone is fooled by it
    assert _ragged_wifi_run(isolation_db=12.0) == 0


def test_real_hopper_still_detected_next_to_busy_wifi():
    assert _ragged_wifi_run(isolation_db=12.0, hopper=True) > 300
