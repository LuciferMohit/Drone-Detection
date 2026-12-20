"""Fixes from the 20 Dec 2026 field research (field-20261220/research/SUMMARY.md, section 3.1).

* carrier confirm: a single 2-3 sweep carrier blip is not reported
* calibration guard: a carrier already on at start-up is reported as a warning
* ExpressLRS default Wi-Fi names are drone evidence
* a vendor-address-only frame keeps the drone's network name
* the band-revisit estimate uses the measured 0.7 s re-open
"""
from pathlib import Path

import numpy as np
import yaml
from scapy.layers.dot11 import Dot11, Dot11Beacon, Dot11Elt, RadioTap

import main
from core.models import BandConfig, SweepFrame
from core.rf_classifier import RFClassifier
from core.wifi_classifier import WiFiClassifier

CFG = Path(__file__).resolve().parents[1] / "config"


def _rf_params(**carrier):
    rf = yaml.safe_load((CFG / "settings.yaml").read_text())["rf"]
    params = {k: rf[k] for k in ("baseline", "fhss", "vtx", "burst", "carrier")}
    params["carrier"] = {**params["carrier"], "window_sweeps": 20, **carrier}
    return params


def _carriers(on, params, carrier_from=None, rate=20.0, seconds=40.0, seed=3):
    """Feed a 5.8 GHz band: 9 s calibration, then a narrow carrier at 5843 MHz while on(t)."""
    band = BandConfig("5.8", 5645, 5945, fhss=False, vtx=True)
    clf = RFClassifier([band], params)
    rng = np.random.default_rng(seed)
    f = band.bin_centers_mhz()
    out = []
    for i in range(int((9 + seconds) * rate)):
        t = i / rate
        p = -70 + rng.normal(0, 1.0, band.num_bins)
        lit = on(t - 9) if t >= 9 else (carrier_from is not None and t >= carrier_from)
        if lit:
            p[np.abs(f - 5843) <= 0.3] = -45 + rng.normal(0, 0.5)
        out += [(t, d) for d in clf.process(SweepFrame(band, t, p)) if d.kind == "CARRIER"]
    return clf, out


def test_steady_carrier_is_still_detected_with_confirm():
    _, dets = _carriers(lambda t: t >= 5, _rf_params())
    assert dets, "a video carrier on for 35 s must be reported"
    first = dets[0][0] - 9 - 5
    assert first < 6, f"confirm must cost only ~1 s, first report {first:.1f} s after switch-on"


def test_short_carrier_blip_is_not_reported():
    """The 20 Dec false carriers were 2-3 consecutive sweeps (~0.1 s) that never returned."""
    clf, _ = _carriers(lambda t: False, _rf_params(), seconds=0.5)
    bc = clf._per_band["5.8"]
    assert bc.carrier_confirm_window_s == 15.0 and bc.carrier_confirm_gap_s == 1.0
    blip = [bc._carrier_confirmed(100.0 + k * 0.04, 5843.0) for k in range(3)]
    assert blip == [False, False, False], "hits closer than 1 s confirm nothing"
    assert bc._carrier_confirmed(130.0, 5843.0) is False, "15 s later the blip is forgotten"
    assert bc._carrier_confirmed(131.5, 5844.0) is True, "a carrier seen again 1.5 s later is real"
    assert bc._carrier_confirmed(133.0, 5900.0) is False, "confirmation is per frequency"


def test_carrier_on_during_calibration_raises_a_warning():
    clf, _ = _carriers(lambda t: True, _rf_params(), carrier_from=0.0, seconds=2)
    warns = clf.calibration_warnings()
    assert warns and "584" in warns[0] and "RECALIBRATE" in warns[0]
    clean, _ = _carriers(lambda t: True, _rf_params(), seconds=2)
    assert clean.calibration_warnings() == []


def _beacon(mac, ssid):
    return (RadioTap() / Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff", addr2=mac, addr3=mac)
            / Dot11Beacon() / Dot11Elt(ID=0, info=ssid.encode()))


def test_expresslrs_default_names_are_drone_evidence():
    clf = WiFiClassifier()
    rx = clf.classify(_beacon("a8:00:00:00:00:01", "ExpressLRS RX"), ts=0.0)
    assert rx is not None and "SSID" in rx.vectors and "receiver" in rx.vendor
    tx = clf.classify(_beacon("a8:00:00:00:00:02", "ExpressLRS TX Backpack 123456"), ts=0.0)
    assert tx is not None and "ExpressLRS" in tx.vendor
    assert clf.classify(_beacon("a8:00:00:00:00:03", "MyHomeNetwork"), ts=0.0) is None


def test_vendor_address_frame_keeps_the_drone_name():
    clf = WiFiClassifier()
    mac = "60:60:1f:00:00:01"                              # DJI / Ryze vendor prefix
    first = clf.classify(_beacon(mac, "TELLO-ABC123"), ts=0.0)
    assert first.ssid == "TELLO-ABC123"
    data = RadioTap() / Dot11(type=2, subtype=0, addr1="ff:ff:ff:ff:ff:ff", addr2=mac, addr3=mac)
    later = clf.classify(data, ts=600.0)
    assert later is not None and later.vectors == ["OUI"]
    assert later.ssid == "TELLO-ABC123" and later.vendor == "Ryze Tello"


def test_revisit_estimate_and_site5g_hold():
    cfg = main.load_config(str(CFG / "settings.yaml"))
    for ov in ("pi.yaml", "site5g.yaml"):
        cfg = main.deep_merge(cfg, main.load_config(str(CFG / ov)))
    est = main.estimated_band_revisit_s(cfg)
    assert 6.5 <= est <= 7.5, est                          # measured 7.24 s median on the Pi
    assert float(cfg["engine"]["rf_hold_s"]) > est + 2.0
