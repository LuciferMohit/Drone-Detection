"""Site profile (2.4 + 5.8 GHz, 5.1 GHz switched off) and the busy 2.4 GHz wide-link rule."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detector_engine import STATE_ALERT  # noqa: E402
import numpy as np  # noqa: E402

from core.models import RFDetection, SweepFrame  # noqa: E402
from core.rf_classifier import LinkParams  # noqa: E402
from main import build_bands, build_engine, deep_merge, load_config  # noqa: E402
from scripts import sensitivity  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(*overlays):
    cfg = load_config(os.path.join(ROOT, "config/settings.yaml"))
    for ov in overlays:
        cfg = deep_merge(cfg, load_config(os.path.join(ROOT, "config", ov)))
    return cfg


def test_site3_watches_2g4_and_5g8_and_makes_the_busy_2g4_block_red():
    cfg = _cfg("pi.yaml", "site3.yaml")
    bands = {b.name: b for b in build_bands(cfg)}
    assert sorted(bands) == ["2.4", "5.8"]
    off = [b for b in cfg["rf"]["bands"] if not b.get("enabled", True)]
    assert [b["name"] for b in off] == ["5.1"] and off[0]["burst"]    # set up, one word to switch on
    assert bands["5.8"].sparse and bands["2.4"].link
    assert cfg["rf"]["link"]["wide_low_min_rate"] >= 0.05
    weak = cfg["engine"]["weak_key_prefixes"]
    assert not any("RF:WLINK:2.4".startswith(w) for w in weak)        # red
    assert not any("RF:BURST:5.1:5220".startswith(w) for w in weak)   # the Sanjay link: red
    assert any("RF:FHSS:2.4".startswith(w) for w in weak)             # Bluetooth-like hopper: amber
    assert cfg["rf"]["record_raw_enabled"] is True


def test_wide_block_rule_is_off_everywhere_else():
    assert LinkParams().wide_low_min_rate == 0.0
    for prof in ("site.yaml", "site5g.yaml"):
        assert "wide_low_min_rate" not in (_cfg("pi.yaml", prof)["rf"].get("link") or {})


def test_busy_wifi_type_video_link_on_2g4_is_red_only_in_site3():
    on = sensitivity.run("snapshot", "video24", 20.0, seconds=34.0, overlays=["config/site3.yaml"])
    assert on["first_red_s"] is not None and on["first_red_s"] < 20 and "RF:WLINK:2.4" in on["keys"], on   # ~5 s + engine.persist
    off = sensitivity.run("snapshot", "video24", 20.0, seconds=34.0)
    assert off["first_red_s"] is None and "RF:WLINK:2.4" not in off["keys"], off
    quiet = sensitivity.run("snapshot", "noise24", seconds=34.0, overlays=["config/site3.yaml"])
    assert quiet["keys"] == []


def test_link_that_changes_channel_keeps_the_alarm_on_in_site3():
    assert LinkParams().band_fill_min == 0.0                      # off unless a profile asks for it
    assert _cfg("pi.yaml", "site3.yaml")["rf"]["link"]["band_fill_min"] >= 0.4
    on = sensitivity.run("snapshot", "hop24", 20.0, seconds=60.0, overlays=["config/site3.yaml"])
    assert on["first_red_s"] is not None and on["first_red_s"] < 20 and on["red_share"] >= 0.6, on   # ~10 s + 5 of 8 s


class _Sink:
    def __init__(self): self.calls = []
    def on_detection(self, ev): self.calls.append("red")
    def on_possible(self, ev): self.calls.append("amber")
    def on_downgrade(self): self.calls.append("downgrade")
    def on_clear(self): self.calls.append("clear")


def _engine():
    eng = build_engine(_cfg("pi.yaml", "site3.yaml"), build_bands(_cfg("pi.yaml", "site3.yaml")))
    eng.start()
    sink = _Sink()
    eng.sinks.append(sink)
    return eng, sink


def _feed(eng, seconds, start, centre=2437.0, fill=None, duty=0.15, width=20.0):
    """One 2.4 GHz link report per second at the given seconds after ``start``."""
    last = 0
    for s in seconds:
        for q in range(last, s):
            eng.tick(start + q)
        t, last = start + s, s
        eng._upsert(eng._rf_to_event(RFDetection(
            kind="LINK", band="2.4", center_mhz=centre, bandwidth_mhz=width, peak_dbm=-50.0, timestamp=t,
            details={"wide": True, "duty_cycle": duty, "width_mhz": width, **({"band_fill": fill} if fill else {})})))
        eng.tick(t)


def test_short_hotspot_bursts_on_2g4_do_not_sound_the_buzzer_in_site3():
    # Seconds of the sightings in the field log of 22 Dec 2026, 18:49:39-18:59:34, no drone near.
    eng, sink = _engine()
    log = [0, *range(43, 50), 65, 74, 75, 76, 77, 156, 157, 177, 181, 182, 321, 322, 483, 484, 534, 535, 584, 585]
    _feed(eng, log, 1_000_000.0)
    assert "amber" in sink.calls and "red" not in sink.calls, sink.calls


def test_2g4_block_that_lasts_is_red_once_and_stays_red():
    eng, sink = _engine()
    _feed(eng, range(0, 11), 1_000_000.0)
    assert "red" not in sink.calls
    # ... also when its centre wanders into another 5 MHz key
    _feed(eng, range(0, 40), 1_000_011.0, centre=2443.0)
    assert sink.calls.count("red") >= 1 and "downgrade" not in sink.calls and "clear" not in sink.calls
    assert eng.state == STATE_ALERT
    eng.tick(1_000_075.0)
    assert sink.calls[-1] == "clear"
    _feed(eng, [0], 1_000_100.0)
    assert sink.calls[-1] == "amber"                 # starts from the beginning after it was lost


def test_whole_band_link_is_red_after_five_seconds_in_site3():
    eng, sink = _engine()
    _feed(eng, range(0, 4), 1_000_000.0, fill=0.8)
    assert sink.calls == ["amber"]
    _feed(eng, [0], 1_000_004.0, fill=0.8)
    assert sink.calls.count("red") == 1


def test_less_full_band_needs_longer_in_site3():
    eng, sink = _engine()
    _feed(eng, range(0, 7), 1_000_000.0, fill=0.55)
    assert sink.calls == ["amber"]
    _feed(eng, [0], 1_000_007.0, fill=0.55)
    assert sink.calls.count("red") == 1


def test_whole_band_seen_now_and_then_is_silent_in_site3():
    # Living area, 22 Dec 2026: 22:08:14 and 22:11:43, a sighting or two each, no drone on.
    eng, sink = _engine()
    _feed(eng, [0, 1, 6, 7, 12, 13, 18, 19, 209, 210], 1_000_000.0, fill=0.59)
    assert "amber" in sink.calls and "red" not in sink.calls, sink.calls


def test_wifi_on_several_channels_does_not_add_up_to_one_lasting_link():
    eng, sink = _engine()
    for s in range(60):                              # some channel is busy every second, none of them all the time
        _feed(eng, [0], 1_000_000.0 + s, centre=(2412.5, 2437.0, 2465.8)[s % 3], duty=0.3)
    assert "amber" in sink.calls and "red" not in sink.calls, sink.calls


def test_a_lasting_link_does_not_turn_other_channels_red():
    eng, _ = _engine()
    for s in range(30):
        _feed(eng, [0], 1_000_000.0 + s, centre=2437.0, duty=0.3)
    _feed(eng, [0], 1_000_029.5, centre=2470.0, duty=0.14)
    by = {k: eng.is_weak(e) for k, e in eng.active.items()}
    assert by == {"RF:WLINK:2.4:2435": False, "RF:WLINK:2.4:2470": True}


def test_confirmed_alarm_is_logged_as_confirmed(tmp_path):
    import csv
    from alerts.csv_logger import CSVDetectionLogger
    eng, _ = _engine()
    eng.listeners.append(CSVDetectionLogger(str(tmp_path)))
    _feed(eng, range(0, 26), 1_000_000.0)
    eng.tick(1_000_060.0)
    rows = [r["event"] for f in tmp_path.glob("*.csv") for r in csv.DictReader(open(f))]
    assert rows == ["DETECTED", "CONFIRMED", "LOST"]


def test_busy_block_is_confirmed_sooner_than_a_thin_one():
    def first_red(duty, width=20.0):
        eng, sink = _engine()
        for s in range(40):
            _feed(eng, [0], 1_000_000.0 + s, duty=duty, width=width)
            if "red" in sink.calls:
                return s
    assert first_red(0.40, width=40.0) == 3          # 4 of 6 s: ideaForge link staying on one channel
    assert first_red(0.57, width=27.0) == 11         # living area, 22 Dec 2026: busy Wi-Fi, no drone
    assert first_red(0.30) == 11                     # 12 of 15 s
    assert first_red(0.19) == 21                     # 22 of 25 s: DJI-type link on 2.4 GHz


def test_dji_type_link_on_2g4_still_sounds_in_site3():
    r = sensitivity.run("snapshot", "dji24", 20.0, seconds=50.0, overlays=["config/site3.yaml"])
    assert r["first_red_s"] is not None and r["first_red_s"] < 32, r


def test_analog_fpv_on_5g8_is_red_within_seconds_in_site3():
    r = sensitivity.run("snapshot", "fpv58", 20.0, seconds=34.0, overlays=["config/site3.yaml"])
    assert r["first_red_s"] is not None and r["first_red_s"] < 6 and r["red_share"] > 0.8, r


def test_whole_band_at_once_is_not_taken_for_a_link():
    """Field, 22 Dec 2026, 19:02:38: 8 s with the whole 2.4 GHz band raised in the same sweeps."""
    cfg = _cfg("pi.yaml", "site3.yaml")
    eng, sink = _engine()
    band = next(b for b in build_bands(cfg) if b.name == "2.4")
    rng, keys, t = np.random.default_rng(3), set(), 1_000_000.0
    eng.listeners.append(lambda kind, ev: keys.add(ev.key))
    for i in range(int(40 * 16)):
        t += 1 / 16
        p = rng.normal(-70.0, 2.0, band.num_bins)
        if 20 <= i / 16 < 28 and i % 4:
            p += 25.0
        eng.process_sweep(SweepFrame(band=band, timestamp=t, powers_dbm=p))
    assert "RF:WLINK:2.4:FULL" in keys and "RF:WLINK:2.4:BAND" not in keys, keys
    assert "red" not in sink.calls
