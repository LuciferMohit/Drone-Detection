"""Three-band site profile (2.4 + 5.1 + 5.8 GHz) and the busy 2.4 GHz wide-link rule."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.rf_classifier import LinkParams  # noqa: E402
from main import build_bands, deep_merge, load_config  # noqa: E402
from scripts import sensitivity  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(*overlays):
    cfg = load_config(os.path.join(ROOT, "config/settings.yaml"))
    for ov in overlays:
        cfg = deep_merge(cfg, load_config(os.path.join(ROOT, "config", ov)))
    return cfg


def test_site3_watches_three_bands_and_makes_the_busy_2g4_block_red():
    cfg = _cfg("pi.yaml", "site3.yaml")
    bands = {b.name: b for b in build_bands(cfg)}
    assert sorted(bands) == ["2.4", "5.1", "5.8"]
    assert bands["5.1"].burst and bands["5.8"].sparse and bands["2.4"].link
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
    assert on["first_red_s"] is not None and on["first_red_s"] < 10 and "RF:WLINK:2.4" in on["keys"], on
    off = sensitivity.run("snapshot", "video24", 20.0, seconds=34.0)
    assert off["first_red_s"] is None and "RF:WLINK:2.4" not in off["keys"], off
    quiet = sensitivity.run("snapshot", "noise24", seconds=34.0, overlays=["config/site3.yaml"])
    assert quiet["keys"] == []


def test_link_that_changes_channel_keeps_the_alarm_on_in_site3():
    assert LinkParams().band_fill_min == 0.0                      # off unless a profile asks for it
    assert _cfg("pi.yaml", "site3.yaml")["rf"]["link"]["band_fill_min"] >= 0.4
    on = sensitivity.run("snapshot", "hop24", 20.0, seconds=50.0, overlays=["config/site3.yaml"])
    assert on["first_red_s"] is not None and on["first_red_s"] < 15 and on["red_share"] >= 0.6, on
