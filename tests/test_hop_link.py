"""A 2.4 GHz digital link that keeps changing channel (RF:HOPLINK:2.4).

Field, 23 Dec 2026: the ideaForge quad further away showed 10-20 MHz blocks that stayed a few
seconds on a channel and moved on.  No block lasted, so the buzzer came two minutes late.
"""
from pathlib import Path

import pytest

from core.models import RFDetection
from main import build_bands, build_engine, deep_merge, load_config

ROOT = Path(__file__).resolve().parent.parent
CLEAN, CROWDED = ("site3.yaml",), ("site3.yaml", "crowded.yaml")
# (second, centre) as logged from 09:05:45 on
FIELD = [(0, 2447), (1, 2447), (2, 2447), (3, 2447), (5, 2412), (6, 2412), (7, 2412), (8, 2412), (8, 2472),
         (9, 2472), (10, 2412), (12, 2467), (13, 2467), (14, 2432), (14, 2467), (15, 2430)]


def _engine(profile):
    cfg = load_config(str(ROOT / "config" / "settings.yaml"))
    for o in ("pi.yaml", *profile):
        cfg = deep_merge(cfg, load_config(str(ROOT / "config" / o)))
    eng = build_engine(cfg, build_bands(cfg))
    eng.start()
    return eng


def _first(profile, sightings, **details):
    """Second of the first HOPLINK report, and whether the engine calls it red."""
    eng = _engine(profile)
    clf = eng.rf._per_band["2.4"]
    for s in sorted({t for t, _ in sightings}):
        links = [RFDetection("LINK", "2.4", mhz, 15.0, -45.0, 1_000_000.0 + s, {"width_mhz": 15.0, **details})
                 for t, mhz in sightings if t == s]
        det = clf._hop_link(links)
        if det is not None:
            ev = eng._upsert(eng._rf_to_event(det))
            assert ev.key == "RF:HOPLINK:2.4" and "changing channel" in ev.type
            return s, not eng.is_weak(ev)
    return None


@pytest.mark.parametrize("profile", [CLEAN, CROWDED])
def test_a_link_that_changes_channel_is_red_within_seconds(profile):
    s, red = _first(profile, FIELD)
    assert red and s <= 15


@pytest.mark.parametrize("sightings", [
    [(s, 2447) for s in range(60)],                                                    # one place that lasts
    [(s, c) for s in range(60) for c in (2412, 2437, 2462)],                           # three Wi-Fi networks
    [(s, (2412, 2437, 2462)[s // 3 % 3] + (s % 3 - 1) * 4) for s in range(60)],        # ... measured roughly
    [(s, (2437, 2447, 2457)[s % 2]) for s in range(60)],                               # Wi-Fi and one other link
    [(s, (2425, 2447, 2475)[s // 15 % 3]) for s in range(0, 180, 15)],                 # places, but far apart in time
])
def test_what_does_not_change_channel_is_not_reported(sightings):
    assert _first(CLEAN, sightings) is None


def test_the_whole_band_report_is_not_a_place():
    assert _first(CLEAN, FIELD, band_fill=0.6) is None


def test_other_profiles_do_not_use_it():
    for profile in ((), ("site.yaml",)):
        assert _engine(profile).rf._per_band["2.4"].lp.hop_window_s == 0
