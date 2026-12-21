"""scripts/hunt.py: search band by band, lock on, focus, confirm - with a fake HackRF
whose transmitter is switched on and off between the steps like the operator would."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import hunt  # noqa: E402

FAKE = f"{sys.executable} {os.path.join(HERE, 'fake_hackrf_sweep.py')}"


def _run(tmp_path, monkeypatch, tone_on, tone_off, ranges="2400:2500,5700:5800"):
    monkeypatch.setenv("FAKE_HACKRF_RATE", "150")
    monkeypatch.setenv("FAKE_HACKRF_TONE", tone_off)
    steps = []

    def ask(msg):
        steps.append(msg.split(" - ")[0])
        os.environ["FAKE_HACKRF_TONE"] = tone_on if ("SEARCH" in msg) else tone_off

    # dwell 3 s: a transmitter on in 20 % of ~400 sweeps gives z ~ 9 against the limit of 6.
    # (With 1.5 s it was z ~ 6.5 and the test failed about one run in ten.)
    a = hunt.argparse.Namespace(dwell=3.0, rounds=1, focus_s=2.0, iq_s=0.0, thr_db=15.0, min_rise=0.03,
                                min_z=6.0, lna=32, vga=32, amp=0, out=str(tmp_path))
    h = hunt.Hunt(a, hunt.Sweeper(FAKE, 32, 32, 0, 500000), ask, lambda s: None)
    return h.run(hunt.parse_ranges(ranges)), steps, h


def test_hunt_locks_on_focuses_and_confirms(tmp_path, monkeypatch):
    res, steps, h = _run(tmp_path, monkeypatch, tone_on="5766:0.2:-40", tone_off="")
    assert steps == ["STEP 1", "STEP 2", "STEP 4"]
    assert res is not None and res["verdict"] == "DRONE SIGNAL", "\n".join(h.report)
    assert abs(res["focus"]["centre_mhz"] - 5766) < 2 and res["focus"]["width_mhz"] <= 5
    assert 0.1 < res["focus"]["share_of_sweeps"] < 0.35
    assert not res["image_suspected"] and res["gone_when_off"]
    assert (tmp_path / "focus_a.csv.gz").exists() and (tmp_path / "focus.npz").exists()


def test_hunt_ignores_a_transmitter_that_was_already_on(tmp_path, monkeypatch):
    res, _, h = _run(tmp_path, monkeypatch, tone_on="2440:0.5:-40", tone_off="2440:0.5:-40")
    assert res is None, "\n".join(h.report)


def test_hunt_does_not_confirm_a_signal_that_stays_on(tmp_path, monkeypatch):
    # appears with the drone switch-on, but is still there when the drone goes off again
    monkeypatch.setenv("FAKE_HACKRF_RATE", "150")
    monkeypatch.setenv("FAKE_HACKRF_TONE", "")

    def ask(msg):
        if "SEARCH" in msg:
            os.environ["FAKE_HACKRF_TONE"] = "2466:0.3:-40"

    a = hunt.argparse.Namespace(dwell=1.5, rounds=1, focus_s=2.0, iq_s=0.0, thr_db=15.0, min_rise=0.03,
                                min_z=6.0, lna=32, vga=32, amp=0, out=str(tmp_path))
    h = hunt.Hunt(a, hunt.Sweeper(FAKE, 32, 32, 0, 500000), ask, lambda s: None)
    res = h.run(hunt.parse_ranges("2400:2500"))
    assert res is not None and res["verdict"] == "NOT CONFIRMED" and not res["gone_when_off"]
