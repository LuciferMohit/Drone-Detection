"""Milestone 2: live source plumbing, Prototype 1 regressions, VTX hardening.

Hardware is replaced by ``tests/fake_hackrf_sweep.py`` and fake ``iw``/``ip``
runners, so these run anywhere without root.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest
from scapy.layers.dot11 import Dot11, Dot11Beacon, Dot11Elt, Dot11QoS, RadioTap

from core.detector_engine import DetectorEngine
from core.models import BandConfig
from core.wifi_classifier import WiFiClassifier
from sources.hackrf_live import HackRFLive, HackRFNotInstalled
from tests.simulators.rf_simulator import RFSimulator, VTXEmitter, WiFiDistractorEmitter
from sources.wifi_live import ChannelHopper, MonitorMode, WiFiLive, order_channels
from tests.simulators.wifi_simulator import build_beacon

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake_hackrf_sweep.py")
BANDS = [BandConfig("2.4", 2400, 2485), BandConfig("5.8", 5725, 5875, vtx=True)]


@pytest.fixture
def fake_hackrf(monkeypatch):
    monkeypatch.setenv("FAKE_HACKRF_RATE", "200")
    return f"{sys.executable} {FAKE}"


def _live(binary_cmd: str, **kw) -> HackRFLive:
    live = HackRFLive(BANDS, binary=FAKE, sweeps_per_band=kw.pop("sweeps_per_band", 10), retry_s=0.2, **kw)
    # Run the fake through this venv's python regardless of shebang/PATH.
    live.command = (lambda orig: (lambda band: [sys.executable] + [c for c in orig(band) if c not in ("stdbuf", "-oL")]))(live.command)
    return live


# --------------------------------------------------------------------------- #
# hackrf_live
# --------------------------------------------------------------------------- #
def test_hackrf_command_matches_spec():
    cmd = HackRFLive(BANDS).command(BANDS[1])
    cmd = [c for c in cmd if c not in ("stdbuf", "-oL")]
    assert cmd == ["hackrf_sweep", "-f", "5725:5875", "-w", "500000", "-l", "32", "-g", "32",
                   "-a", "0", "-N", "60"]          # default rf.sweeps_per_band
    assert cmd.count("-f") == 1  # cycle mode: one range per process (combined mode: see below)


def test_hackrf_passes_configured_sweeps_per_band():
    for n in (1, 80, 250):
        cmd = HackRFLive(BANDS, sweeps_per_band=n).command(BANDS[0])
        assert cmd[cmd.index("-N") + 1] == str(n)
    # Old config key still works.
    cmd = HackRFLive(BANDS, sweeps_per_burst=20).command(BANDS[0])
    assert cmd[cmd.index("-N") + 1] == "20"


def test_hackrf_rejects_sweep_forever():
    with pytest.raises(ValueError, match="sweeps_per_band"):
        HackRFLive(BANDS, sweeps_per_band=0)   # -N 0 would never leave the first band


def test_hackrf_stop_does_not_wait_for_all_sweeps(fake_hackrf, monkeypatch):
    """A long -N burst must be cut short by stop(), not run to completion."""
    monkeypatch.setenv("FAKE_HACKRF_RATE", "20")     # 100000 sweeps would take ~83 min
    src = _live(fake_hackrf, sweeps_per_band=100_000)
    got = threading.Event()

    def consume():
        for _ in src.frames():
            got.set()

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    assert got.wait(5), "no frames from fake hackrf_sweep"
    proc = src._proc
    t0 = time.time()
    src.stop()
    t.join(timeout=5)
    assert not t.is_alive(), "reader thread still blocked after stop()"
    assert proc is not None and proc.poll() is not None, "hackrf_sweep still running"
    assert time.time() - t0 < 3.0


def test_hackrf_child_survives_terminal_sigint(fake_hackrf):
    """hackrf_sweep runs in its own session, so a terminal Ctrl+C reaches only the app."""
    src = _live(fake_hackrf, sweeps_per_band=100_000)
    it = src.frames()
    next(it)
    assert os.getsid(src._proc.pid) != os.getsid(0)
    src.stop()


def test_hackrf_rejects_invalid_gains():
    with pytest.raises(ValueError):
        HackRFLive(BANDS, lna_gain=30)
    with pytest.raises(ValueError):
        HackRFLive(BANDS, vga_gain=33)


def test_hackrf_missing_binary_gives_install_hint():
    src = HackRFLive(BANDS, binary="definitely_not_hackrf_sweep")
    with pytest.raises(HackRFNotInstalled, match="pacman -S hackrf"):
        next(src.frames())


def test_hackrf_time_slices_bands(fake_hackrf):
    src = _live(fake_hackrf)
    seen = []
    for f in src.frames():
        seen.append(f.band.name)
        assert f.powers_dbm.shape == (f.band.num_bins,)
        if len(seen) >= 35:
            break
    src.stop()
    # First burst is all 2.4, then 5.8, then 2.4 again - one band per process.
    assert seen[:10] == ["2.4"] * 10 and seen[10:20] == ["5.8"] * 10 and seen[20] == "2.4"


def test_hackrf_unplugged_reports_and_retries(fake_hackrf, monkeypatch):
    monkeypatch.setenv("FAKE_HACKRF_FAIL", "notfound")
    src = _live(fake_hackrf)
    out = []
    t = threading.Thread(target=lambda: out.extend(src.frames()), daemon=True)
    t.start()
    time.sleep(1.0)
    assert src.last_error and "not detected" in src.last_error
    monkeypatch.setenv("FAKE_HACKRF_FAIL", "")  # "plug it back in"
    deadline = time.time() + 5
    while not out and time.time() < deadline:
        time.sleep(0.1)
    src.stop()
    t.join(timeout=5)
    assert out, "did not recover after the HackRF came back"
    assert src.last_error is None


# --------------------------------------------------------------------------- #
# wifi_live (no root: fake runners)
# --------------------------------------------------------------------------- #
def test_channel_order_puts_1_6_11_first():
    assert order_channels([1, 2, 3, 6, 11, 13], [36])[:3] == [1, 6, 11]
    assert order_channels(None, None)[:3] == [1, 6, 11]


def test_hopper_prunes_unsupported_channels():
    tuned = []
    hop = ChannelHopper("wlan0", [1, 6, 12, 13, 36], 0.0, threading.Event(),
                        setter=lambda i, ch: (tuned.append(ch), ch not in (12, 13))[1])
    idx = 0
    for _ in range(12):
        idx = hop.step(idx)
    assert hop.channels == [1, 6, 36] and sorted(hop.pruned) == [12, 13]
    assert tuned[:9] == [1, 6, 12, 12, 12, 13, 13, 13, 36]   # 3 tries before pruning


def test_hopper_keeps_channel_after_one_transient_failure():
    fail_once = {6}
    def setter(_iface, ch):
        if ch in fail_once:
            fail_once.discard(ch)
            return False
        return True
    hop = ChannelHopper("wlan0", [1, 6, 11], 0.0, threading.Event(), setter=setter)
    idx = 0
    for _ in range(6):
        idx = hop.step(idx)
    assert hop.channels == [1, 6, 11] and hop.pruned == []


def test_wifi_live_liveness_checks(monkeypatch):
    from sources.wifi_live import WiFiLiveError, WiFiQuietRestart
    src = WiFiLive("wlanX", quiet_warn_s=10, quiet_restart_s=60)
    src.ready = True
    monkeypatch.setattr("sources.wifi_live.interface_type", lambda i: 803)
    src._check_alive()                                   # healthy
    src._last_packet -= 20
    assert "no Wi-Fi frame" in src.status()["warning"]   # quiet: a warning, not a fault
    src._check_alive()
    src._last_packet -= 100
    with pytest.raises(WiFiQuietRestart):
        src._check_alive()
    src._last_packet = __import__("time").monotonic()
    src.hopper = ChannelHopper("wlanX", [], 0.0, threading.Event(), setter=lambda i, c: True)
    with pytest.raises(WiFiLiveError, match="rejects every channel"):
        src._check_alive()
    src.hopper = None
    monkeypatch.setattr("sources.wifi_live.interface_type", lambda i: 1)
    with pytest.raises(WiFiLiveError, match="left monitor mode"):
        src._check_alive()


def test_monitor_mode_switch_and_restore(monkeypatch):
    calls = []
    state = {"type": 1}

    def runner(cmd):
        calls.append(" ".join(cmd))
        if cmd[:3] == ["iw", "dev", "wlanX"] and cmd[-1] in ("monitor", "managed"):
            state["type"] = 803 if cmd[-1] == "monitor" else 1

    monkeypatch.setattr("sources.wifi_live.interface_type", lambda i: state["type"])
    monkeypatch.setattr("sources.wifi_live.shutil.which", lambda t: "/usr/bin/" + t)
    mm = MonitorMode("wlanX", runner=runner)
    mm.activate(auto=True)
    assert state["type"] == 803
    assert calls[0] == "nmcli device set wlanX managed no"
    mm.restore()
    assert state["type"] == 1
    assert calls[-1] == "nmcli device set wlanX managed yes"
    n = len(calls)
    mm.restore()  # idempotent
    assert len(calls) == n


def test_monitor_mode_left_alone_if_already_monitor(monkeypatch):
    monkeypatch.setattr("sources.wifi_live.interface_type", lambda i: 803)
    mm = MonitorMode("wlanX", runner=lambda c: pytest.fail(f"should not run {c}"))
    mm.activate(auto=True)
    assert mm.restore() == []


def test_wifi_live_requires_root(monkeypatch):
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    with pytest.raises(Exception, match="root"):
        next(WiFiLive("wlan0").packets())


# --------------------------------------------------------------------------- #
# Prototype 1 regressions (real Tello capture, logs/detections_2026-11-13.csv)
# --------------------------------------------------------------------------- #
TELLO_MAC = "48:1c:b9:9c:45:b1"


def test_real_tello_beacon_from_prototype1_log():
    hit = WiFiClassifier().classify(build_beacon("TELLO-9C45B1", TELLO_MAC, 2, rssi=-45), ts=0.0)
    assert hit is not None
    assert hit.vectors == ["OUI", "SSID"]
    assert hit.vendor == "Ryze Tello" and hit.mac == TELLO_MAC
    assert hit.channel == 2 and hit.rssi_dbm == -45.0


def test_receiver_context_does_not_borrow_rssi():
    # Phone -> Tello data frame: the Tello is only addr1/addr3; RSSI belongs to the phone.
    pkt = (RadioTap(present="dBm_AntSignal", dBm_AntSignal=-70)
           / Dot11(type=2, subtype=8, FCfield=0x01, addr1=TELLO_MAC,
                   addr2="ae:11:22:33:44:55", addr3=TELLO_MAC) / Dot11QoS())
    hit = WiFiClassifier().classify(pkt, ts=0.0)
    assert hit is not None and hit.vectors == ["OUI"]
    assert hit.mac == TELLO_MAC and hit.context == "BSSID"
    assert hit.rssi_dbm is None


@pytest.mark.parametrize("oui,vendor", [("04:a8:5a", "DJI / Ryze"), ("38:1d:14", "Skydio"),
                                         ("90:3a:e6", "Parrot"), ("00:26:7e", "Parrot")])
def test_prototype1_extra_ouis(oui, vendor):
    hit = WiFiClassifier().classify(build_beacon("x", f"{oui}:01:02:03", 6), ts=0.0)
    assert hit and hit.vendor == vendor


def test_syma_ssid_and_multicast_ignored():
    assert WiFiClassifier().classify(build_beacon("SYMA-X5", "a4:c3:f0:00:00:01", 6), ts=0.0).vendor == "Syma"
    mc = (RadioTap() / Dot11(type=0, subtype=8, addr1="ff:ff:ff:ff:ff:ff", addr2="a4:c3:f0:00:00:01",
                             addr3="61:60:1f:00:00:01") / Dot11Beacon() / Dot11Elt(ID=0, info=b"x"))
    assert WiFiClassifier().classify(mc, ts=0.0) is None  # 61: = multicast, not a DJI device


# --------------------------------------------------------------------------- #
# VTX detector hardening
# --------------------------------------------------------------------------- #
def _vtx_run(emitters, seed, seconds, pre=False):
    eng = DetectorEngine(BANDS)
    eng.start()
    sim = RFSimulator(BANDS, seed=seed, realtime=False)
    if pre:
        for em in emitters(0.0):
            sim.add_emitter(em)
    for f in sim.iter_frames(0, 8.5):
        eng.process_sweep(f)
    if not pre:
        for em in emitters(8.5):
            sim.add_emitter(em)
    for f in sim.iter_frames(8.5, seconds):
        if any(d.key.startswith("RF:VTX") for d in eng.process_sweep(f)):
            return f.timestamp - 8.5
    return None


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("airtime", [0.4, 0.8])
def test_busy_5ghz_wifi_is_not_a_vtx(seed, airtime):
    wifi = lambda t0: [WiFiDistractorEmitter(band="5.8", start=t0, burst_prob=airtime, power_dbm=-75,  # noqa: E731
                                             channels_mhz=(5745.0, 5785.0, 5825.0))]
    assert _vtx_run(wifi, seed, 45) is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_weak_vtx_detected_after_block_averaging(seed):
    # -89 dBm/bin is only 9 dB over the -98 floor: the per-bin +10 dB rule could never see it.
    weak = lambda t0: [VTXEmitter(band="5.8", start=t0, power_dbm=-89.0)]  # noqa: E731
    lat = _vtx_run(weak, seed, 6)
    assert lat is not None and lat <= 4.0


def test_fading_vtx_still_detected():
    fading = lambda t0: [VTXEmitter(band="5.8", start=t0, power_dbm=-70.0, fade_db=2.0)]  # noqa: E731
    assert _vtx_run(fading, 5, 6) is not None


def test_engine_never_reports_clear_without_sensors():
    eng = DetectorEngine(BANDS, rf_enabled=False, wifi_enabled=False)
    eng.start()
    assert eng.state == "SENSORS OFFLINE"
    eng.wifi_enabled = True
    assert eng.state == "CLEAR (SCANNING)"


def test_hung_hackrf_sweep_is_killed_and_restarted(tmp_path):
    """Seen on the Pi: hackrf_sweep alive for 20 minutes without printing a line."""
    import stat
    import sys as _sys
    marker = tmp_path / "ran_once"
    fake = tmp_path / "hang_then_work.py"
    fake.write_text(f"""#!{_sys.executable}
import os, subprocess, sys, time
marker = {str(marker)!r}
if not os.path.exists(marker):
    open(marker, "w").close()
    print("2026-12-15, 12:00:00.000000, 2400000000, 2405000000, 500000.00, 20, " + ", ".join(["-70.0"] * 10), flush=True)
    time.sleep(600)                      # hang: alive, silent
os.execv(sys.executable, [sys.executable, {os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_hackrf_sweep.py")!r}] + sys.argv[1:])
""")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    band = BandConfig("2.4", 2400, 2485)
    src = HackRFLive([band], binary=str(fake), sweeps_per_band=3, stall_s=1.0, retry_s=0.1)
    t0 = time.time()
    got = []
    for frame in src.frames():
        got.append(frame)
        if len(got) >= 4:
            break
    src.stop()
    assert src.stalls == 1                       # the hung process was killed once...
    assert len(got) >= 4 and time.time() - t0 < 20   # ...and sweeping resumed by itself


# --------------------------------------------------------------------------- #
# Combined sweep mode (rf.sweep_mode: combined)
# --------------------------------------------------------------------------- #
def test_combined_command_has_every_band_and_never_stops():
    cmd = [c for c in HackRFLive(BANDS, sweep_mode="combined").command() if c not in ("stdbuf", "-oL")]
    assert cmd[:5] == ["hackrf_sweep", "-f", "2400:2485", "-f", "5725:5875"]
    assert "-N" not in cmd                          # one process, sweeps until stopped
    with pytest.raises(ValueError, match="sweep_mode"):
        HackRFLive(BANDS, sweep_mode="parallel")


def test_combined_mode_routes_every_band_from_one_process(fake_hackrf):
    src = HackRFLive(BANDS, binary=FAKE, sweep_mode="combined", retry_s=0.2)
    src.command = (lambda orig: (lambda band=None: [sys.executable] + [c for c in orig(band) if c not in ("stdbuf", "-oL")]))(src.command)
    seen: dict[str, int] = {}
    t0 = time.monotonic()
    for frame in src.frames():
        seen[frame.band.name] = seen.get(frame.band.name, 0) + 1
        assert frame.powers_dbm.size == frame.band.num_bins
        if min(seen.get("2.4", 0), seen.get("5.8", 0)) >= 20 or time.monotonic() - t0 > 10:
            break
    src.stop()
    assert seen.get("2.4", 0) >= 20 and seen.get("5.8", 0) >= 20, seen
    # bands alternate sweep by sweep instead of 60-sweep dwells
    assert abs(seen["2.4"] - seen["5.8"]) <= 2
    assert src.bursts == 0                          # never restarted


def test_combined_revisit_estimate_is_one_sweep():
    import main
    cfg = main.load_config(os.path.join(HERE, "..", "config", "settings.yaml"))
    for ov in ("site.yaml", "combined.yaml"):
        cfg = main.deep_merge(cfg, main.load_config(os.path.join(HERE, "..", "config", ov)))
    assert main.hackrf_kwargs(cfg)["sweep_mode"] == "combined"
    assert main.estimated_band_revisit_s(cfg) < 0.2
    assert cfg["rf"]["fhss"]["window_s"] == 3.0
