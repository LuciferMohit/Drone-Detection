"""Module 2: raw sweep recorder, detection-log retention, offline replay."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import threading
from datetime import date

import pytest

from alerts.csv_logger import CSVDetectionLogger
from core.models import BandConfig, DetectionEvent
from sources.raw_recorder import RawSweepRecorder, raw_files

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests")
REPLAY = os.path.join(ROOT, "scripts", "replay_sweep.py")
LINE = ("2026-12-04, 10:15:00.123456, 2400000000, 2405000000, 500000.00, 20, "
        + ", ".join(["-71.25"] * 10))


# --------------------------------------------------------------------------- #
# Raw recorder
# --------------------------------------------------------------------------- #
def test_recorder_rotates_and_prunes_oldest(tmp_path):
    rec = RawSweepRecorder(tmp_path, max_file_mb=8 / 1024, max_total_mb=24 / 1024,
                           gzip_output=False, check_every_mb=1 / 1024)   # 8 KB files, 24 KB cap
    first = rec.start()
    for _ in range(1200):                                             # ~170 KB of lines
        rec.write_line(LINE)
    current = rec.current
    rec.stop()

    files = raw_files(tmp_path)
    total = sum(p.stat().st_size for p in files)
    assert rec.files_written >= 15, "never rotated"
    assert rec.files_deleted >= 10, "never pruned"
    assert total <= rec.max_total_bytes + len(LINE) + 1, f"directory over the cap: {total}"
    assert first not in files, "oldest file should have been deleted"
    assert current in files, "the newest file must survive"
    for p in files[:-1]:                                              # every closed file respected the size cap
        assert p.stat().st_size <= rec.max_file_bytes + len(LINE) + 1
    assert all(p.name.startswith("raw_sweep_") and p.name.endswith(".csv") for p in files)
    # names sort oldest -> newest even for several rotations in the same second
    assert [p.name for p in files] == sorted(p.name for p in files)


def test_recorder_total_cap_counts_files_from_earlier_sessions(tmp_path):
    old = []
    for i in range(5):
        p = tmp_path / f"raw_sweep_20260101_00000{i}.csv"
        p.write_bytes(b"x" * 10_000)
        old.append(p)
    (tmp_path / "notes.txt").write_bytes(b"y" * 50_000)                # not ours: never touched
    rec = RawSweepRecorder(tmp_path, max_file_mb=10 / 1024, max_total_mb=30 / 1024, gzip_output=False)
    rec.start()
    rec.stop()
    left = raw_files(tmp_path)
    assert sum(p.stat().st_size for p in left) <= 30 * 1024
    assert not old[0].exists() and not old[1].exists() and old[4].exists()
    assert (tmp_path / "notes.txt").exists()


def test_recorder_gzip_roundtrip_and_toggle(tmp_path):
    rec = RawSweepRecorder(tmp_path, gzip_output=True)
    assert not rec.recording
    rec.write_line(LINE)                       # ignored while stopped
    f1 = rec.start()
    assert rec.start() == f1                   # idempotent
    for i in range(50):
        rec.write_line(LINE + "\n")
    rec.stop()
    rec.stop()                                 # idempotent
    f2 = rec.start()
    rec.write_line(LINE)
    rec.stop()
    assert f1 != f2 and f1.name.endswith(".csv.gz")
    with gzip.open(f1, "rt") as fh:
        lines = fh.read().splitlines()
    assert lines == [LINE] * 50
    st = rec.status()
    assert st["recording"] is False and st["files"] == 2 and st["lines"] == 51


def test_recorder_survives_power_cut(tmp_path):
    """gzip without its trailer (never closed) is still readable up to the last flush."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from replay_sweep import read_lines
    rec = RawSweepRecorder(tmp_path, gzip_output=True, flush_s=0.0)
    path = rec.start()
    for _ in range(200):
        rec.write_line(LINE)
    data = path.read_bytes()                   # "power cut": copy the file as it is on disk
    cut = tmp_path / "cut.csv.gz"
    cut.write_bytes(data)
    info = {}
    got = list(read_lines(str(cut), info))
    rec.stop()
    assert len(got) >= 190 and info.get("truncated")


def test_recorder_rejects_bad_caps(tmp_path):
    with pytest.raises(ValueError):
        RawSweepRecorder(tmp_path, max_file_mb=100, max_total_mb=50)
    with pytest.raises(ValueError):
        RawSweepRecorder(tmp_path, max_file_mb=0)


def test_recorder_thread_safe_toggle(tmp_path):
    rec = RawSweepRecorder(tmp_path, max_file_mb=4 / 1024, max_total_mb=40 / 1024, gzip_output=False)
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            rec.write_line(LINE)

    t = threading.Thread(target=writer)
    t.start()
    for _ in range(30):
        rec.start()
        rec.stop()
    stop.set()
    t.join()
    assert rec.last_error is None


def test_hackrf_live_feeds_recorder(tmp_path, monkeypatch):
    from sources.hackrf_live import HackRFLive
    monkeypatch.setenv("FAKE_HACKRF_RATE", "200")
    bands = [BandConfig("2.4", 2400, 2485), BandConfig("5.8", 5725, 5875, vtx=True)]
    src = HackRFLive(bands, binary=os.path.join(HERE, "fake_hackrf_sweep.py"), sweeps_per_band=5)
    src.command = (lambda orig: (lambda b: [sys.executable] + [c for c in orig(b) if c not in ("stdbuf", "-oL")]))(src.command)
    src.recorder = RawSweepRecorder(tmp_path, gzip_output=False)
    src.recorder.start()
    n = 0
    for _ in src.frames():
        n += 1
        if n >= 12:
            break
    src.stop()
    src.recorder.stop()
    text = raw_files(tmp_path)[0].read_text().splitlines()
    assert len(text) >= 12 * 4
    assert {ln.split(",")[2].strip()[:4] for ln in text} >= {"2400", "5725"}   # both bands recorded


def test_build_recorder_from_config(tmp_path):
    from main import build_recorder, deep_merge, load_config
    cfg = load_config(os.path.join(ROOT, "config", "settings.yaml"))
    rec = build_recorder(cfg)
    assert rec is not None and not rec.recording
    assert str(rec.directory) == os.path.join(ROOT, "recordings")
    assert rec.max_file_bytes == 50 * 1024 * 1024 and rec.max_total_bytes == 1024 * 1024 * 1024
    assert cfg["rf"]["record_raw_enabled"] is False
    cfg = deep_merge(cfg, {"rf": {"record_raw_dir": str(tmp_path), "record_max_total_mb": 64}})
    assert build_recorder(cfg).directory == tmp_path
    assert build_recorder(deep_merge(cfg, {"rf": {"enabled": False}})) is None


# --------------------------------------------------------------------------- #
# Detection CSV retention
# --------------------------------------------------------------------------- #
def _mk(tmp_path, d: str, size: int = 100):
    p = tmp_path / f"detections_{d}.csv"
    p.write_bytes(b"x" * size)
    return p


def test_csv_retention_by_age(tmp_path):
    keep = _mk(tmp_path, "2026-12-04")
    old = _mk(tmp_path, "2026-10-01")
    edge = _mk(tmp_path, "2026-11-04")         # exactly 30 days old: kept
    recent = _mk(tmp_path, "2026-11-20")
    other = tmp_path / "detections_backup.csv"
    other.write_text("not a daily log")
    lg = CSVDetectionLogger(str(tmp_path), max_days=30, max_total_mb=None)
    removed = lg.prune(keep=keep, today=date(2026, 12, 4))
    assert removed == [old.name]
    assert keep.exists() and edge.exists() and recent.exists() and other.exists()


def test_csv_retention_by_total_size(tmp_path):
    files = [_mk(tmp_path, f"2026-12-0{d}", 40_000) for d in range(1, 5)]   # 4 x 40 KB
    lg = CSVDetectionLogger(str(tmp_path), max_days=None, max_total_mb=100 / 1024)  # 100 KB
    removed = lg.prune(keep=files[-1], today=date(2026, 12, 4))
    assert removed == [files[0].name, files[1].name]
    assert sum(p.stat().st_size for p in tmp_path.glob("detections_*.csv")) <= 100 * 1024
    # Today's file is never deleted, even if it alone is over the cap.
    lg2 = CSVDetectionLogger(str(tmp_path), max_days=None, max_total_mb=1 / 1024)
    lg2.prune(keep=files[-1], today=date(2026, 12, 4))
    assert files[-1].exists() and not files[2].exists()


def test_csv_retention_runs_once_per_rollover(tmp_path):
    _mk(tmp_path, "2020-01-01")
    lg = CSVDetectionLogger(str(tmp_path), max_days=30, max_total_mb=256)
    ev = DetectionEvent(key="RF:FHSS:2.4", source="RF", type="FHSS control link", freq_label="2402-2480 MHz",
                        rssi_dbm=-30.0, first_seen=1.0, last_seen=2.0)
    lg("detected", ev)
    lg("lost", ev)
    assert lg.deleted == ["detections_2020-01-01.csv"]
    _mk(tmp_path, "2020-01-02")
    lg("detected", ev)                           # same day: no second scan
    assert (tmp_path / "detections_2020-01-02.csv").exists()
    today = lg._path()
    assert today.exists() and len(today.read_text().splitlines()) == 4   # header + 3 rows


# --------------------------------------------------------------------------- #
# Offline replay (scripts/replay_sweep.py) on a simulated capture
# --------------------------------------------------------------------------- #
def _write_capture(path, gz: bool, seconds: float = 44.0, sweeps_per_band: int = 10) -> None:
    """A capture laid out like the live recorder's: bursts of N sweeps per band, alternating.
    Quiet for 14 s, FHSS hopper from 14 s on, 5.8 GHz VTX from 22 s to 30 s."""
    from tests.simulators.rf_simulator import RFSimulator
    bands = [BandConfig("2.4", 2400, 2485, fhss=True), BandConfig("5.8", 5725, 5875, fhss=True, vtx=True)]
    sim = RFSimulator(bands, seed=21, realtime=False)
    t0 = 1_796_000_000.0
    sim.inject("fhss", duration_s=None, start=t0 + 14.0)
    sim.inject("vtx", duration_s=8.0, start=t0 + 22.0)
    lines = []
    t = t0
    k = 0
    while t < t0 + seconds:
        name = ("2.4", "5.8")[k % 2]
        for _ in range(sweeps_per_band):
            lines.extend(sim.generate_csv_lines(name, t))
            t += 0.05
        k += 1
    data = "\n".join(lines) + "\n"
    if gz:
        with gzip.open(path, "wt") as fh:
            fh.write(data)
    else:
        path.write_text(data)


def _replay(*args):
    out = subprocess.run([sys.executable, REPLAY, *map(str, args), "--json"], capture_output=True,
                         text=True, timeout=120, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    p = tmp_path_factory.mktemp("cap") / "raw_sweep_20261204_101500.csv.gz"
    _write_capture(p, gz=True)
    return p


def test_replay_reports_calibration_transitions_and_detections(capture):
    r = _replay(capture)
    assert r["frames"] > 800 and r["bad_lines"] == 0 and r["truncated"] is None
    assert r["timing"] == "file timestamps" and 43 < r["duration_s"] < 45   # VTX (22-30 s) expires inside it
    for c in r["calibration"].values():
        assert c["calibrated"] and 7.5 <= c["calibrated_after_s"] <= 10
        assert -101 < c["floor_median_db"] < -95
    path = [t["to"] for t in r["transitions"]]
    assert path == ["CLEAR", "AMBER", "RED", "AMBER", "CLEAR"], path
    amber = r["transitions"][1]
    red = r["transitions"][2]
    assert 14 <= amber["offset_s"] <= 17 and "RF:FHSS:2.4" in amber["active"]
    assert 22 <= red["offset_s"] <= 25 and any(k.startswith("RF:VTX:5.8") for k in red["active"])
    keys = {d["key"]: d for d in r["detections"]}
    fhss = keys["RF:FHSS:2.4"]
    assert fhss["indicator"] == "weak" and fhss["hits"] > 10 and fhss["episodes"] >= 1
    assert fhss["span_mhz"][0] < 2420 and fhss["span_mhz"][1] > 2460
    vtx = [d for k, d in keys.items() if k.startswith("RF:VTX:5.8")]
    assert len(vtx) == 1 and vtx[0]["indicator"] == "strong" and "5800" in vtx[0]["peak_freq"]
    assert r["final_state"] == "CLEAR (SCANNING)"


def test_replay_with_site_overlay_makes_fhss_red(capture):
    r = _replay(capture, "--overlay", os.path.join(ROOT, "config", "site_test.yaml"))
    path = [t["to"] for t in r["transitions"]]
    assert path[:2] == ["CLEAR", "RED"], path
    assert "RF:FHSS:2.4" in r["transitions"][1]["active"]
    assert r["weak_key_prefixes"] == []


def test_replay_plain_csv_synthetic_rate_and_text_report(tmp_path):
    p = tmp_path / "cap.csv"
    _write_capture(p, gz=False, seconds=20.0)
    r = _replay(p, "--rate", 20)
    assert r["timing"] == "synthetic 20.0 sweeps/s"
    assert abs(r["duration_s"] - (r["frames"] - 1) / 20) < 0.01
    txt = subprocess.run([sys.executable, REPLAY, str(p)], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert txt.returncode == 0
    for heading in ("Calibration", "Banner transitions", "Detections", "Final state"):
        assert heading in txt.stdout
    assert "RF:FHSS:2.4" in txt.stdout


def test_replay_rejects_missing_file(tmp_path):
    out = subprocess.run([sys.executable, REPLAY, str(tmp_path / "nope.csv")], capture_output=True, text=True)
    assert out.returncode == 2
