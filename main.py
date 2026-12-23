#!/usr/bin/env python3
"""Dual-Sensor (Wi-Fi + RF) Drone Detector - Phase 1 entry point.

Real sensors only: a HackRF One (``hackrf_sweep``) and, optionally, a Wi-Fi
adapter in monitor mode.  There is no simulation in the application; the
simulators used by the test suite live in ``tests/simulators/``.

    .venv/bin/python main.py --no-wifi                 # HackRF only, no root needed
    sudo .venv/bin/python main.py --iface wlan1        # HackRF + Wi-Fi monitor mode
    .venv/bin/python main.py --overlay config/pi.yaml  # Raspberry Pi settings on top
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import replace
from datetime import datetime
from typing import Any, Optional

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from alerts.base import AlertSink, MultiSink  # noqa: E402
from alerts.desktop_alert import DesktopAlert  # noqa: E402
from core.background import BackgroundWriter, BufferedLines  # noqa: E402
from core.detector_engine import DetectorEngine  # noqa: E402
from core.models import BandConfig  # noqa: E402
from sources.base import RFSource, WiFiSource  # noqa: E402


def load_config(path: str) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay ``over`` onto ``base`` (dicts merge, everything else replaces)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_bands(cfg: dict[str, Any]) -> list[BandConfig]:
    bw = float(cfg["rf"].get("hackrf", {}).get("bin_width_hz", 500_000))
    return [BandConfig(name=str(b["name"]), start_mhz=float(b["start_mhz"]), stop_mhz=float(b["stop_mhz"]),
                       bin_width_hz=bw, fhss=bool(b.get("fhss", True)), vtx=bool(b.get("vtx", False)),
                       burst=bool(b.get("burst", False)), link=bool(b.get("link", False)),
                       sparse=bool(b.get("sparse", False)))
            for b in cfg["rf"]["bands"] if b.get("enabled", True)]


def hackrf_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Arguments for ``HackRFLive``: ``rf.hackrf`` plus ``rf.sweeps_per_band``.

    The old ``rf.hackrf.sweeps_per_burst`` key is still honoured when
    ``rf.sweeps_per_band`` is not set.
    """
    from sources.hackrf_live import DEFAULT_SWEEPS_PER_BAND
    hk = dict(cfg["rf"].get("hackrf") or {})
    legacy = hk.pop("sweeps_per_burst", None)
    n = cfg["rf"].get("sweeps_per_band")
    hk["sweeps_per_band"] = int(n if n is not None else legacy if legacy is not None else DEFAULT_SWEEPS_PER_BAND)
    hk["sweep_mode"] = str(cfg["rf"].get("sweep_mode", "cycle"))
    return hk


def receiver_mismatch(cfg: dict[str, Any], integrated: Optional[bool] = None) -> Optional[str]:
    """Thresholds and receiver mode must match: integrate-mode thresholds (a few dB) on
    single-FFT snapshots (+-5.6 dB of noise per bin) would alarm on noise.  ``integrated``
    says what the data really is (replay); ``None`` = what the config asks the HackRF for."""
    rf = cfg["rf"]
    if integrated is None:
        integrated = bool((rf.get("hackrf") or {}).get("fft_bin_hz"))
    low = float((rf.get("fhss") or {}).get("threshold_db", 12.0)) < 8.0
    if low and not integrated:
        return ("the thresholds are integrate-mode values (rf.fhss.threshold_db < 8) but the sweep data is "
                "single-FFT snapshots: expect false alarms. Use config/integrate.yaml as a whole, or none of it")
    if integrated and not low:
        return ("the sweep data is integrated (long FFT) but the thresholds are snapshot-mode values: "
                "it works, but far less sensitively than it could. Add config/integrate.yaml")
    return None


def resolve_path(d: str) -> str:
    return d if os.path.isabs(d) else os.path.join(ROOT, d)


def build_recorder(cfg: dict[str, Any]):
    """The raw sweep recorder (always built when RF is on, so it can be toggled live)."""
    rf = cfg["rf"]
    if not rf.get("enabled", True):
        return None
    from sources.raw_recorder import RawSweepRecorder
    return RawSweepRecorder(resolve_path(str(rf.get("record_raw_dir", "recordings"))),
                            max_file_mb=float(rf.get("record_max_file_mb", 50)),
                            max_total_mb=float(rf.get("record_max_total_mb", 1024)),
                            max_file_min=float(rf.get("record_max_file_min", 10)),
                            gzip_output=bool(rf.get("record_raw_gzip", True)))


def estimated_band_revisit_s(cfg: dict[str, Any], step_s: float = 0.003, reopen_s: float = 0.7) -> float:
    """Conservative time before the HackRF comes back to a band (worst band).

    While one band waits, the HackRF dwells ``rf.sweeps_per_band`` sweeps on every
    OTHER band; one sweep costs one ``hackrf_sweep`` 20 MHz tuning step per 20 MHz of
    span (~2.75 ms per step measured with a real HackRF One; ``step_s`` = 3 ms for
    margin), plus a USB re-open per band switch (0.68 s measured on the Pi, 20 Dec 2026).  The live value is measured by
    core/health.py (``band_revisit_s``) and shown/warned on the dashboard.
    """
    import math
    bands = [b for b in cfg["rf"]["bands"] if b.get("enabled", True)]
    steps = {str(b["name"]): max(1, math.ceil((float(b["stop_mhz"]) - float(b["start_mhz"])) / 20.0))
             for b in bands}
    if hackrf_kwargs(cfg)["sweep_mode"] == "combined":
        return round(sum(steps.values()) * step_s, 3)        # every band in every sweep
    if len(bands) < 2:
        return 0.0
    n = hackrf_kwargs(cfg)["sweeps_per_band"]
    worst = 0.0
    for name in steps:
        wait = sum(n * k * step_s + reopen_s for other, k in steps.items() if other != name) + reopen_s
        worst = max(worst, wait)
    return round(worst, 2)


def build_engine(cfg: dict[str, Any], bands: Optional[list[BandConfig]] = None) -> DetectorEngine:
    eng = cfg.get("engine", {})
    return DetectorEngine(
        bands if bands is not None else build_bands(cfg),
        rf_params={k: cfg["rf"].get(k) for k in ("baseline", "fhss", "vtx", "carrier", "burst", "link", "sparse")},
        wifi_params=cfg["wifi"],
        rf_hold_s=float(eng.get("rf_hold_s", 8.0)),
        wifi_hold_s=float(eng.get("wifi_hold_s", 20.0)),
        rf_enabled=bool(cfg["rf"].get("enabled", True)),
        wifi_enabled=bool(cfg["wifi"].get("enabled", True)),
        weak_key_prefixes=eng.get("weak_key_prefixes"),
        persist=eng.get("persist"),
    )


class App:
    """Owns sources, engine, alerts; implements the dashboard controller API."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.bands = build_bands(cfg)
        self.rf_enabled = bool(cfg["rf"].get("enabled", True))
        self.wifi_enabled = bool(cfg["wifi"].get("enabled", True))
        self.engine = build_engine(cfg, self.bands)
        a = cfg.get("alerts", {})
        sinks: list[AlertSink] = [DesktopAlert(wav_path=a.get("wav_path", "/tmp/drone_alarm.wav"),
                                               sound=bool(a.get("sound", True)),
                                               repeat_s=float(a.get("repeat_s", 3.0)),
                                               players=a.get("players"))]
        g = cfg.get("gpio", {})
        if g.get("enabled", False):
            from alerts.gpio_alert import gpio_alert_from_config
            sinks.append(gpio_alert_from_config(g))
        self.alert = MultiSink(sinks)
        self.log_writer: Optional[BackgroundWriter] = None
        self.engine.sinks.append(self.alert)
        log = cfg.get("logging", {})
        if log.get("csv", True):
            from alerts.csv_logger import CSVDetectionLogger
            csv_log = CSVDetectionLogger(
                resolve_path(str(log.get("directory", "logs"))),
                max_days=log.get("max_days", 30), max_total_mb=log.get("max_total_mb", 256))
            self.log_writer = BackgroundWriter(lambda item: csv_log(*item), max_items=10_000, name="log")
            self.engine.listeners.append(lambda kind, ev: self.log_writer.put(
                (kind, replace(ev, details=dict(ev.details)))))
        self.recorder = build_recorder(cfg)
        self.recorder_input = BufferedLines(self.recorder) if self.recorder is not None else None
        # Wi-Fi counterpart of the sweep recorder (management frames -> pcap); it
        # starts and stops together with the raw sweep recording.
        self.wifi_recorder = None
        if self.wifi_enabled and cfg["wifi"].get("record_frames", True):
            from sources.wifi_recorder import WiFiFrameRecorder
            rec_dir = resolve_path(str(cfg["rf"].get("record_raw_dir", "recordings")))
            self.wifi_recorder = WiFiFrameRecorder(
                rec_dir, max_total_mb=float(cfg["wifi"].get("record_max_total_mb", 512)))
        self.profile_name = str(cfg.get("profile_name") or "")
        self._marks_lock = threading.Lock()
        self.log_dir = resolve_path(str(log.get("directory", "logs")))
        from core.downloads import RecordingDownloads
        self.downloads = RecordingDownloads(
            resolve_path(str(cfg["rf"].get("record_raw_dir", "recordings"))), self.log_dir,
            resolve_path("hunt"), recorder=self.recorder)
        from core.whitelist import Whitelist, WhitelistFilter
        wl = cfg.get("whitelist", {}) or {}
        self.whitelist_half_width = float(wl.get("rf_mask_half_width_mhz", 15.0))
        self.whitelist = Whitelist(resolve_path(str(wl.get("path", "config/whitelist.json")))) \
            if wl.get("enabled", True) else None
        if self.whitelist is not None:
            self.engine.filters.append(WhitelistFilter(self.whitelist))
        from core.health import HealthMonitor
        h = cfg.get("health", {}) or {}
        self.health_monitor = HealthMonitor(
            resolve_path(str(log.get("directory", "logs"))),
            stale_after_s=float(h.get("rf_stale_after_s", 10.0)),
            min_free_mb=float(h.get("min_free_mb", 500.0)),
            hot_c=float(h.get("cpu_hot_c", 80.0)),
            rf_hold_s=self.engine.rf_hold_s)

        self._lock = threading.Lock()
        self.rf_source: Optional[RFSource] = None
        self.wifi_sources: list[WiFiSource] = []
        self._threads: list[threading.Thread] = []
        self._faults: dict[str, str] = {}        # current sensor faults, by sensor
        self._halt = threading.Event()           # set while stopping: workers must not retry
        self._halt.set()
        self._src_lock = threading.Lock()        # guards replacing a source during a retry
        self._started_at = 0.0
        self._created = time.monotonic()
        self.retry_s = float((cfg.get("health", {}) or {}).get("sensor_retry_s", 5.0))

    # ------------------------------------------------------------------ #
    # Source construction (hardware modules are imported lazily)
    # ------------------------------------------------------------------ #
    def _make_rf(self) -> Optional[RFSource]:
        if not self.rf_enabled:
            return None
        from sources.hackrf_live import HackRFLive
        src = HackRFLive(self.bands, **hackrf_kwargs(self.cfg))
        src.recorder = self.recorder_input      # returns at once: a slow disk must not stop the sweeps
        return src

    def _make_wifi(self) -> list[WiFiSource]:
        if not self.wifi_enabled:
            return []
        w = self.cfg["wifi"]
        from sources.wifi_live import WiFiLive
        return [WiFiLive(interface=w.get("interface", "wlan0"), channels_24=w.get("channels_24"),
                         channels_5=w.get("channels_5"), dwell_s=float(w.get("dwell_s", 0.25)),
                         auto_monitor=bool(w.get("auto_monitor", True)),
                         quiet_warn_s=float(w.get("quiet_warn_s", 120.0)),
                         quiet_restart_s=float(w.get("quiet_restart_s", 600.0)))]

    # ------------------------------------------------------------------ #
    # Worker threads
    # ------------------------------------------------------------------ #
    # A sensor that fails is never given up on: the worker waits ``retry_s`` and
    # builds a fresh source (re-opening the HackRF / putting the adapter back in
    # monitor mode), for as long as the detector runs.  Nobody may be on site to
    # press START again.
    def _rf_loop(self, src: RFSource) -> None:
        while True:
            try:
                for frame in src.frames():
                    if src.stopped:
                        break
                    self.health_monitor.note_frame(frame.band.name)
                    self.engine.process_sweep(frame)
                    if "rf" in self._faults:
                        self._clear_fault("rf", "RF sensor")
                return
            except Exception as exc:  # noqa: BLE001
                if self._halt.is_set():
                    return
                self._set_fault("rf", f"RF sensor offline: {exc} - retrying every {self.retry_s:.0f} s")
            src.stop()
            if self._halt.wait(self.retry_s):
                return
            with self._src_lock:
                if self._halt.is_set():
                    return
                new = self._make_rf()
                if new is None:
                    return
                self.rf_source = src = new

    def _wifi_loop(self, src: WiFiSource) -> None:
        from sources.wifi_live import WiFiQuietRestart
        while True:
            delay = self.retry_s
            try:
                for ts, pkt in src.packets():
                    if src.stopped:
                        break
                    ev = self.engine.process_wifi(pkt, ts)
                    rec = self.wifi_recorder
                    if rec is not None and rec.recording:
                        rec.write(pkt, matched=ev is not None)
                return
            except WiFiQuietRestart as exc:      # silent air: re-open the adapter, not a fault
                if self._halt.is_set():
                    return
                print(f"[wifi] {exc}", flush=True)
                delay = 1.0
            except Exception as exc:  # noqa: BLE001
                if self._halt.is_set():
                    return
                self._set_fault("wifi", f"Wi-Fi sensor offline ({src.name}): {exc} - "
                                        f"retrying every {self.retry_s:.0f} s")
            src.stop()
            if self._halt.wait(delay):
                return
            with self._src_lock:
                if self._halt.is_set():
                    return
                fresh = self._make_wifi()
                if not fresh:
                    return
                self.wifi_sources = [fresh[0] if w is src else w for w in self.wifi_sources]
                src = fresh[0]

    def _set_fault(self, key: str, msg: str) -> None:
        """Record a sensor fault (shown on the dashboard until it recovers); print it once."""
        if self._faults.get(key) == msg:
            return
        self._faults[key] = msg
        print(f"\033[1;31m[error]\033[0m {datetime.now():%H:%M:%S} {msg}", flush=True)
        if os.environ.get("DRONE_DEBUG"):
            traceback.print_exc()

    def _clear_fault(self, key: str, what: str) -> None:
        if self._faults.pop(key, None) is not None:
            print(f"[app] {datetime.now():%H:%M:%S} {what} recovered", flush=True)

    @property
    def errors(self) -> list[str]:
        return list(self._faults.values())

    def dead_sensor_threads(self) -> list[str]:
        """Worker threads that died while the detector should be running.

        The retry loops above catch every ordinary failure, so this only happens
        after something unforeseen; ``main()`` then exits non-zero and systemd
        restarts the whole detector."""
        if not self.engine.running or self._halt.is_set():
            return []
        return [t.name for t in self._threads if not t.is_alive()]

    # ------------------------------------------------------------------ #
    # Controller API (used by dashboard + CLI)
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._lock:
            if self.engine.running:
                return
            self._faults.clear()
            self._halt.clear()
            self._started_at = time.monotonic()
            self.engine.rf_enabled = self.rf_enabled
            self.engine.wifi_enabled = self.wifi_enabled
            self.engine.start()
            self.rf_source = self._make_rf()
            self.wifi_sources = self._make_wifi()
            self._threads = []
            if self.rf_source:
                self._threads.append(threading.Thread(target=self._rf_loop, args=(self.rf_source,),
                                                      name="rf", daemon=True))
            for ws in self.wifi_sources:
                self._threads.append(threading.Thread(target=self._wifi_loop, args=(ws,),
                                                      name=ws.name, daemon=True))
            if self.rf_source:
                self.health_monitor.rf_started()
            for t in self._threads:
                t.start()
            print(f"[app] started "
                  f"(RF: {'HackRF' if self.rf_source else 'off'}, Wi-Fi: "
                  f"{', '.join(s.name for s in self.wifi_sources) or 'off'})", flush=True)

    def stop(self) -> None:
        with self._lock:
            if not self.engine.running:
                return
            with self._src_lock:
                self._halt.set()
                if self.rf_source:
                    self.rf_source.stop()
                for ws in self.wifi_sources:
                    ws.stop()
            for t in self._threads:
                t.join(timeout=5)
            self.health_monitor.rf_stopped()
            self.engine.stop()
            print("[app] stopped", flush=True)

    # ---- raw sweep recording (toggled from CLI/config now, dashboard in Module 4) ----
    def start_recording(self) -> Optional[str]:
        if self.wifi_recorder is not None:
            wpath = self.wifi_recorder.start()
            if wpath is not None:
                print(f"[record] Wi-Fi management frames -> {wpath}", flush=True)
        if self.recorder is None:
            return None
        path = self.recorder.start()
        print(f"[record] raw sweeps -> {path}", flush=True)
        return str(path)

    def stop_recording(self) -> None:
        if self.wifi_recorder is not None and self.wifi_recorder.recording:
            self.wifi_recorder.stop()
        if self.recorder is not None and self.recorder.recording:
            self.recorder_input.writer.drain()
            self.recorder.stop()
            print("[record] raw recording stopped", flush=True)

    def mark(self, label: Any) -> dict[str, Any]:
        """Operator time mark ("drone on", "50 m pass", "drone off") for scoring a field test.

        Written to ``logs/marks_YYYY-MM-DD.csv`` with the Pi's clock and - while a
        raw recording runs - the seconds since that recording file's first sweep,
        which is the time base ``scripts/score_field.py`` uses.  Also shown in the
        dashboard event log and the journal.
        """
        import csv
        text = " ".join(str(label or "").split())[:80] or "mark"
        now = time.time()
        rec_file, offset = "", ""
        if self.recorder is not None and self.recorder.recording:
            st = self.recorder.status()
            rec_file = st.get("file") or ""
            if st.get("first_line_epoch"):
                offset = round(now - float(st["first_line_epoch"]), 2)
        row = [datetime.fromtimestamp(now).isoformat(timespec="milliseconds"), f"{now:.3f}", text,
               self.engine.state, rec_file, offset]
        saved = True
        with self._marks_lock:
            try:
                os.makedirs(self.log_dir, exist_ok=True)
                path = os.path.join(self.log_dir, f"marks_{datetime.fromtimestamp(now):%Y-%m-%d}.csv")
                new = not os.path.exists(path) or os.path.getsize(path) == 0
                if not new and os.path.getsize(path) > 2 * 1024 * 1024:
                    raise OSError("marks file is full (2 MB)")
                with open(path, "a", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    if new:
                        w.writerow(["local_time", "epoch", "label", "state", "recording_file", "recording_offset_s"])
                    w.writerow(row)
            except OSError as exc:
                saved = False
                print(f"[mark] cannot save mark: {exc}", flush=True)
        where = f"rec +{offset} s" if offset != "" else "no recording"
        with self.engine._lock:
            self.engine.history.appendleft({"t": now, "event": "MARK", "source": "operator",
                                            "type": text, "freq": where, "details": {}})
        print(f"[mark] {text} ({where}; state {self.engine.state})", flush=True)
        return {"ok": saved, "label": text, "epoch": now, "recording_file": rec_file,
                "recording_offset_s": offset if offset != "" else None}

    def toggle_recording(self) -> Optional[bool]:
        """Dashboard RECORD button.  Returns the new state, or None if RF is disabled."""
        if self.recorder is None:
            return None
        if self.recorder.recording:
            self.stop_recording()
        else:
            self.start_recording()
        return self.recorder.recording

    def check_sensor_health(self) -> str:
        """Tell the engine which enabled sensors are alive (called every main-loop tick).

        RF is alive while its thread runs and a sweep arrived within
        ``health.rf_stale_after_s`` (an unplugged HackRF goes stale too);
        Wi-Fi is alive while at least one sniffer thread runs.
        """
        if not self.engine.running:
            return "ok"
        alive = {t.name for t in self._threads if t.is_alive()}
        rf_ok = None
        if self.rf_enabled:
            rf_ok = self.rf_source is not None and "rf" in alive and not self.health_monitor.rf_stale()
        wifi_ok = None
        if self.wifi_enabled:
            # Alive = the worker runs AND the adapter is actually sniffing (``ready``);
            # while a failed adapter is being retried the sensor is offline.  A short
            # grace period covers the switch to monitor mode at start-up.
            starting = time.monotonic() - self._started_at < 15.0
            wifi_ok = any(ws.name in alive and (starting or getattr(ws, "ready", True))
                          for ws in self.wifi_sources)
            if wifi_ok and not starting and "wifi" in self._faults:
                self._clear_fault("wifi", "Wi-Fi sensor")
        return self.engine.set_sensor_health(rf_ok=rf_ok, wifi_ok=wifi_ok)

    def recalibrate(self) -> bool:
        """Re-learn the RF noise floor (~calibration_seconds).  False if nothing is running."""
        if not self.engine.running or not self.engine.rf_enabled:
            return False
        self.engine.recalibrate()
        print("[app] RF baseline reset - recalibrating", flush=True)
        return True

    def health(self) -> dict[str, Any]:
        return self.health_monitor.snapshot()

    def spectrum(self) -> dict[str, Any]:
        """Latest RF picture per band for the dashboard's spectrum view."""
        if not self.rf_enabled or not self.engine.running:
            return {"bands": []}
        return {"bands": self.engine.rf.spectrum()}

    def alarm_policy(self) -> dict[str, Any]:
        """Which kinds of evidence sound the buzzer in the running profile."""
        weak = self.engine.weak_key_prefixes
        def lvl(key: str) -> str:
            return "amber" if key.startswith(weak) else "red"
        return {"profile": "site" if lvl("RF:FHSS:x") == "red" else "home", "name": self.profile_name,
                "hopper": lvl("RF:FHSS:x"), "analog_carrier": lvl("RF:CARRIER:x"),
                "wideband_video": lvl("RF:VTX:x"), "digital_link": lvl("RF:BURST:x"),
                "drone_wifi": lvl("WIFI:aa"),
                "wifi_probe": lvl("WIFI:PROBE:aa")}

    # ---- friendly-drone whitelist (dashboard /api/whitelist) ----
    def whitelist_entries(self) -> dict[str, Any]:
        if self.whitelist is None:
            return {"enabled": False}
        return {"enabled": True, "entries": self.whitelist.entries(), "error": self.whitelist.load_error}

    def whitelist_add(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """``{"key": <active detection key>}`` (one-click) or ``{"kind": ..., "value": ...}``."""
        from core.whitelist import Whitelist, WhitelistError
        if self.whitelist is None:
            return 409, {"ok": False, "error": "whitelist disabled in settings"}
        try:
            if payload.get("key"):
                with self.engine._lock:
                    ev = self.engine.active.get(str(payload["key"]))
                    sug = Whitelist.suggest(ev, self.whitelist_half_width) if ev is not None else None
                if ev is None:
                    return 404, {"ok": False, "error": "no active detection with that key"}
                if sug is None:
                    return 400, {"ok": False, "error": "this detection cannot be whitelisted "
                                 "(a frequency hopper looks the same as Bluetooth)"}
                kind, value = sug
            else:
                kind, value = str(payload.get("kind", "")), payload.get("value")
            entry, added = self.whitelist.add(kind, value)
        except WhitelistError as exc:
            return 400, {"ok": False, "error": str(exc)}
        except OSError as exc:
            return 500, {"ok": False, "error": f"cannot save whitelist: {exc}"}
        changed = self.engine.reclassify()
        print(f"[whitelist] {'added' if added else 'already had'} {kind}: {entry}", flush=True)
        return 200, {"ok": True, "kind": kind, "entry": entry, "added": added, "reclassified": changed}

    def whitelist_remove(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        from core.whitelist import WhitelistError
        if self.whitelist is None:
            return 409, {"ok": False, "error": "whitelist disabled in settings"}
        try:
            removed = self.whitelist.remove(str(payload.get("kind", "")), payload.get("value"))
        except WhitelistError as exc:
            return 400, {"ok": False, "error": str(exc)}
        except OSError as exc:
            return 500, {"ok": False, "error": f"cannot save whitelist: {exc}"}
        if not removed:
            return 404, {"ok": False, "error": "no such whitelist entry"}
        changed = self.engine.reclassify()
        print(f"[whitelist] removed {payload.get('kind')}: {payload.get('value')}", flush=True)
        return 200, {"ok": True, "removed": True, "reclassified": changed}

    def toggle_mute(self) -> bool:
        self.alert.set_muted(not self.alert.muted)
        return self.alert.muted

    def status(self) -> dict[str, Any]:
        snap = self.engine.snapshot()
        sensors = []
        for src in ([self.rf_source] if self.rf_source else []) + self.wifi_sources:
            try:
                sensors.append(src.status())
            except Exception:  # noqa: BLE001
                pass
        warnings = [f"{s['source']}: {s['error']}" for s in sensors if s.get("error")]
        warnings += [f"{s['source']}: {s['warning']}" for s in sensors if s.get("warning")]
        rec = self.recorder.status() if self.recorder is not None else None
        if rec and rec.get("error"):
            warnings.append(rec["error"])
        if self.wifi_recorder is not None:
            wrec = self.wifi_recorder.status()
            if rec is not None:
                rec["wifi_frames"] = wrec["frames"]
                rec["wifi_file"] = wrec["file"]
            if wrec.get("error"):
                warnings.append(wrec["error"])
        health = self.health()
        warnings += health["warnings"]
        if self.rf_enabled:
            warnings += self.engine.rf.calibration_warnings()
        if self.whitelist is not None:
            from core.whitelist import Whitelist
            if self.whitelist.load_error:
                warnings.append(self.whitelist.load_error)
            with self.engine._lock:
                for d in snap["detections"]:
                    ev = self.engine.active.get(d["key"])
                    d["whitelistable"] = bool(ev is not None and not self.engine.is_friendly(ev)
                                              and Whitelist.suggest(ev) is not None)
        snap["whitelist"] = self.whitelist_entries()
        snap["clock"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")     # the Pi's own clock
        snap["uptime_s"] = round(time.monotonic() - self._created, 0)
        snap["policy"] = self.alarm_policy()
        snap["sensors_enabled"] = {"rf": self.rf_enabled, "wifi": self.wifi_enabled}
        snap["downloads"] = self.downloads.summary()
        snap.update({"muted": self.alert.muted, "recording": rec, "health": health,
                     "errors": list(self.errors) + warnings, "sensors": sensors})
        return snap

    def shutdown(self) -> None:
        self.stop()
        self.stop_recording()
        if self.log_writer is not None:
            self.log_writer.drain()
        self.alert.close()


def status_line(app: App) -> str:
    s = app.status()
    rf = " ".join(f"{k}GHz:{v}" for k, v in s["rf_frames"].items()) or "off"
    cal = ""
    if s["state"].startswith("CALIB"):
        cal = " cal " + " ".join(f"{k}:{int(v * 100)}%" for k, v in s["calibration"].items())
    return (f"[{datetime.now():%H:%M:%S}] {s['state']:<20} | RF frames {rf} | Wi-Fi pkts {s['wifi_packets']}"
            f" | active {len(s['detections'])}{cal}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-Sensor (Wi-Fi + RF) Drone Detector - Phase 1")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    ap.add_argument("--overlay", action="append", default=[], metavar="YAML",
                    help="extra settings merged on top of --config, e.g. config/pi.yaml")
    ap.add_argument("--iface", help="monitor-mode capable Wi-Fi interface (needs root)")
    ap.add_argument("--port", type=int)
    ap.add_argument("--host")
    ap.add_argument("--no-rf", action="store_true", help="disable the RF (HackRF) sensor")
    ap.add_argument("--no-wifi", action="store_true", help="disable the Wi-Fi sensor")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--amp", action="store_true", help="turn the HackRF RF amp ON (+~11 dB; see README warning)")
    ap.add_argument("--hackrf-binary", help="path to hackrf_sweep (or tests/fake_hackrf_sweep.py)")
    ap.add_argument("--record-raw", metavar="DIR",
                    help="record raw hackrf_sweep output to DIR (rotated, size-capped; replay with scripts/replay_sweep.py)")
    ap.add_argument("--no-auto-monitor", action="store_true",
                    help="live Wi-Fi: require the interface to already be in monitor mode")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for path in args.overlay:
        cfg = deep_merge(cfg, load_config(path))
    if cfg.pop("mode", None) not in (None, "live"):
        print("[app] note: 'mode' is no longer used - the detector always uses the real sensors", flush=True)
    if args.iface:
        cfg["wifi"]["interface"] = args.iface
    if args.port:
        cfg["dashboard"]["port"] = args.port
    if args.host:
        cfg["dashboard"]["host"] = args.host
    if args.no_rf:
        cfg["rf"]["enabled"] = False
    if args.no_wifi:
        cfg["wifi"]["enabled"] = False
    if args.no_sound:
        cfg["alerts"]["sound"] = False
    if args.no_dashboard:
        cfg["dashboard"]["enabled"] = False
    if args.amp:
        cfg["rf"]["hackrf"]["amp"] = 1
    if args.hackrf_binary:
        cfg["rf"]["hackrf"]["binary"] = args.hackrf_binary
    if args.record_raw:
        cfg["rf"]["record_raw_dir"] = args.record_raw
        cfg["rf"]["record_raw_enabled"] = True
    if args.no_auto_monitor:
        cfg["wifi"]["auto_monitor"] = False

    app = App(cfg)
    if cfg["rf"].get("enabled", True):
        mismatch = receiver_mismatch(cfg)
        if mismatch:
            print(f"\033[1;33m[warning]\033[0m {mismatch}", flush=True)
        est = estimated_band_revisit_s(cfg)
        # +2 s: after the HackRF returns, a detector needs a moment to see the signal again.
        if est > 0 and app.engine.rf_hold_s <= est + 2.0:
            print(f"\033[1;33m[warning]\033[0m engine.rf_hold_s {app.engine.rf_hold_s:.1f} s is not at least 2 s longer than the "
                  f"estimated band revisit time {est:.1f} s (rf.sweeps_per_band "
                  f"{hackrf_kwargs(cfg)['sweeps_per_band']}): RF detections may flicker", flush=True)
    dash = None
    if cfg.get("dashboard", {}).get("enabled", True):
        from ui.web_dashboard import WebDashboard
        d = cfg["dashboard"]
        try:
            dash = WebDashboard(app, host=d.get("host", "127.0.0.1"), port=int(d.get("port", 8080)),
                                auth_token=d.get("auth_token"))
            dash.start()
            print(f"[app] dashboard: {dash.url}"
                  f"{' (controls need the access token)' if dash.auth.enabled else ''}", flush=True)
            if dash.exposed_without_auth:
                print(f"\033[1;33m[warning]\033[0m dashboard is listening on {dash.host} with NO access token: "
                      "anyone on this network can STOP the detector or mute the alarm. Set "
                      "dashboard.auth_token or the DRONE_DETECTOR_TOKEN environment variable.", flush=True)
        except OSError as exc:
            print(f"[app] dashboard disabled: cannot bind port {d.get('port')}: {exc}", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    exit_code = 0
    try:
        if cfg["rf"].get("record_raw_enabled", False):
            app.start_recording()
        if cfg.get("autostart", True):
            app.start()

        interval = float(cfg.get("status_interval_s", 5.0))
        next_status = time.time()
        while not stop.is_set():
            now = time.time()
            if app.engine.running:
                app.check_sensor_health()
                app.engine.tick(now)
                dead = app.dead_sensor_threads()
                if dead:
                    print(f"\033[1;31m[error]\033[0m sensor worker(s) died: {', '.join(dead)} - "
                          "exiting so the service manager restarts the detector", flush=True)
                    exit_code = 1
                    break
            if interval > 0 and now >= next_status:
                print(status_line(app), flush=True)
                next_status = now + interval
            stop.wait(0.25)
    finally:
        # Always reached (Ctrl+C, SIGTERM from systemd, or a crash): sensors stop and
        # every GPIO output - relay/buzzer included - is driven OFF before exit.
        print("\n[app] shutting down…", flush=True)
        app.shutdown()
        if dash:
            dash.stop()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
