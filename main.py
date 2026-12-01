#!/usr/bin/env python3
"""Dual-Sensor (Wi-Fi + RF) Drone Detector - Phase 1 entry point.

    python main.py                       # sim mode (default from settings.yaml)
    python main.py --mode hybrid         # live HackRF noise floor + simulated drones
    sudo .venv/bin/python main.py --mode live --iface wlan0mon
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from datetime import datetime
from typing import Any, Optional

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from alerts.desktop_alert import DesktopAlert  # noqa: E402
from core.detector_engine import DetectorEngine  # noqa: E402
from core.models import BandConfig  # noqa: E402
from sources.base import INJECT_KINDS, RFSource, WiFiSource  # noqa: E402


def load_config(path: str) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def build_bands(cfg: dict[str, Any]) -> list[BandConfig]:
    bw = float(cfg["rf"].get("hackrf", {}).get("bin_width_hz", 500_000))
    return [BandConfig(name=str(b["name"]), start_mhz=float(b["start_mhz"]), stop_mhz=float(b["stop_mhz"]),
                       bin_width_hz=bw, fhss=bool(b.get("fhss", True)), vtx=bool(b.get("vtx", False)))
            for b in cfg["rf"]["bands"] if b.get("enabled", True)]


class App:
    """Owns sources, engine, alerts; implements the dashboard controller API."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.mode: str = cfg.get("mode", "sim")
        self.bands = build_bands(cfg)
        self.rf_enabled = bool(cfg["rf"].get("enabled", True))
        self.wifi_enabled = bool(cfg["wifi"].get("enabled", True))
        eng = cfg.get("engine", {})
        self.engine = DetectorEngine(
            self.bands,
            rf_params={k: cfg["rf"].get(k) for k in ("baseline", "fhss", "vtx")},
            wifi_params=cfg["wifi"],
            rf_hold_s=float(eng.get("rf_hold_s", 5.0)),
            wifi_hold_s=float(eng.get("wifi_hold_s", 20.0)),
            rf_enabled=self.rf_enabled,
            wifi_enabled=self.wifi_enabled,
        )
        a = cfg.get("alerts", {})
        self.alert = DesktopAlert(wav_path=a.get("wav_path", "/tmp/drone_alarm.wav"),
                                  sound=bool(a.get("sound", True)), repeat_s=float(a.get("repeat_s", 3.0)),
                                  players=a.get("players"))
        self.engine.sinks.append(self.alert)
        log = cfg.get("logging", {})
        if log.get("csv", True):
            from alerts.csv_logger import CSVDetectionLogger
            d = log.get("directory", "logs")
            self.engine.listeners.append(CSVDetectionLogger(d if os.path.isabs(d) else os.path.join(ROOT, d)))

        self._lock = threading.Lock()
        self.rf_source: Optional[RFSource] = None
        self.wifi_sources: list[WiFiSource] = []
        self._threads: list[threading.Thread] = []
        self.errors: list[str] = []

    # ------------------------------------------------------------------ #
    # Source construction (live modules are imported lazily)
    # ------------------------------------------------------------------ #
    def _make_rf(self) -> Optional[RFSource]:
        if not self.rf_enabled:
            return None
        sim = self.cfg["rf"].get("simulator", {})
        hk = self.cfg["rf"].get("hackrf", {})
        if self.mode == "sim":
            from sources.rf_simulator import RFSimulator
            return RFSimulator(self.bands, sweep_rate_hz=float(sim.get("sweep_rate_hz", 10)),
                               noise_floor_dbm=float(sim.get("noise_floor_dbm", -98)),
                               noise_sigma_db=float(sim.get("noise_sigma_db", 2.5)), seed=sim.get("seed"))
        from sources.hackrf_live import HackRFLive
        live = HackRFLive(self.bands, **hk)
        if self.mode == "hybrid":
            from sources.rf_hybrid import HybridRFSource
            hy = self.cfg["rf"].get("hybrid", {})
            return HybridRFSource(live, seed=sim.get("seed"),
                                  sim_floor_dbm=float(sim.get("noise_floor_dbm", -98)),
                                  relative_power=bool(hy.get("relative_power", True)))
        return live

    def _make_wifi(self) -> list[WiFiSource]:
        if not self.wifi_enabled:
            return []
        w = self.cfg["wifi"]
        from sources.wifi_simulator import WiFiSimulator
        if self.mode == "sim" or (self.mode == "hybrid" and w.get("hybrid_source", "sim") == "sim"):
            return [WiFiSimulator(seed=self.cfg["rf"].get("simulator", {}).get("seed"))]
        from sources.wifi_live import WiFiLive
        live = WiFiLive(interface=w.get("interface", "wlan0"), channels_24=w.get("channels_24"),
                        channels_5=w.get("channels_5"), dwell_s=float(w.get("dwell_s", 0.25)),
                        auto_monitor=bool(w.get("auto_monitor", True)))
        if self.mode == "hybrid":
            return [live, WiFiSimulator(background=False)]  # live sniffer + injectable intruders
        return [live]

    # ------------------------------------------------------------------ #
    # Worker threads
    # ------------------------------------------------------------------ #
    def _rf_loop(self, src: RFSource) -> None:
        try:
            for frame in src.frames():
                if src.stopped:
                    break
                self.engine.process_sweep(frame)
        except Exception as exc:  # noqa: BLE001
            self._error(f"RF sensor offline: {exc}")
            # Don't sit in CALIBRATING forever - carry on with Wi-Fi only.
            self.engine.rf_enabled = False

    def _wifi_loop(self, src: WiFiSource) -> None:
        try:
            for ts, pkt in src.packets():
                if src.stopped:
                    break
                self.engine.process_wifi(pkt, ts)
        except Exception as exc:  # noqa: BLE001
            self._error(f"Wi-Fi sensor offline ({src.name}): {exc}")
            if not any(t.is_alive() for t in self._threads
                       if t.name != "rf" and t is not threading.current_thread()):
                self.engine.wifi_enabled = False

    def _error(self, msg: str) -> None:
        self.errors.append(f"{datetime.now():%H:%M:%S} {msg}")
        self.errors = self.errors[-10:]
        print(f"\033[1;31m[error]\033[0m {msg}", flush=True)
        if os.environ.get("DRONE_DEBUG"):
            traceback.print_exc()

    # ------------------------------------------------------------------ #
    # Controller API (used by dashboard + CLI)
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._lock:
            if self.engine.running:
                return
            self.errors.clear()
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
            for t in self._threads:
                t.start()
            print(f"[app] started in {self.mode.upper()} mode "
                  f"(RF: {'on' if self.rf_source else 'off'}, Wi-Fi sources: "
                  f"{', '.join(s.name for s in self.wifi_sources) or 'off'})", flush=True)

    def stop(self) -> None:
        with self._lock:
            if not self.engine.running:
                return
            if self.rf_source:
                self.rf_source.stop()
            for ws in self.wifi_sources:
                ws.stop()
            for t in self._threads:
                t.join(timeout=5)
            self.engine.stop()
            print("[app] stopped", flush=True)

    def toggle_mute(self) -> bool:
        self.alert.set_muted(not self.alert.muted)
        return self.alert.muted

    @property
    def injectable(self) -> bool:
        return self.mode in ("sim", "hybrid")

    def inject(self, kind: str) -> bool:
        if not self.injectable or kind not in INJECT_KINDS or not self.engine.running:
            return False
        ok = False
        srcs: list = ([self.rf_source] if self.rf_source else []) + self.wifi_sources
        for s in srcs:
            if s.supports_injection():
                ok = s.inject(kind) or ok
        if ok:
            print(f"[sim] injected {kind}", flush=True)
        return ok

    def status(self) -> dict[str, Any]:
        snap = self.engine.snapshot()
        sensors = []
        for src in ([self.rf_source] if self.rf_source else []) + self.wifi_sources:
            try:
                sensors.append(src.status())
            except Exception:  # noqa: BLE001
                pass
        warnings = [f"{s['source']}: {s['error']}" for s in sensors if s.get("error")]
        snap.update({"mode": self.mode, "muted": self.alert.muted, "injectable": self.injectable,
                     "errors": list(self.errors) + warnings, "sensors": sensors})
        return snap

    def shutdown(self) -> None:
        self.stop()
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
    ap.add_argument("--mode", choices=["sim", "hybrid", "live"])
    ap.add_argument("--iface", help="monitor-mode Wi-Fi interface (live / hybrid-live Wi-Fi)")
    ap.add_argument("--hybrid-wifi", choices=["sim", "live"], help="Wi-Fi source in hybrid mode")
    ap.add_argument("--port", type=int)
    ap.add_argument("--host")
    ap.add_argument("--no-rf", action="store_true", help="disable the RF (HackRF) sensor")
    ap.add_argument("--no-wifi", action="store_true", help="disable the Wi-Fi sensor")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--seed", type=int, help="simulator RNG seed")
    ap.add_argument("--amp", action="store_true", help="turn the HackRF RF amp ON (+~11 dB; see README warning)")
    ap.add_argument("--hackrf-binary", help="path to hackrf_sweep (or tests/fake_hackrf_sweep.py)")
    ap.add_argument("--no-auto-monitor", action="store_true",
                    help="live Wi-Fi: require the interface to already be in monitor mode")
    ap.add_argument("--inject", action="append", default=[], metavar="KIND[@SECONDS]",
                    help=f"sim/hybrid: schedule an injection, e.g. fhss@12 ({', '.join(INJECT_KINDS)})")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mode:
        cfg["mode"] = args.mode
    if args.iface:
        cfg["wifi"]["interface"] = args.iface
    if args.hybrid_wifi:
        cfg["wifi"]["hybrid_source"] = args.hybrid_wifi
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
    if args.seed is not None:
        cfg["rf"].setdefault("simulator", {})["seed"] = args.seed
    if args.amp:
        cfg["rf"]["hackrf"]["amp"] = 1
    if args.hackrf_binary:
        cfg["rf"]["hackrf"]["binary"] = args.hackrf_binary
    if args.no_auto_monitor:
        cfg["wifi"]["auto_monitor"] = False

    app = App(cfg)
    dash = None
    if cfg.get("dashboard", {}).get("enabled", True):
        from ui.web_dashboard import WebDashboard
        d = cfg["dashboard"]
        try:
            dash = WebDashboard(app, host=d.get("host", "127.0.0.1"), port=int(d.get("port", 8080)))
            dash.start()
            print(f"[app] dashboard: {dash.url}", flush=True)
        except OSError as exc:
            print(f"[app] dashboard disabled: cannot bind port {d.get('port')}: {exc}", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    if cfg.get("autostart", True):
        app.start()

    pending = []
    for spec in args.inject:
        kind, _, at = spec.partition("@")
        pending.append((time.time() + float(at or 0), kind))

    interval = float(cfg.get("status_interval_s", 5.0))
    next_status = time.time()
    while not stop.is_set():
        now = time.time()
        if app.engine.running:
            app.engine.tick(now)
        for item in [p for p in pending if p[0] <= now]:
            pending.remove(item)
            if not app.inject(item[1]):
                print(f"[sim] could not inject {item[1]!r} (mode={app.mode}, running={app.engine.running})")
        if interval > 0 and now >= next_status:
            print(status_line(app), flush=True)
            next_status = now + interval
        stop.wait(0.25)

    print("\n[app] shutting down…", flush=True)
    app.shutdown()
    if dash:
        dash.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
