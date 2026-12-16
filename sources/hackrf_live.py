"""Live HackRF One source: runs ``hackrf_sweep`` as a subprocess, one band at a time.

Band time-slicing (per spec): never pass several ``-f`` ranges to one process.
Instead run ``hackrf_sweep -f <band> -N <sweeps_per_band>`` for each enabled
band in turn, forever.  Raw IQ never enters Python - only the CSV power bins.

``sweeps_per_band`` (config ``rf.sweeps_per_band``, default 60) sets how long the
HackRF dwells on a band: every band switch closes and re-opens the USB device,
which costs dead time, so longer dwells waste less air time.  ``stop()`` never
waits for the ``N`` sweeps to finish: it terminates the running process at once.

Failure handling:
* ``hackrf_sweep`` missing      -> fatal, clear install hint (``sudo pacman -S hackrf``)
* ``hackrf_sweep`` hangs        -> it sometimes stops delivering data without exiting
                                   (seen on the Pi: alive for 20 min, no output).  A
                                   watchdog kills it after ``stall_s`` seconds of
                                   silence and the band cycle starts again.
* HackRF unplugged / busy       -> keep retrying every ``retry_s`` seconds and
                                   expose the error via ``status()`` so the
                                   dashboard shows it; resumes automatically
                                   when the device is plugged back in.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Iterator, Optional

from core.models import BandConfig, SweepFrame
from sources.base import RFSource
from sources.hackrf_csv import SweepParser


class HackRFNotInstalled(RuntimeError):
    pass


DEFAULT_SWEEPS_PER_BAND = 60


class HackRFLive(RFSource):
    name = "hackrf"

    def __init__(self, bands: list[BandConfig], binary: str = "hackrf_sweep",
                 bin_width_hz: float = 500_000, lna_gain: int = 32, vga_gain: int = 32,
                 amp: int = 0, sweeps_per_band: int = DEFAULT_SWEEPS_PER_BAND,
                 serial: Optional[str] = None, bias_tee: bool = False, retry_s: float = 2.0,
                 extra_args: Optional[list[str]] = None, sweeps_per_burst: Optional[int] = None,
                 stall_s: float = 6.0, **_ignored):
        super().__init__()
        self.bands = bands
        self.binary = binary
        self.bin_width_hz = int(bin_width_hz)
        self.lna_gain = int(lna_gain)
        self.vga_gain = int(vga_gain)
        self.amp = 1 if amp else 0
        # ``sweeps_per_burst`` is the old name (rf.hackrf.sweeps_per_burst); still accepted.
        self.sweeps_per_band = int(sweeps_per_band if sweeps_per_burst is None else sweeps_per_burst)
        self.serial = serial
        self.bias_tee = bool(bias_tee)
        self.retry_s = retry_s
        self.extra_args = list(extra_args or [])
        self._parsers = {b.name: SweepParser(b) for b in bands}
        # Optional flight recorder (sources/raw_recorder.py): every stdout line is
        # copied to it unchanged.  Duck-typed: anything with write_line(str).
        self.recorder = None
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        self._stderr: deque[str] = deque(maxlen=30)
        self.last_error: Optional[str] = None
        self.stall_s = float(stall_s or 0)        # 0 = no watchdog
        self.stalls = 0
        self._last_line = time.monotonic()
        self._stalled = False
        self._watchdog: Optional[threading.Thread] = None
        self.bursts = 0
        self.frames_out = {b.name: 0 for b in bands}
        self._validate()

    # ------------------------------------------------------------------ #
    def _validate(self) -> None:
        if self.lna_gain not in range(0, 41, 8):
            raise ValueError(f"hackrf lna_gain must be 0-40 in steps of 8 (got {self.lna_gain})")
        if self.vga_gain not in range(0, 63, 2):
            raise ValueError(f"hackrf vga_gain must be 0-62 in steps of 2 (got {self.vga_gain})")
        if self.sweeps_per_band < 1:
            # -N 0 means "sweep forever" to hackrf_sweep: the other bands would never be scanned.
            raise ValueError(f"rf.sweeps_per_band must be >= 1 (got {self.sweeps_per_band})")

    def resolve_binary(self) -> str:
        path = shutil.which(self.binary)
        if not path:
            raise HackRFNotInstalled(
                f"'{self.binary}' not found. Install it with:  sudo pacman -S hackrf")
        return path

    def command(self, band: BandConfig) -> list[str]:
        lo = int(math.floor(band.start_mhz))
        hi = int(math.ceil(band.stop_mhz))
        cmd = [self.binary, "-f", f"{lo}:{hi}", "-w", str(self.bin_width_hz),
               "-l", str(self.lna_gain), "-g", str(self.vga_gain), "-a", str(self.amp),
               "-N", str(self.sweeps_per_band)]
        if self.serial:
            cmd += ["-d", str(self.serial)]
        if self.bias_tee:
            cmd += ["-p", "1"]
        cmd += self.extra_args
        # Line-buffer stdout so sweeps stream in as they complete.
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL"] + cmd
        return cmd

    # ------------------------------------------------------------------ #
    def _drain_stderr(self, stream) -> None:
        for line in iter(stream.readline, ""):
            line = line.strip()
            if line:
                self._stderr.append(line)

    def _run_burst(self, band: BandConfig) -> Iterator[SweepFrame]:
        parser = self._parsers[band.name]
        parser.flush()  # discard any partial sweep from an earlier burst
        with self._proc_lock:
            if self.stopped:
                return
            # Own session: a terminal Ctrl+C (SIGINT to the foreground process group)
            # must not kill hackrf_sweep behind our back - stop() terminates it cleanly.
            self._proc = subprocess.Popen(self.command(band), stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, bufsize=1,
                                          start_new_session=True)
            proc = self._proc
            self._last_line = time.monotonic()
            self._stalled = False
        t_err = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
        t_err.start()
        produced = 0
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._last_line = time.monotonic()
                if self.stopped:
                    break
                rec = self.recorder
                if rec is not None:
                    rec.write_line(line)
                frame = parser.feed(line)
                if frame is not None:
                    produced += 1
                    yield frame
            if not self.stopped:
                frame = parser.flush()
                if frame is not None:
                    produced += 1
                    yield frame
        finally:
            self._terminate(proc)
            t_err.join(timeout=1)
        rc = proc.returncode
        if self._stalled and not self.stopped:
            raise RuntimeError(f"hackrf_sweep stopped delivering data for {self.stall_s:.0f} s - restarted it")
        if produced == 0 and not self.stopped:
            tail = " | ".join(list(self._stderr)[-3:]) or f"exit code {rc}"
            raise RuntimeError(f"hackrf_sweep produced no data ({tail})")

    def _terminate(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def _watch(self) -> None:
        """Kill a ``hackrf_sweep`` that is alive but silent for ``stall_s`` seconds."""
        while not self._stop.wait(1.0):
            with self._proc_lock:
                proc = self._proc
                if (proc is not None and proc.poll() is None and not self._stalled
                        and time.monotonic() - self._last_line > self.stall_s):
                    self._stalled = True
                    self.stalls += 1
                    self._terminate(proc)

    def frames(self) -> Iterator[SweepFrame]:
        self.resolve_binary()  # fail fast with an install hint
        if self.stall_s > 0 and self._watchdog is None:
            self._watchdog = threading.Thread(target=self._watch, name="hackrf-watchdog", daemon=True)
            self._watchdog.start()
        reported = None
        while not self.stopped:
            for band in self.bands:
                if self.stopped:
                    return
                try:
                    for frame in self._run_burst(band):
                        self.frames_out[band.name] += 1
                        yield frame
                    self.bursts += 1
                    if self.last_error:
                        print(f"[hackrf] recovered: sweeping again", flush=True)
                    self.last_error = None
                    reported = None
                except HackRFNotInstalled:
                    raise
                except Exception as exc:  # noqa: BLE001 - unplugged, busy, permission...
                    self.last_error = self._explain(str(exc))
                    if self.last_error != reported:
                        print(f"[hackrf] {self.last_error} - retrying every {self.retry_s:.0f}s", flush=True)
                        reported = self.last_error
                    self._stop.wait(self.retry_s)
                    break  # restart the band cycle after a failure

    @staticmethod
    def _explain(msg: str) -> str:
        m = msg.lower()
        if "not_found" in m or "not found" in m or "no hackrf" in m:
            return "HackRF not detected (is it plugged in? check `hackrf_info`)"
        if "busy" in m or "access" in m or "permission" in m:
            return "HackRF busy or no permission (close other SDR apps; check `hackrf_info`)"
        return msg

    def stop(self) -> None:
        super().stop()
        with self._proc_lock:
            if self._proc is not None:
                self._terminate(self._proc)

    def status(self) -> dict:
        return {"source": self.name, "bursts": self.bursts, "frames": dict(self.frames_out),
                "error": self.last_error, "stalls": self.stalls, "amp": self.amp, "lna": self.lna_gain, "vga": self.vga_gain}
