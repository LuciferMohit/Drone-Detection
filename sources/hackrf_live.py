"""Live HackRF One source: runs ``hackrf_sweep`` as a subprocess.

Two sweep modes (``rf.sweep_mode``):

* ``cycle`` (default, the original design): ``hackrf_sweep -f <band> -N
  <sweeps_per_band>`` for each enabled band in turn, forever.  Every band switch
  closes and re-opens the HackRF (~0.7 s dead time) and a band is only watched
  while it is the current one (2.4 GHz ~16 % of the time on 20 Dec 2026).
* ``combined``: ONE ``hackrf_sweep`` with a ``-f`` per band (hackrf_sweep accepts up
  to 10 ranges) that never stops.  Every band is visited in every sweep (~50-60 ms
  for 2.4 + 5.1 + 5.8 GHz), with no re-open gaps; each output line is routed to
  its band by frequency.  Fewer sweeps per second land on each band than during a
  cycle-mode dwell, but none of the time is blind.

Raw IQ never enters Python - only the power bins.

Integrate mode (``rf.hackrf.fft_bin_hz``, e.g. 2470; see sources/hackrf_bin.py):
``hackrf_sweep`` runs with a long FFT and binary output, and the fine bins are
summed back onto the 500 kHz grid.  Each look then uses the whole 410 us block the
HackRF delivers instead of its last 2.2 us.  Detection thresholds must match the
mode - use config/integrate.yaml, which sets both.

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

import io
import math
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Iterator, Optional

from core.models import BandConfig, SweepFrame
from sources.base import RFSource
from sources.hackrf_bin import BandFolder, RecordReader, csv_stamp, fft_size_for, fold_aligned, folded_csv_line
from sources.hackrf_csv import SweepParser


class HackRFNotInstalled(RuntimeError):
    pass


DEFAULT_SWEEPS_PER_BAND = 60
SWEEP_MODES = ("cycle", "combined")
TUNE_STEP_MHZ = 20.0


def band_for_hz(bands: list[BandConfig], hz_low: float) -> Optional[BandConfig]:
    """The band a ``hackrf_sweep`` line belongs to (it rounds each range's top edge
    up to a whole 20 MHz tuning step)."""
    mhz = hz_low / 1e6
    for b in bands:
        top = b.start_mhz + math.ceil((b.stop_mhz - b.start_mhz) / TUNE_STEP_MHZ) * TUNE_STEP_MHZ
        if math.floor(b.start_mhz) <= mhz < top:
            return b
    return None


class HackRFLive(RFSource):
    name = "hackrf"

    def __init__(self, bands: list[BandConfig], binary: str = "hackrf_sweep",
                 bin_width_hz: float = 500_000, lna_gain: int = 32, vga_gain: int = 32,
                 amp: int = 0, sweeps_per_band: int = DEFAULT_SWEEPS_PER_BAND,
                 serial: Optional[str] = None, bias_tee: bool = False, retry_s: float = 2.0,
                 extra_args: Optional[list[str]] = None, sweeps_per_burst: Optional[int] = None,
                 stall_s: float = 6.0, sweep_mode: str = "cycle",
                 fft_bin_hz: Optional[float] = None, start_grace_s: Optional[float] = None,
                 **_ignored):
        super().__init__()
        # Integrate mode: FFT bin width handed to hackrf_sweep (-w) instead of
        # bin_width_hz; the fine bins are folded onto the bin_width_hz grid here.
        self.fft_bin_hz = int(fft_bin_hz) if fft_bin_hz else None
        self.fft_size = fft_size_for(self.fft_bin_hz) if self.fft_bin_hz else None
        self._folders = {b.name: BandFolder(b) for b in bands} if self.fft_bin_hz else {}
        self.records_in = 0
        self.sweep_mode = str(sweep_mode or "cycle").lower()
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
        # hackrf_sweep plans its FFT (FFTW "measure") before it opens the HackRF and
        # prints nothing meanwhile.  For the 8100-point FFT of integrate mode that takes
        # 0.3 s on a laptop but can take minutes on a Raspberry Pi (no cycle counter),
        # so the watchdog waits this long for the FIRST data of a newly started process.
        self.start_grace_s = float(start_grace_s if start_grace_s is not None
                                   else (300.0 if self.fft_bin_hz else 0.0))
        self._got_data = False
        self._started = time.monotonic()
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
        if self.sweep_mode not in SWEEP_MODES:
            raise ValueError(f"rf.sweep_mode must be one of {SWEEP_MODES} (got {self.sweep_mode!r})")
        if self.sweep_mode == "combined" and not 1 <= len(self.bands) <= 10:
            raise ValueError("rf.sweep_mode combined needs 1-10 enabled bands (hackrf_sweep limit)")
        if self.sweeps_per_band < 1:
            # -N 0 means "sweep forever" to hackrf_sweep: the other bands would never be scanned.
            raise ValueError(f"rf.sweeps_per_band must be >= 1 (got {self.sweeps_per_band})")

    def resolve_binary(self) -> str:
        path = shutil.which(self.binary)
        if not path:
            raise HackRFNotInstalled(
                f"'{self.binary}' not found. Install it with:  sudo pacman -S hackrf")
        return path

    @staticmethod
    def _range(band: BandConfig) -> list[str]:
        return ["-f", f"{int(math.floor(band.start_mhz))}:{int(math.ceil(band.stop_mhz))}"]

    def command(self, band: Optional[BandConfig] = None) -> list[str]:
        """Cycle mode: one band, ``-N sweeps_per_band``.  ``band=None`` (combined
        mode): every band's range in one process, no ``-N`` (sweep until stopped)."""
        if band is None:
            cmd = [self.binary] + [a for b in self.bands for a in self._range(b)]
        else:
            cmd = [self.binary] + self._range(band)
        cmd += ["-w", str(self.fft_bin_hz or self.bin_width_hz), "-l", str(self.lna_gain),
                "-g", str(self.vga_gain), "-a", str(self.amp)]
        if self.fft_bin_hz:
            cmd += ["-B"]                    # binary records: text cannot keep up with 8100-point FFTs
        if band is not None:
            cmd += ["-N", str(self.sweeps_per_band)]
        if self.serial:
            cmd += ["-d", str(self.serial)]
        if self.bias_tee:
            cmd += ["-p", "1"]
        cmd += self.extra_args
        # Line-buffer stdout so sweeps stream in as they complete.
        if not self.fft_bin_hz and shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL"] + cmd
        return cmd

    # ------------------------------------------------------------------ #
    def _drain_stderr(self, stream) -> None:
        for line in iter(stream.readline, ""):
            line = line.strip()
            if line:
                self._stderr.append(line)

    def _run_burst(self, band: Optional[BandConfig]) -> Iterator[SweepFrame]:
        """Run one ``hackrf_sweep`` process: one band (cycle mode) or, with
        ``band=None``, all bands until stopped (combined mode)."""
        if band is not None:
            single = self._parsers[band.name]
            single.flush()  # discard any partial sweep from an earlier burst
            route = lambda line: single  # noqa: E731
        else:
            for ps in self._parsers.values():
                ps.flush()

            def route(line: str) -> Optional[SweepParser]:
                parts = line.split(",", 3)
                try:
                    b = band_for_hz(self.bands, float(parts[2]))
                except (IndexError, ValueError):
                    return None
                return self._parsers[b.name] if b is not None else None
        with self._proc_lock:
            if self.stopped:
                return
            # Own session: a terminal Ctrl+C (SIGINT to the foreground process group)
            # must not kill hackrf_sweep behind our back - stop() terminates it cleanly.
            self._proc = subprocess.Popen(self.command(band), stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, bufsize=1,
                                          start_new_session=True)
            proc = self._proc
            self._last_line = self._started = time.monotonic()
            self._stalled = False
            self._got_data = False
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
                parser = route(line)
                if parser is None:
                    continue
                frame = parser.feed(line)
                if frame is not None:
                    produced += 1
                    yield frame
            if not self.stopped:
                for parser in ([single] if band is not None else list(self._parsers.values())):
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

    def _run_binary(self, band: Optional[BandConfig]) -> Iterator[SweepFrame]:
        """Integrate mode: like ``_run_burst`` but reads ``hackrf_sweep -B`` records."""
        bands = [band] if band is not None else list(self.bands)
        folders = [self._folders[b.name] for b in bands]
        for fo in folders:
            fo.flush()                       # discard any partial sweep from an earlier run
        reader = RecordReader()
        route: dict[int, Optional[BandConfig]] = {}
        with self._proc_lock:
            if self.stopped:
                return
            self._proc = subprocess.Popen(self.command(band), stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, bufsize=0, start_new_session=True)
            proc = self._proc
            self._last_line = self._started = time.monotonic()
            self._stalled = False
            self._got_data = False
        err = io.TextIOWrapper(proc.stderr, errors="replace")
        t_err = threading.Thread(target=self._drain_stderr, args=(err,), daemon=True)
        t_err.start()
        produced = 0
        try:
            assert proc.stdout is not None
            while not self.stopped:
                chunk = proc.stdout.read(1 << 17)
                if not chunk:
                    break
                self._last_line = time.monotonic()
                if not self._got_data:
                    self._got_data = True
                    wait = self._last_line - self._started
                    if wait > self.stall_s > 0:
                        print(f"[hackrf] first data after {wait:.0f} s (hackrf_sweep was preparing its FFT)", flush=True)
                now = time.time()            # binary records carry no timestamp
                rec = self.recorder
                stamp = csv_stamp(now) if rec is not None else None
                for lows, highs, vals in reader.feed(chunk):
                    # One numpy call folds every record of the chunk (they all start on a
                    # grid edge when the bands start on whole MHz, which -f requires).
                    db = fold_aligned(vals, int(highs[0] - lows[0]), self.bin_width_hz)
                    for i in range(lows.size):
                        lo = int(lows[i])
                        b = route.get(lo, False)
                        if b is False:
                            b = route[lo] = band_for_hz(bands, lo)
                        if b is None:
                            continue
                        fo = self._folders[b.name]
                        grid = fo.grid_aligned(lo, db.shape[1])
                        folded = (grid, db[i]) if grid is not None else fo.fold(lo, int(highs[i]), vals[i])
                        if rec is not None:
                            rec.write_line(folded_csv_line(now, lo, folded[0], folded[1], b, self.fft_size, stamp))
                        frame = fo.feed(lo, int(highs[i]), vals[i], now, folded)
                        if frame is not None:
                            produced += 1
                            yield frame
            self.records_in += reader.records
            if not self.stopped:
                for fo in folders:
                    frame = fo.flush()
                    if frame is not None:
                        produced += 1
                        yield frame
        finally:
            self._terminate(proc)
            t_err.join(timeout=1)
        if self._stalled and not self.stopped:
            raise RuntimeError(f"hackrf_sweep stopped delivering data for {self.stall_s:.0f} s - restarted it")
        if produced == 0 and not self.stopped:
            tail = " | ".join(list(self._stderr)[-3:]) or f"exit code {proc.returncode}"
            raise RuntimeError(f"hackrf_sweep produced no data in integrate mode, -w {self.fft_bin_hz} -B ({tail})")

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
                limit = self.stall_s if self._got_data else max(self.stall_s, self.start_grace_s)
                if (proc is not None and proc.poll() is None and not self._stalled
                        and time.monotonic() - self._last_line > limit):
                    self._stalled = True
                    self.stalls += 1
                    self._terminate(proc)

    def frames(self) -> Iterator[SweepFrame]:
        self.resolve_binary()  # fail fast with an install hint
        if self.stall_s > 0 and self._watchdog is None:
            self._watchdog = threading.Thread(target=self._watch, name="hackrf-watchdog", daemon=True)
            self._watchdog.start()
        reported = None
        plan: list[Optional[BandConfig]] = [None] if self.sweep_mode == "combined" else list(self.bands)
        while not self.stopped:
            for band in plan:
                if self.stopped:
                    return
                try:
                    for frame in (self._run_binary(band) if self.fft_bin_hz else self._run_burst(band)):
                        self.frames_out[frame.band.name] += 1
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
        return {"source": self.name, "mode": self.sweep_mode, "fft_size": self.fft_size or 44,
                "bursts": self.bursts, "frames": dict(self.frames_out),
                "error": self.last_error, "stalls": self.stalls, "amp": self.amp, "lna": self.lna_gain, "vga": self.vga_gain}
