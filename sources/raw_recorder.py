"""Raw ``hackrf_sweep`` flight recorder.

Copies every CSV line ``hackrf_sweep`` prints, unchanged, into
``raw_sweep_YYYYMMDD_HHMMSS.csv.gz`` (or ``.csv``) files so field sessions can be
replayed offline with ``scripts/replay_sweep.py`` and used to tune / test the
classifiers against real drones.

Safety for a Raspberry Pi SD card:

* a file is closed and a new one started once it reaches ``max_file_mb`` or, if set,
  ``max_file_min`` minutes (short files make "the last 30 minutes" a small download);
* whenever the directory's ``raw_sweep_*`` files exceed ``max_total_mb`` the
  oldest *closed* files are deleted (checked every few MB and on every
  rotation), so the recorder can never fill the card;
* gzip output is sync-flushed every ``flush_s`` seconds, so after a power cut
  everything up to the last flush is still readable.

Thread-safe: the HackRF reader thread calls ``write_line`` while the dashboard
may call ``start``/``stop`` at any time.  Nothing here touches hardware.
"""

from __future__ import annotations

import gzip
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Optional

PREFIX = "raw_sweep_"
MB = 1024 * 1024


def _owner() -> Optional[tuple[int, int]]:
    """The desktop user when running under sudo, so files are not owned by root."""
    for var in ("SUDO_UID", "PKEXEC_UID"):
        if os.environ.get(var):
            uid = int(os.environ[var])
            return uid, int(os.environ.get("SUDO_GID", uid))
    return None


def raw_files(directory: str | os.PathLike) -> list[Path]:
    """Recorder files in ``directory``, oldest first (names sort by start time)."""
    d = Path(directory)
    if not d.is_dir():
        return []
    files = [p for p in d.iterdir() if p.is_file() and p.name.startswith(PREFIX)
             and (p.name.endswith(".csv") or p.name.endswith(".csv.gz"))]
    return sorted(files, key=lambda p: (p.name, p.stat().st_mtime))


class RawSweepRecorder:
    def __init__(self, directory: str | os.PathLike, max_file_mb: float = 50.0,
                 max_total_mb: float = 1024.0, gzip_output: bool = True,
                 flush_s: float = 2.0, check_every_mb: float = 1.0,
                 max_file_min: float = 0.0):
        if max_file_mb <= 0 or max_total_mb <= 0:
            raise ValueError("record_max_file_mb and record_max_total_mb must be > 0")
        if max_file_mb > max_total_mb:
            raise ValueError("record_max_file_mb cannot be larger than record_max_total_mb")
        self.directory = Path(directory)
        self.max_file_bytes = int(max_file_mb * MB)
        self.max_total_bytes = int(max_total_mb * MB)
        self.max_file_s = float(max_file_min) * 60.0        # 0 = by size only
        self.gzip_output = gzip_output
        self.flush_s = flush_s
        self.check_every_bytes = max(1, int(check_every_mb * MB))
        self._lock = threading.Lock()
        self._raw: Optional[IO[bytes]] = None      # the file on disk
        self._out: Optional[IO[bytes]] = None      # what we write to (gzip wrapper or raw)
        self.current: Optional[Path] = None
        self._since_check = 0
        self._last_flush = 0.0
        self._opened = 0.0
        self.lines = 0
        self.first_line_epoch: Optional[float] = None   # wall clock of the current file's first line
        self.files_written = 0
        self.files_deleted = 0
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ #
    @property
    def recording(self) -> bool:
        return self._out is not None

    def start(self) -> Path:
        """Begin recording (no-op if already recording).  Returns the current file."""
        with self._lock:
            if self._out is None:
                self._open_new()
            assert self.current is not None
            return self.current

    def stop(self) -> None:
        with self._lock:
            self._close()

    def rotate(self) -> None:
        """Close the running file and go on in a new one, so the closed one is complete
        and can be downloaded.  Nothing is lost: ``write_line`` waits on the same lock."""
        with self._lock:
            if self._out is None or self.first_line_epoch is None:      # off, or still empty
                return
            self._close()
            try:
                self._open_new()
            except OSError as exc:
                self.last_error = f"raw recording stopped: {exc}"
                print(f"[record] {self.last_error}", flush=True)
                self._close()

    def write_line(self, line: str) -> None:
        """Record one ``hackrf_sweep`` stdout line.  Never raises (recording must
        not take detection down); errors are reported via ``status()``."""
        if self._out is None:
            return
        data = (line.rstrip("\r\n") + "\n").encode()
        with self._lock:
            if self._out is None:
                return
            try:
                self._out.write(data)
                if self.first_line_epoch is None:
                    self.first_line_epoch = time.time()
                self.lines += 1
                self._since_check += len(data)
                now = time.monotonic()
                if now - self._last_flush >= self.flush_s:
                    self._out.flush()
                    self._last_flush = now
                if self._file_size() >= self.max_file_bytes or 0 < self.max_file_s <= now - self._opened:
                    self._close()
                    self._open_new()
                elif self._since_check >= self.check_every_bytes:
                    self._since_check = 0
                    self._prune()
            except OSError as exc:
                self.last_error = f"raw recording stopped: {exc}"
                print(f"[record] {self.last_error}", flush=True)
                self._close()

    def status(self) -> dict[str, Any]:
        with self._lock:
            files = raw_files(self.directory)
            return {
                "recording": self._out is not None,
                "directory": str(self.directory),
                "file": self.current.name if self.current else None,
                "lines": self.lines,
                "first_line_epoch": self.first_line_epoch,
                "files": len(files),
                "total_mb": round(sum(p.stat().st_size for p in files) / MB, 2),
                "max_total_mb": round(self.max_total_bytes / MB, 2),
                "error": self.last_error,
            }

    # ------------------------------------------------------------------ #
    def _file_size(self) -> int:
        assert self._raw is not None
        # For gzip this is the compressed size actually on disk (minus a small
        # unflushed buffer) - the number that matters for the SD card.
        return self._raw.tell()

    def _new_path(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = ".csv.gz" if self.gzip_output else ".csv"
        path = self.directory / f"{PREFIX}{stamp}{ext}"
        n = 1
        while path.exists():  # rotation within the same second
            path = self.directory / f"{PREFIX}{stamp}_{n:02d}{ext}"
            n += 1
        return path

    def _open_new(self) -> None:
        new_dir = not self.directory.exists()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._new_path()
        raw = open(path, "wb")
        self._raw = raw
        self._out = gzip.GzipFile(filename=path.name[:-3], mode="wb", fileobj=raw, compresslevel=6) \
            if self.gzip_output else raw
        self.current = path
        self.first_line_epoch = None
        self.files_written += 1
        self._since_check = 0
        self._last_flush = self._opened = time.monotonic()
        self.last_error = None
        owner = _owner()
        if owner:
            for p in ([self.directory] if new_dir else []) + [path]:
                try:
                    os.chown(p, *owner)
                except OSError:
                    pass
        self._prune()

    def _close(self) -> None:
        out, raw = self._out, self._raw
        self._out = self._raw = None
        for f in (out, raw):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass

    def _prune(self) -> None:
        """Delete the oldest closed files until the directory fits ``max_total_mb``."""
        files = raw_files(self.directory)
        sizes = {p: p.stat().st_size for p in files}
        total = sum(sizes.values())
        if self.current is not None and self._raw is not None and self.current in sizes:
            # The open file's on-disk size can lag; count what we know we wrote.
            total += max(0, self._file_size() - sizes[self.current])
        for p in files:
            if total <= self.max_total_bytes:
                break
            if p == self.current and self._out is not None:
                continue  # never delete the file being written
            try:
                p.unlink()
                total -= sizes[p]
                self.files_deleted += 1
            except OSError:
                pass
