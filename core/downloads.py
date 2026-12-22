"""Download of field recordings through the dashboard: "everything since the last download".

What has been downloaded is remembered per file (path and size), not by time: a
Raspberry Pi has no battery clock, so its time can jump after a power cut.  A file
that grew since (today's detection log, a hunt still running) is sent again whole.

Bundled: closed ``raw_sweep_*`` recordings, the detection / mark logs and the hunt
folders.  NOT bundled: ``wifi_frames_*.pcap``, which holds names and addresses of
other people's devices; the page says so.

The bundle is a plain tar whose exact size is known before the first byte, so the
browser shows progress and notices a broken transfer.  Every file is opened first:
the recorder may delete an old one meanwhile without spoiling the archive.  The files
count as downloaded only after the last byte was handed over.
"""

from __future__ import annotations

import json
import os
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Callable, Optional

from sources.raw_recorder import MB, _owner, raw_files

STATE_NAME = ".downloaded.json"
KINDS = ("new", "recent", "last", "all")
RECENT_S = 30 * 60                       # "recent": written to within this time; not remembered as downloaded
REMEMBERED = ("new", "all")
CHUNK = 256 * 1024


class Busy(Exception):
    """Another download is running."""


class Bundle:
    """An open set of files, streamed as one tar."""

    def __init__(self, paths: dict[str, Path]):
        self.name = f"drone-recordings-{datetime.now():%Y%m%d-%H%M%S}.tar"
        self.items: list[tuple[bytes, BinaryIO, int]] = []
        self.sizes: dict[str, int] = {}
        for rel, path in paths.items():
            try:
                f = open(path, "rb")
            except OSError:
                continue                                    # deleted since it was listed
            st = os.fstat(f.fileno())
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode = st.st_size, int(st.st_mtime), 0o644
            self.items.append((ti.tobuf(tarfile.GNU_FORMAT), f, st.st_size))
            self.sizes[rel] = st.st_size
        self.length = sum(len(h) + n + (-n % 512) for h, _, n in self.items) + 1024

    def write_to(self, out: Any) -> None:
        for header, f, size in self.items:
            out.write(header)
            left = size                                     # a growing file: only what was announced
            while left > 0:
                data = f.read(min(CHUNK, left))
                if not data:
                    raise OSError("a file became shorter during the download")
                out.write(data)
                left -= len(data)
            out.write(b"\0" * (-size % 512))
        out.write(b"\0" * 1024)

    def close(self) -> None:
        for _, f, _ in self.items:
            f.close()


class RecordingDownloads:
    def __init__(self, recordings: str | os.PathLike, logs: str | os.PathLike, hunts: str | os.PathLike,
                 recorder: Any = None, cache_s: float = 5.0, busy_wait_s: float = 3.0,
                 clock: Callable[[], float] = time.monotonic):
        self.recordings, self.logs, self.hunts = Path(recordings), Path(logs), Path(hunts)
        self.recorder = recorder
        self.state_path = self.recordings / STATE_NAME
        self.cache_s = cache_s
        self.busy_wait_s = busy_wait_s
        self._clock = clock
        self._lock = threading.Lock()                       # state + cached summary
        self._running = threading.Lock()                    # one download at a time
        self._cached: Optional[dict[str, Any]] = None
        self._cached_at = 0.0
        self._state = self._load()

    # ------------------------------------------------------------------ #
    def _load(self) -> dict[str, Any]:
        """The remembered state; unreadable = nothing downloaded yet (sends more, never less)."""
        try:
            d = json.loads(self.state_path.read_text())
            return {"files": {str(k): int(v) for k, v in d["files"].items()},
                    "last": [str(x) for x in d.get("last", [])], "last_at": d.get("last_at")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {"files": {}, "last": [], "last_at": None}

    def _save(self) -> None:
        self.recordings.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self._state, f)
            f.flush()
            os.fsync(f.fileno())
        owner = _owner()
        if owner:
            os.chown(tmp, *owner)
        os.replace(tmp, self.state_path)

    def _open_file(self) -> Optional[Path]:
        r = self.recorder
        return r.current if r is not None and r.recording else None

    def _files(self) -> dict[str, tuple[Path, int]]:
        """Everything that can be downloaded: archive path -> (file, size)."""
        empty = self._open_file() if self.recorder is not None and self.recorder.first_line_epoch is None else None
        found: dict[str, Path] = {f"recordings/{p.name}": p for p in raw_files(self.recordings) if p != empty}
        if self.logs.is_dir():
            found.update({f"logs/{p.name}": p for p in sorted(self.logs.glob("*.csv"))})
        if self.hunts.is_dir():
            found.update({f"hunt/{p.relative_to(self.hunts).as_posix()}": p for p in sorted(self.hunts.rglob("*"))})
        out = {}
        for rel, p in found.items():
            try:
                if p.is_file() and not p.is_symlink():
                    out[rel] = (p, p.stat().st_size)
            except OSError:
                pass
        return out

    @staticmethod
    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    def _pick(self, kind: str) -> dict[str, tuple[Path, int]]:
        files = self._files()
        if kind == "all":
            return files
        if kind == "recent":                                # whole files, so it starts a bit earlier
            since = time.time() - RECENT_S
            return {k: v for k, v in files.items() if self._mtime(v[0]) >= since}
        if kind == "last":
            return {k: v for k, v in files.items() if k in self._state["last"]}
        return {k: v for k, v in files.items() if self._state["files"].get(k) != v[1]}

    # ------------------------------------------------------------------ #
    def summary(self) -> dict[str, Any]:
        """For the page, which asks twice a second: the folders are read every ``cache_s``."""
        with self._lock:
            now = self._clock()
            if self._cached is None or now - self._cached_at >= self.cache_s:
                new, recent = self._pick("new"), self._pick("recent")
                self._cached = {
                    "new_files": len(new), "new_mb": round(sum(n for _, n in new.values()) / MB, 1),
                    "new_recordings": sum(k.startswith("recordings/") for k in new),
                    "recent_files": len(recent),
                    "recent_mb": round(sum(n for _, n in recent.values()) / MB, 1),
                    "last_files": len(self._pick("last")), "last_at": self._state["last_at"]}
                self._cached_at = now
            return {**self._cached, "busy": self._running.locked()}

    def open(self, kind: str) -> Optional[Bundle]:
        """Open a bundle, or None when there is nothing to send.  Must be ``finish``ed."""
        if kind not in KINDS:
            raise ValueError(f"which must be one of {', '.join(KINDS)}")
        # The client has the last byte slightly before finish() has saved the state: wait for that.
        if not self._running.acquire(timeout=self.busy_wait_s):
            raise Busy("a download is already running")
        bundle = None
        try:
            if kind != "last" and self.recorder is not None:
                self.recorder.rotate()                      # the running file joins this bundle
            with self._lock:
                skip = self._open_file()                    # just started: belongs to the next one
                bundle = Bundle({k: p for k, (p, _) in self._pick(kind).items() if p != skip})
            if bundle.items:
                return bundle
            bundle.close()
        except BaseException:
            if bundle is not None:
                bundle.close()
            self._running.release()
            raise
        self._running.release()
        return None

    def finish(self, bundle: Bundle, kind: str, sent: bool) -> None:
        """Close the bundle; remember its files if all of it was sent."""
        bundle.close()
        try:
            if sent and kind in REMEMBERED:
                with self._lock:
                    present = self._files()
                    known = {k: v for k, v in self._state["files"].items() if k in present}
                    self._state = {"files": {**known, **bundle.sizes}, "last": list(bundle.sizes),
                                   "last_at": time.time()}
                    self._cached = None
                    try:
                        self._save()
                    except OSError as exc:
                        print(f"[download] could not remember what was downloaded: {exc}", flush=True)
        finally:
            self._running.release()
