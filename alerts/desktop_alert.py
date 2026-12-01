"""Console + laptop-speaker alerting.

At construction a dual-tone alarm WAV is synthesised with the stdlib
(``wave``/``struct``/``math``).  While any detection is active the alarm is
replayed every ``repeat_s`` seconds on a background thread using the first
available player (``pw-play`` -> ``paplay`` -> ``aplay``).  Muting silences the
buzzer until the vicinity clears; the next intrusion re-arms it.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import threading
import time
import wave
from datetime import datetime
from typing import Optional

from alerts.base import AlertSink
from core.models import DetectionEvent

RED = "\033[1;97;41m"
GREEN = "\033[1;30;42m"
RESET = "\033[0m"


def generate_alarm_wav(path: str, rate: int = 22050, tone_a: float = 880.0, tone_b: float = 1320.0,
                       beep_s: float = 0.15, repeats: int = 4, volume: float = 0.6) -> str:
    """Write an alternating two-tone alarm to ``path``."""
    frames = bytearray()
    amp = int(32767 * volume)
    fade = int(rate * 0.005)
    n = int(rate * beep_s)
    for r in range(repeats * 2):
        freq = tone_a if r % 2 == 0 else tone_b
        for i in range(n):
            env = min(1.0, i / fade, (n - i) / fade)  # avoid clicks
            frames += struct.pack("<h", int(amp * env * math.sin(2 * math.pi * freq * i / rate)))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def find_player(candidates: list[str]) -> Optional[str]:
    for c in candidates:
        if shutil.which(c):
            return c
    return None


class DesktopAlert(AlertSink):
    def __init__(self, wav_path: str = "/tmp/drone_alarm.wav", sound: bool = True,
                 repeat_s: float = 3.0, players: Optional[list[str]] = None, console: bool = True):
        self.wav_path = generate_alarm_wav(wav_path)
        self.player = find_player(players or ["pw-play", "paplay", "aplay"]) if sound else None
        self.repeat_s = repeat_s
        self.console = console
        self.muted = False
        self._alarm = threading.Event()
        self._closed = threading.Event()
        self._playing = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="alarm", daemon=True)
        self._thread.start()
        if sound and not self.player:
            print("[alert] no audio player found (pw-play/paplay/aplay) - console alerts only")

    # ------------------------------------------------------------------ #
    def on_detection(self, event: DetectionEvent) -> None:
        if self.console:
            ts = datetime.fromtimestamp(event.first_seen).strftime("%H:%M:%S")
            rssi = "" if event.rssi_dbm is None else f" {event.rssi_dbm:.0f} dBm"
            print(f"{RED} DRONE IN VICINITY {RESET} {ts} [{event.source}] {event.type} @ {event.freq_label}{rssi}",
                  flush=True)
        self._alarm.set()

    def on_clear(self) -> None:
        self._alarm.clear()
        self.muted = False  # re-arm buzzer for the next intrusion
        if self.console:
            print(f"{GREEN} CLEAR {RESET} {datetime.now().strftime('%H:%M:%S')} no drones in vicinity", flush=True)

    def close(self) -> None:
        self._closed.set()
        self._alarm.set()

    # ------------------------------------------------------------------ #
    def play_once(self) -> None:
        if not self.player:
            return
        if not self._playing.acquire(blocking=False):
            return  # already playing - don't stack
        try:
            subprocess.run([self.player, self.wav_path], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            self._playing.release()

    def _loop(self) -> None:
        while not self._closed.is_set():
            self._alarm.wait()
            if self._closed.is_set():
                return
            if not self.muted:
                threading.Thread(target=self.play_once, daemon=True).start()
            t_end = time.time() + self.repeat_s
            while time.time() < t_end and self._alarm.is_set() and not self._closed.is_set():
                time.sleep(0.1)
