"""Raspberry Pi GPIO alert outputs: status LEDs, siren/buzzer relay, optional direct buzzer.

Wiring (BCM numbering, see docs/HARDWARE_PI.md):

    green LED  GPIO17 -> vicinity clear
    amber LED  GPIO27 -> POSSIBLE DRONE (unconfirmed hopper, silent)
    red LED    GPIO22 -> DRONE IN VICINITY! (confirmed)
    relay      GPIO24 -> 1-channel 5 V optocoupler relay switching the
                         Active Buzzer 2510 (or a siren): energised while a
                         confirmed alarm is active
    buzzer     GPIO23 -> OPTIONAL small buzzer driven through an NPN transistor.
                         Only opened when ``enable_direct_buzzer: true`` so the pin
                         is never driven into a high-draw buzzer by accident.

Polarity is explicit: ``relay_active_high: false`` for the common low-level
trigger relay boards (IN pulled LOW = relay ON), ``buzzer_active_high``.
Every output is created with ``initial_value=False`` (OFF) and ``close()``
drives everything OFF *before* releasing the pins - releasing an active-low
relay pin while it is LOW would otherwise leave it switched on.  ``close()`` is
also registered with ``atexit`` so the alarm can never stay stuck on.

Relay cadence: ``relay_mode: steady`` (on for the whole alarm) or
``slow_pulse`` (on/off every ``relay_pulse_s`` seconds, never faster than 1 s -
mechanical relays wear out when pulsed rapidly).

Sensor faults (never sound the relay/buzzer):

    SENSORS OFFLINE  -> green OFF, amber blinks slowly (unit is blind)
    DEGRADED         -> green on,  amber blinks slowly (one sensor down)
    recovered        -> back to normal

Mute (``mute()`` / dashboard MUTE) silences the relay and buzzer; the red LED
stays lit while the alarm lasts.  Mute resets itself when the vicinity clears.

On a machine without ``gpiozero`` the sink prints one warning and does nothing.
"""

from __future__ import annotations

import atexit
import threading
from typing import Any, Optional

from alerts.base import AlertSink
from core.models import DetectionEvent

RELAY_MODES = ("steady", "slow_pulse")
FAULT_BLINK_S = 1.0          # amber on/off period while a sensor is offline/degraded
MIN_RELAY_PULSE_S = 1.0


def _pin(pins: dict[str, Any], name: str) -> Optional[int]:
    v = pins.get(name)
    return None if v in (None, "", False) else int(v)


class GPIOAlert(AlertSink):
    def __init__(self, pins: Optional[dict[str, Any]] = None, relay_active_high: bool = False,
                 buzzer_active_high: bool = True, relay_mode: str = "steady", relay_pulse_s: float = 1.0,
                 enable_direct_buzzer: bool = False, buzzer_on_s: float = 0.2, buzzer_off_s: float = 0.3,
                 pin_factory: Any = None):
        pins = pins or {}
        if relay_mode not in RELAY_MODES:
            raise ValueError(f"gpio.relay_mode must be one of {RELAY_MODES} (got {relay_mode!r})")
        if relay_pulse_s < MIN_RELAY_PULSE_S:
            print(f"[gpio] relay_pulse_s {relay_pulse_s} s is too fast for a mechanical relay - "
                  f"using {MIN_RELAY_PULSE_S} s", flush=True)
            relay_pulse_s = MIN_RELAY_PULSE_S
        self.relay_active_high = bool(relay_active_high)
        self.buzzer_active_high = bool(buzzer_active_high)
        self.relay_mode = relay_mode
        self.relay_pulse_s = float(relay_pulse_s)
        self.enable_direct_buzzer = bool(enable_direct_buzzer)
        self.buzzer_on_s = buzzer_on_s
        self.buzzer_off_s = buzzer_off_s
        self.muted = False
        self.available = False
        self._lock = threading.RLock()
        self._alarm = False
        self._possible = False
        self._fault: Optional[str] = None      # None | "degraded" | "offline"
        self._closed = False
        self.green = self.amber = self.red = self.buzzer = self.relay = None
        try:
            from gpiozero import LED, Buzzer, DigitalOutputDevice  # type: ignore[import-not-found]
        except ImportError:
            print("[gpio] gpiozero not installed - GPIO alerts disabled (fine on a laptop)", flush=True)
            return
        kw = {} if pin_factory is None else {"pin_factory": pin_factory}
        try:
            # Relay first, OFF from the very first moment (initial_value=False honours polarity).
            if _pin(pins, "relay") is not None:
                self.relay = DigitalOutputDevice(_pin(pins, "relay"), active_high=self.relay_active_high,
                                                 initial_value=False, **kw)
            if _pin(pins, "buzzer") is not None:
                if self.enable_direct_buzzer:
                    self.buzzer = Buzzer(_pin(pins, "buzzer"), active_high=self.buzzer_active_high,
                                         initial_value=False, **kw)
                else:
                    print(f"[gpio] direct buzzer on GPIO{_pin(pins, 'buzzer')} not driven "
                          "(gpio.enable_direct_buzzer: false)", flush=True)
            for name in ("green", "amber", "red"):
                if _pin(pins, name) is not None:
                    setattr(self, name, LED(_pin(pins, name), initial_value=False, **kw))
        except Exception as exc:  # noqa: BLE001 - no GPIO chip, pin busy, no permission...
            print(f"[gpio] cannot open GPIO pins ({exc}) - GPIO alerts disabled", flush=True)
            self.close()
            return
        self.available = True
        atexit.register(self.close)
        self._show()

    # ------------------------------------------------------------------ #
    def _devices(self):
        return [d for d in (self.relay, self.buzzer, self.red, self.amber, self.green) if d is not None]

    def _show(self) -> None:
        """Drive every output from the current alarm / possible / muted flags."""
        if not self.available or self._closed:
            return
        alarm, possible = self._alarm, self._possible and not self._alarm
        idle = not alarm and not possible
        green_on = idle and self._fault != "offline"
        for dev, on in ((self.green, green_on), (self.red, alarm)):
            if dev is not None:
                dev.on() if on else dev.off()
        if self.amber is not None:
            if possible:
                self.amber.on()
            elif idle and self._fault:
                self.amber.blink(on_time=FAULT_BLINK_S, off_time=FAULT_BLINK_S, background=True)
            else:
                self.amber.off()
        sound = alarm and not self.muted
        if self.relay is not None:
            if not sound:
                self.relay.off()
            elif self.relay_mode == "slow_pulse":
                self.relay.blink(on_time=self.relay_pulse_s, off_time=self.relay_pulse_s, background=True)
            else:
                self.relay.on()
        if self.buzzer is not None:
            if sound:
                self.buzzer.beep(on_time=self.buzzer_on_s, off_time=self.buzzer_off_s, background=True)
            else:
                self.buzzer.off()

    def on_detection(self, event: DetectionEvent) -> None:
        with self._lock:
            already = self._alarm
            self._alarm = True
            if not already:
                self._show()

    def on_possible(self, event: DetectionEvent) -> None:
        with self._lock:
            if not self._possible:
                self._possible = True
                self._show()

    def on_downgrade(self) -> None:
        with self._lock:
            self._alarm = False
            self._possible = True
            self._show()

    def on_clear(self) -> None:
        with self._lock:
            self._alarm = False
            self._possible = False
            self.muted = False  # re-arm for the next intrusion, like the desktop buzzer
            self._show()

    def on_offline(self) -> None:
        with self._lock:
            self._fault = "offline"
            self._show()

    def on_degraded(self, failed: list[str]) -> None:
        with self._lock:
            self._fault = "degraded"
            self._show()

    def on_recovered(self) -> None:
        with self._lock:
            self._fault = None
            self._show()

    @property
    def fault(self) -> Optional[str]:
        return self._fault

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self.muted = bool(muted)
            self._show()

    def mute(self) -> None:
        """Silence relay + buzzer; the red LED stays lit while the alarm lasts."""
        self.set_muted(True)

    def unmute(self) -> None:
        self.set_muted(False)

    def close(self) -> None:
        """All outputs OFF, then release the pins.  Safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            devs = self._devices()
            for dev in devs:          # first everything OFF (stops blink/beep threads too)
                try:
                    dev.off()
                except Exception:  # noqa: BLE001
                    pass
            for dev in devs:
                try:
                    dev.close()
                except Exception:  # noqa: BLE001
                    pass
            self.available = False
        try:
            atexit.unregister(self.close)
        except Exception:  # noqa: BLE001
            pass


# Name used in the hardware docs / task list.
GPIOAlertSink = GPIOAlert


def gpio_alert_from_config(g: dict[str, Any], pin_factory: Any = None) -> GPIOAlert:
    """Build the sink from the ``gpio:`` section of the settings."""
    return GPIOAlert(pins=g.get("pins"),
                     relay_active_high=bool(g.get("relay_active_high", False)),
                     buzzer_active_high=bool(g.get("buzzer_active_high", True)),
                     relay_mode=str(g.get("relay_mode", "steady")),
                     relay_pulse_s=float(g.get("relay_pulse_s", 1.0)),
                     enable_direct_buzzer=bool(g.get("enable_direct_buzzer", False)),
                     pin_factory=pin_factory)
