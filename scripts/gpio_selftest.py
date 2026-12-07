#!/usr/bin/env python3
"""Hardware bring-up test for the Pi GPIO outputs, one output at a time.

Stop the detector first (it owns the pins):
    sudo systemctl stop drone-detector
Then, on the Pi:
    .venv/bin/python scripts/gpio_selftest.py --overlay config/pi.yaml
On a laptop (no GPIO), using gpiozero's mock pins:
    .venv/bin/python scripts/gpio_selftest.py --overlay config/pi.yaml --pin-factory mock

Steps (pins and polarity come from settings.yaml + overlays):
  1. Green LED  ON 1 s -> OFF
  2. Amber LED  ON 1 s -> OFF
  3. Red LED    ON 1 s -> OFF
  4. Relay (switching the Active Buzzer 2510) ON 0.5 s -> OFF, then asks whether
     it clicked ON during that window - if not, relay_active_high is inverted.
  5. Direct buzzer pin - only with --test-direct-buzzer.
Every pin is driven OFF in a ``finally:`` block, whatever happens.

Interactive by default; ``--yes`` (or no terminal on stdin) runs straight through.
Exit codes: 0 = done, 1 = could not open the pins, 3 = you reported a wrong result.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from main import deep_merge, load_config  # noqa: E402


def make_factory(name: Optional[str]) -> Any:
    if not name or name == "default":
        return None
    if name == "mock":
        from gpiozero.pins.mock import MockFactory
        return MockFactory()
    if name == "lgpio":
        from gpiozero.pins.lgpio import LGPIOFactory
        return LGPIOFactory()
    if name == "rpigpio":
        from gpiozero.pins.rpigpio import RPiGPIOFactory
        return RPiGPIOFactory()
    if name == "native":
        from gpiozero.pins.native import NativeFactory
        return NativeFactory()
    raise SystemExit(f"unknown --pin-factory {name!r} (mock, lgpio, rpigpio, native, default)")


class Tester:
    def __init__(self, interactive: bool, factory: Any, mock: bool):
        self.interactive = interactive
        self.factory = factory
        self.mock = mock
        self.devices: list[Any] = []
        self.problems: list[str] = []

    def kw(self) -> dict[str, Any]:
        return {} if self.factory is None else {"pin_factory": self.factory}

    def level(self, pin: int) -> str:
        """Physical pin level - only knowable on mock pins (real ones are outputs we can't read back)."""
        if not self.mock:
            return ""
        return " [pin reads " + ("HIGH" if self.factory.pin(pin).state else "LOW") + "]"

    def ask(self, prompt: str, default: str = "y") -> str:
        if not self.interactive:
            print(f"    {prompt} -> {default} (non-interactive)")
            return default
        try:
            ans = input(f"    {prompt} ").strip().lower()
        except EOFError:
            return default
        return ans or default

    def pause(self, what: str) -> None:
        if self.interactive:
            try:
                input(f"\n  Press Enter to test {what} (Ctrl+C to abort)… ")
            except EOFError:
                pass
        else:
            print(f"\n  Testing {what}")

    def pulse(self, dev: Any, pin: int, on_s: float, label: str) -> None:
        dev.on()
        print(f"    {label} ON{self.level(pin)}", flush=True)
        time.sleep(on_s)
        dev.off()
        print(f"    {label} OFF{self.level(pin)}", flush=True)

    def all_off(self) -> None:
        for d in self.devices:
            try:
                d.off()
            except Exception:  # noqa: BLE001
                pass
        for d in self.devices:
            try:
                d.close()
            except Exception:  # noqa: BLE001
                pass
        self.devices.clear()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step-by-step GPIO hardware self-test (LEDs, relay, buzzer).")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    ap.add_argument("--overlay", action="append", default=[], metavar="YAML",
                    help="settings merged on top of --config, in order (e.g. config/pi.yaml)")
    ap.add_argument("--pin-factory", default="default",
                    help="gpiozero pin factory: default, mock (laptop), lgpio, rpigpio, native")
    ap.add_argument("--test-direct-buzzer", action="store_true",
                    help="also pulse the direct buzzer pin (GPIO23 by default)")
    ap.add_argument("--yes", action="store_true", help="no prompts; run straight through")
    ap.add_argument("--led-s", type=float, default=1.0, help="LED on-time (default 1 s)")
    ap.add_argument("--relay-s", type=float, default=0.5, help="relay on-time (default 0.5 s)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for path in args.overlay:
        cfg = deep_merge(cfg, load_config(path))
    g = cfg.get("gpio", {}) or {}
    pins = g.get("pins", {}) or {}
    relay_ah = bool(g.get("relay_active_high", False))
    buzzer_ah = bool(g.get("buzzer_active_high", True))

    try:
        from gpiozero import LED, Buzzer, DigitalOutputDevice
    except ImportError:
        print("gpiozero is not installed (on the Pi: sudo apt install python3-gpiozero python3-lgpio)",
              file=sys.stderr)
        return 1
    factory = make_factory(args.pin_factory)
    interactive = not args.yes and sys.stdin.isatty()
    t = Tester(interactive, factory, mock=args.pin_factory == "mock")

    print("GPIO self-test" + (" (MOCK pins - nothing physical is switched)" if t.mock else ""))
    print(f"  pins: {pins}")
    print(f"  relay_active_high: {relay_ah}  ({'HIGH' if relay_ah else 'LOW'} on IN = relay ON)")
    print(f"  enable_direct_buzzer: {bool(g.get('enable_direct_buzzer', False))}, "
          f"buzzer_active_high: {buzzer_ah}")
    if not t.mock:
        print("  Make sure the detector is stopped:  sudo systemctl stop drone-detector")

    def get(name: str) -> Optional[int]:
        v = pins.get(name)
        return None if v in (None, "", False) else int(v)

    try:
        # Open everything OFF first, relay before anything else, so nothing clicks on at start-up.
        try:
            relay = None
            if get("relay") is not None:
                relay = DigitalOutputDevice(get("relay"), active_high=relay_ah, initial_value=False, **t.kw())
                t.devices.append(relay)
            leds = {}
            for name in ("green", "amber", "red"):
                if get(name) is not None:
                    leds[name] = LED(get(name), initial_value=False, **t.kw())
                    t.devices.append(leds[name])
            buzzer = None
            if args.test_direct_buzzer and get("buzzer") is not None:
                buzzer = Buzzer(get("buzzer"), active_high=buzzer_ah, initial_value=False, **t.kw())
                t.devices.append(buzzer)
        except Exception as exc:  # noqa: BLE001
            print(f"\nCannot open the GPIO pins: {exc}", file=sys.stderr)
            print("  Is the detector still running (sudo systemctl stop drone-detector)? "
                  "Is your user in the 'gpio' group?", file=sys.stderr)
            return 1

        if relay is not None:
            print(f"\n  All outputs are OFF now. The relay on GPIO{get('relay')} should be RELEASED "
                  f"and the 2510 buzzer SILENT.{t.level(get('relay'))}")
            if t.ask("Is the buzzer silent right now? [Y/n]", "y").startswith("n"):
                t.problems.append("relay is ON when it should be OFF -> relay_active_high is inverted "
                                  f"(set gpio.relay_active_high: {str(not relay_ah).lower()})")

        steps = [("green", "1. Green LED"), ("amber", "2. Amber LED"), ("red", "3. Red LED")]
        for name, label in steps:
            if name not in leds:
                print(f"\n  {label}: not configured (gpio.pins.{name} is null) - skipped")
                continue
            t.pause(f"{label} on GPIO{get(name)}")
            t.pulse(leds[name], get(name), args.led_s, label)
            if t.ask("Did it light for about 1 s? [Y/n]", "y").startswith("n"):
                t.problems.append(f"{label} (GPIO{get(name)}) did not light: check LED direction "
                                  "(long leg to the resistor/GPIO side), resistor and GND wire")

        if relay is None:
            print("\n  4. Relay: not configured (gpio.pins.relay is null) - skipped")
        else:
            t.pause(f"4. Relay / 2510 buzzer on GPIO{get('relay')} (it will sound for {args.relay_s} s)")
            print(f"    relay_active_high = {relay_ah}")
            t.pulse(relay, get("relay"), args.relay_s, "4. Relay")
            ans = t.ask("Did the relay click ON and the buzzer sound DURING the short window? "
                        "[Y = yes / n = no, it was on before or clicked when it turned off]", "y")
            if ans.startswith("n"):
                t.problems.append("relay polarity inverted: set gpio.relay_active_high: "
                                  f"{str(not relay_ah).lower()} in config/pi.yaml")

        if args.test_direct_buzzer:
            if buzzer is None:
                print("\n  5. Direct buzzer: gpio.pins.buzzer is null - skipped")
            else:
                if not g.get("enable_direct_buzzer", False):
                    print("\n  NOTE: gpio.enable_direct_buzzer is false - the detector will not use this pin."
                          " Only fit a SMALL buzzer driven through an NPN transistor here, never the 2510.")
                t.pause(f"5. Direct buzzer on GPIO{get('buzzer')}")
                t.pulse(buzzer, get("buzzer"), args.relay_s, "5. Direct buzzer")
                if t.ask("Did it beep? [Y/n]", "y").startswith("n"):
                    t.problems.append("direct buzzer silent: check transistor wiring and buzzer_active_high")
        else:
            print("\n  5. Direct buzzer: skipped (pass --test-direct-buzzer to test it)")
    except KeyboardInterrupt:
        print("\n  aborted")
    finally:
        t.all_off()
        print("\n  All GPIO outputs driven OFF and released.")

    if t.problems:
        print("\nProblems reported:")
        for p in t.problems:
            print(f"  - {p}")
        return 3
    print("\nSelf-test finished: no problems reported.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
