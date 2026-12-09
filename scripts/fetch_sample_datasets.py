#!/usr/bin/env python3
"""Fetch a SMALL set of public drone RF recordings and convert them to compact
hackrf_sweep-style spectral snapshots (``datasets_cache/spectra/*.npz``).

Nothing here transmits; it only downloads.  Raw IQ is converted on the fly and
deleted, so disk use stays small, and the total download is capped
(``--max-gb``, default 2.5).

Sources (formats verified from each dataset's own metadata, never assumed):

* Zenodo 19870020 "FPV Analogue Video IQ Dataset" (CC-BY-4.0) - real HackRF One
  captures (LNA 32 / VGA 32, 20 MS/s, complex float32, per-capture centre in
  ``metadata.csv``).  Recording ``sweep_20260407_184542``: analog FPV VTX on
  5840 MHz, 25 mW at 1.5 m.  The 6.2 GB ``iq.bin`` is streamed straight out of
  ``chunk1.zip`` (HTTP range + raw-deflate) and only the 5.6-6.0 GHz captures are
  kept.
* RFUAV (kitofrank/RFUAV on Hugging Face, Apache-2.0) - USRP X310, complex float32
  at 100 MS/s, centre/sample rate from each archive's ``pack*.xml``.  Only the
  first 1-second clip of each RAR is downloaded (HTTP range) and extracted with
  ``unrar -kb``: FLYSKY FS-i6X (FHSS RC transmitter), DJI MINI 3 (OcuSync,
  2.4 GHz), DJI AVATA2 (O4 video, 5.8 GHz).

Snapshot model: hackrf_sweep measures each bin with ONE 44-point FFT at 20 MS/s
(454.545 kHz bins, ~2.2 us).  We do the same: a single Hann-windowed FFT whose bin
width is 454.545 kHz (220 points at 100 MS/s, 44 at 20 MS/s), every 0.2 ms.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import tempfile
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "datasets_cache"
UA = "drone-detector-dataset-fetch/1.0"
BIN_HZ = 20e6 / 44                 # hackrf_sweep's real bin width for -w 500000
SNAP_DT = 2e-4                     # one snapshot every 0.2 ms
GB = 1024 ** 3


class Budget:
    def __init__(self, max_bytes: int):
        self.max = max_bytes
        self.used = 0

    def take(self, n: int, what: str) -> None:
        if self.used + n > self.max:
            raise SystemExit(f"download cap reached: {what} would bring the total to "
                             f"{(self.used + n) / GB:.2f} GB > {self.max / GB:.2f} GB")
        self.used += n


def http_range(url: str, start: int, end: int, timeout: float = 120) -> urllib.request.addinfourl:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
    resp = urllib.request.urlopen(req, timeout=timeout)
    if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
        resp.close()
        raise RuntimeError(f"Server did not return requested bytes {start}-{end} for {url}")
    return resp


def snapshots_from_stream(read, fs: float, n_samples: int, dt: float = SNAP_DT) -> np.ndarray:
    """Single-shot Hann FFT power every ``dt`` from a complex64 stream; returns (T, nfft)
    linear power, fftshifted (lowest frequency first)."""
    nfft = int(round(fs / BIN_HZ))
    hop = int(round(fs * dt))
    w = np.hanning(nfft).astype(np.float32)
    norm = float(np.sum(w ** 2))
    out = []
    left = n_samples
    while left >= hop:
        raw = read(hop * 8)
        if len(raw) < hop * 8:
            break
        x = np.frombuffer(raw, dtype="<c8", count=nfft)
        if not np.any(x):
            left -= hop                     # zero padding (Zenodo short reads): not a measurement
            continue
        X = np.fft.fftshift(np.fft.fft(x * w))
        out.append((np.abs(X) ** 2 / norm).astype(np.float32))
        left -= hop
    return np.array(out, dtype=np.float32)


def bin_freqs_mhz(fc_hz: float, nfft: int) -> np.ndarray:
    return (fc_hz + (np.arange(nfft) - nfft // 2) * BIN_HZ) / 1e6


# --------------------------------------------------------------------------- #
# Zenodo 19870020: stream iq.bin out of chunk1.zip
# --------------------------------------------------------------------------- #
ZEN_URL = "https://zenodo.org/api/records/19870020/files/chunk1.zip/content"
ZEN_SIZE = 3250275694
ZEN_RECORDING = "sweep_20260407_184542"      # 5840 MHz analog VTX, 25 mW, 1.5 m (meta id 6)


def zip_central_directory(url: str, total: int, budget: Budget) -> dict[str, tuple[int, int, int, int]]:
    tail = 4 * 1024 * 1024
    budget.take(tail, "zip tail")
    b = http_range(url, total - tail, total - 1).read()
    base = total - len(b)
    e = b.rfind(b"PK\x05\x06")
    n_tot, cd_size, cd_off = struct.unpack("<HII", b[e + 10:e + 20])
    if cd_off == 0xFFFFFFFF or n_tot == 0xFFFF:
        loc = b.rfind(b"PK\x06\x07")
        z64 = struct.unpack("<Q", b[loc + 8:loc + 16])[0] - base
        n_tot, cd_size, cd_off = struct.unpack("<QQQ", b[z64 + 32:z64 + 56])
    p = cd_off - base
    entries = {}
    for _ in range(n_tot):
        assert b[p:p + 4] == b"PK\x01\x02"
        meth = struct.unpack("<H", b[p + 10:p + 12])[0]
        csize, usize = struct.unpack("<II", b[p + 20:p + 28])
        fnl, exl, cml = struct.unpack("<HHH", b[p + 28:p + 34])
        loff = struct.unpack("<I", b[p + 42:p + 46])[0]
        name = b[p + 46:p + 46 + fnl].decode()
        ex = b[p + 46 + fnl:p + 46 + fnl + exl]
        q = 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), ex[q + 4:q + 4 + hl]))
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = vals[k]; k += 1
                if csize == 0xFFFFFFFF:
                    csize = vals[k]; k += 1
                if loff == 0xFFFFFFFF:
                    loff = vals[k]; k += 1
            q += 4 + hl
        entries[name] = (meth, csize, usize, loff)
        p += 46 + fnl + exl + cml
    return entries


def zip_member_stream(url: str, entry: tuple[int, int, int, int], budget: Budget, what: str) -> Iterator[bytes]:
    meth, csize, usize, loff = entry
    head = http_range(url, loff, loff + 29).read()
    assert head[:4] == b"PK\x03\x04", "not a local file header"
    fnl, exl = struct.unpack("<HH", head[26:30])
    data_start = loff + 30 + fnl + exl
    budget.take(csize, what)
    resp = http_range(url, data_start, data_start + csize - 1, timeout=600)
    d = zlib.decompressobj(-15) if meth == 8 else None
    while True:
        chunk = resp.read(4 * 1024 * 1024)
        if not chunk:
            break
        yield d.decompress(chunk) if d else chunk
    if d:
        rest = d.flush()
        if rest:
            yield rest


ZENODO_CLIPS = {
    "zenodo": (1, ZEN_SIZE, ZEN_RECORDING, "zenodo_fpv_analog_5840_25mw_1m5", "1.5 m"),
    "zenodo_holdout": (2, 3263215328, "sweep_20260407_193518", "zenodo_fpv_analog_holdout_11", "2 m, panel wall"),
}

def fetch_zenodo(out_dir: Path, budget: Budget, band=(5630.0, 5960.0), key="zenodo") -> Path:
    chunk, size, recording, name, geometry = ZENODO_CLIPS[key]
    archive = f"chunk{chunk}"
    url = ZEN_URL.replace("chunk1", archive)
    out = out_dir / f"{name}.npz"
    if out.exists():
        print(f"[zenodo] {out.name} already converted")
        return out
    print(f"[zenodo] reading {archive}.zip central directory")
    cd = zip_central_directory(url, size, budget)
    meta_key = f"{archive}/{recording}/metadata.csv"
    iq_key = f"{archive}/{recording}/iq.bin"
    meta = b"".join(zip_member_stream(url, cd[meta_key], budget, "zenodo metadata")).decode()
    rows = list(csv.DictReader(io.StringIO(meta)))
    # Verify the layout: num_samples * 8 bytes (complex float32) == offset stride.
    stride = int(rows[1]["offset_bytes"]) - int(rows[0]["offset_bytes"])
    n = int(rows[0]["num_samples"])
    assert stride == n * 8, f"unexpected IQ layout: stride {stride} vs {n} samples"
    assert cd[iq_key][2] == int(rows[-1]["offset_bytes"]) + n * 8, "iq.bin size mismatch"
    fs = 20e6                                   # iq_recording_meta.csv: sample_rate 20 (MS/s)
    wanted = [(int(r["offset_bytes"]), float(r["center_freq"])) for r in rows
              if band[0] <= float(r["center_freq"]) / 1e6 <= band[1]]
    last_needed = max(o for o, _ in wanted) + n * 8
    print(f"[zenodo] streaming {cd[iq_key][1] / 1e6:.0f} MB compressed ({cd[iq_key][2] / 1e9:.2f} GB raw), "
          f"keeping {len(wanted)} captures in {band[0]:.0f}-{band[1]:.0f} MHz")
    want = {o: fc for o, fc in wanted}
    tiles: dict[float, list[np.ndarray]] = {}
    buf = bytearray()
    pos = 0                                     # raw offset of buf[0]
    t0 = time.time()
    for chunk in zip_member_stream(url, cd[iq_key], budget, "zenodo iq.bin"):
        buf += chunk
        while True:
            nxt = min((o for o in want if o >= pos), default=None)
            if nxt is None or nxt + n * 8 > pos + len(buf):
                break
            s = nxt - pos
            cap = bytes(buf[s:s + n * 8])
            off = [0]

            def rd(k):
                b = cap[off[0]:off[0] + k]
                off[0] += k
                return b

            tiles.setdefault(want.pop(nxt), []).append(snapshots_from_stream(rd, fs, n))
        keep_from = min((o for o in want), default=pos + len(buf))
        drop = max(0, min(keep_from, pos + len(buf)) - pos)
        if drop:
            del buf[:drop]
            pos += drop
        if not want or pos >= last_needed:
            break
    print(f"[zenodo] done in {time.time() - t0:.0f} s")
    nfft = int(round(fs / BIN_HZ))
    if want:
        raise ValueError("Incomplete Zenodo download")
    centers = sorted(tiles)
    merged = [np.concatenate(tiles[c]) for c in centers]
    min_valid = min(map(len, merged))
    if not min_valid:
        raise ValueError("Empty frequency tile")
    np.savez_compressed(
        out, kind="tiles", source=f"Zenodo 19870020 {archive}/{recording}",
        description=f"HackRF One, 5840 MHz 25 mW, {geometry}",
        license="CC-BY-4.0", signal_type="VTX", band="5.8", fs=fs, bin_hz=BIN_HZ, snap_dt=SNAP_DT,
        tile_centers_mhz=np.array([c / 1e6 for c in centers]),
        tile_snapshots=np.stack([a[:min_valid] for a in merged]),   # (tiles, T, nfft)
        nfft=nfft)
    return out


# --------------------------------------------------------------------------- #
# RFUAV: first 1 s clip of a RAR via HTTP range + unrar -kb
# --------------------------------------------------------------------------- #
RFUAV_URL = "https://huggingface.co/datasets/kitofrank/RFUAV/resolve/main/{}"
RFUAV = {
    "flysky_fs_i6x": ("FLYSKY FS I6X.rar", "FHSS", "RC transmitter (AFHDS 2A frequency hopping)"),
    "dji_mini3": ("DJI MINI3.rar", "DJI", "DJI MINI 3 OcuSync link (VTSBW=10)"),
    "dji_avata2": ("DJI AVATA2.rar", "DJI", "DJI AVATA2 O4 video link (VTSBW=10)"),
}


def _xml_value(xml: str, tag: str) -> str:
    m = re.search(fr"<{tag}>([^<]*)</{tag}>", xml)
    if not m:
        raise ValueError(f"<{tag}> missing in RFUAV metadata")
    return m.group(1).strip()


def fetch_rfuav(key: str, out_dir: Path, raw_dir: Path, budget: Budget) -> Path:
    rar_name, sig, desc = RFUAV[key]
    out = out_dir / f"rfuav_{key}.npz"
    if out.exists():
        print(f"[rfuav] {out.name} already converted")
        return out
    url = RFUAV_URL.format(urllib.parse.quote(rar_name))
    part = raw_dir / f"{key}.head.rar"
    # 1) probe 1 MB: entry names + packed size of the first .iq
    budget.take(1 << 20, f"{rar_name} probe")
    part.write_bytes(http_range(url, 0, (1 << 20) - 1).read())
    lt = subprocess.run(["unrar", "lt", "-kb", str(part)], capture_output=True, text=True).stdout
    names = re.findall(r"Name: (.+)", lt)
    packed = [int(x) for x in re.findall(r"Packed size: (\d+)", lt)]
    xml_name = next(n for n in names if n.endswith(".xml"))
    iq_idx = next(i for i, n in enumerate(names) if n.endswith(".iq"))
    need = sum(packed[:iq_idx + 1]) + (4 << 20)             # + headers margin
    # 2) download just enough for the first clip
    print(f"[rfuav] {rar_name}: downloading first {need / 1e6:.0f} MB for {names[iq_idx]}")
    budget.take(need, rar_name)
    with http_range(url, 0, need - 1, timeout=900) as resp, open(part, "wb") as fh:
        shutil.copyfileobj(resp, fh, 8 << 20)
    xml = subprocess.run(["unrar", "p", "-inul", "-kb", str(part), xml_name],
                         capture_output=True, text=True).stdout
    dtype = _xml_value(xml, "DataType")
    fs = float(_xml_value(xml, "SampleRate"))
    fc = float(_xml_value(xml, "CenterFrequency"))
    count = int(_xml_value(xml, "SampleCount"))
    if dtype != "Complex Float":
        raise ValueError(f"{rar_name}: unexpected DataType {dtype!r}")
    m = re.search(r"Size: (\d+)", lt.split(names[iq_idx], 1)[1])
    iq_bytes = int(m.group(1))
    if iq_bytes != count * 8:
        raise ValueError(f"{rar_name}: {iq_bytes} bytes != {count} complex64 samples")
    print(f"[rfuav]   verified: complex float32, fs {fs / 1e6:.0f} MS/s, centre {fc / 1e6:.1f} MHz, "
          f"{count / fs:.2f} s")
    proc = subprocess.Popen(["unrar", "p", "-inul", "-kb", str(part), names[iq_idx]], stdout=subprocess.PIPE)
    try:
        snaps = snapshots_from_stream(proc.stdout.read, fs, count)
    finally:
        proc.stdout.close()
        proc.wait()
    part.unlink(missing_ok=True)
    band = "2.4" if fc < 4e9 else "5.8"
    np.savez_compressed(
        out, kind="clip", source=f"RFUAV {rar_name} :: {names[iq_idx]}", description=desc,
        license="Apache-2.0", signal_type=sig, band=band, fs=fs, fc_hz=fc, bin_hz=BIN_HZ,
        snap_dt=SNAP_DT, snapshots=snaps, freqs_mhz=bin_freqs_mhz(fc, snaps.shape[1]),
        reference_snr_db=float(_xml_value(xml, "ReferenceSNRLevel")))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-gb", type=float, default=2.5, help="total download cap (GB)")
    ap.add_argument("--only", nargs="+", choices=[*ZENODO_CLIPS, *RFUAV], help="subset: zenodo zenodo_holdout flysky_fs_i6x dji_mini3 dji_avata2")
    args = ap.parse_args(argv)
    if (not args.only or any(k in RFUAV for k in args.only)) and not shutil.which("unrar"):
        print("unrar not found (sudo pacman -S unrar)", file=sys.stderr)
        return 1
    out_dir = CACHE / "spectra"
    out_dir.mkdir(parents=True, exist_ok=True)
    budget = Budget(int(args.max_gb * GB))
    todo = args.only or ["zenodo", "flysky_fs_i6x", "dji_mini3", "dji_avata2"]
    made = []
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        raw_dir = Path(temp)
        for key in todo:
            made.append(fetch_zenodo(out_dir, budget, key=key) if key in ZENODO_CLIPS else fetch_rfuav(key, out_dir, raw_dir, budget))
            print(f"   -> {made[-1].name} ({made[-1].stat().st_size / 1e6:.1f} MB); downloaded so far "
                  f"{budget.used / GB:.2f} GB")
    on_disk = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
    print(json.dumps({"downloaded_gb": round(budget.used / GB, 3), "cache_on_disk_mb": round(on_disk / 1e6, 1),
                      "files": [p.name for p in made]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
