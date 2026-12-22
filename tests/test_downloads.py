"""Download of "everything since the last download" from the dashboard."""

from __future__ import annotations

import gzip
import io
import os
import tarfile
import threading
import time

import pytest

from core.downloads import STATE_NAME, Busy, RecordingDownloads
from sources.raw_recorder import RawSweepRecorder, raw_files
from tests.test_dashboard import FakeCtrl, dash_factory, req  # noqa: F401 - fixture

LINE = "2026-12-22, 14:55:08.6, 2400000000, 2405000000, 454545.45, 44, -50.1, -51.2"
FORM = {"Content-Type": "application/x-www-form-urlencoded"}


@pytest.fixture
def unit(tmp_path):
    """A unit that is recording, with a log, a hunt and a Wi-Fi capture."""
    rec = RawSweepRecorder(tmp_path / "recordings")
    rec.start()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/detections_2026-12-22.csv").write_text("a,b\n1,2\n")
    (tmp_path / "hunt/20261222_094128").mkdir(parents=True)
    (tmp_path / "hunt/20261222_094128/report.md").write_text("# Hunt\n")
    (tmp_path / "recordings/wifi_frames_20261222_094128.pcap").write_bytes(b"names of other people")
    yield rec, tmp_path
    rec.stop()


def store(unit, **kw):
    rec, d = unit
    return RecordingDownloads(d / "recordings", d / "logs", d / "hunt", recorder=rec, cache_s=0, **kw)


def fetch(s, kind="new", sent=True):
    b = s.open(kind)
    if b is None:
        return None
    buf = io.BytesIO()
    b.write_to(buf)
    s.finish(b, kind, sent)
    assert len(buf.getvalue()) == b.length                        # the announced size is exact
    with tarfile.open(fileobj=io.BytesIO(buf.getvalue())) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers()}


def recordings(files):
    return sorted(k for k in files if k.startswith("recordings/"))


def test_each_download_holds_only_what_is_new_and_no_line_is_lost(unit):
    rec, _ = unit
    s = store(unit)
    rec.write_line(LINE + ", first")
    one = fetch(s)
    assert len(recordings(one)) == 1 and "logs/detections_2026-12-22.csv" in one
    assert "hunt/20261222_094128/report.md" in one
    assert not any("wifi_frames" in k or STATE_NAME in k for k in one)
    assert rec.recording                                          # recording went on in a new file
    rec.write_line(LINE + ", second")
    two = fetch(s)
    assert len(two) == 1 and recordings(two) != recordings(one)   # no log, no hunt: unchanged
    text = [gzip.decompress(f[recordings(f)[0]]).decode() for f in (one, two)]
    assert "first" in text[0] and "second" not in text[0]
    assert "second" in text[1] and "first" not in text[1]
    assert fetch(s) is None                                       # nothing new: no empty archive


def test_grown_log_is_sent_again(unit):
    rec, d = unit
    s = store(unit)
    rec.write_line(LINE)
    fetch(s)
    with open(d / "logs/detections_2026-12-22.csv", "a") as f:
        f.write("3,4\n")
    assert fetch(s) == {"logs/detections_2026-12-22.csv": b"a,b\n1,2\n3,4\n"}


def test_broken_transfer_is_offered_again_and_restart_is_remembered(unit):
    rec, d = unit
    s = store(unit)
    rec.write_line(LINE)
    lost = fetch(s, sent=False)
    again = fetch(s)
    assert again == lost
    after_restart = store(unit)
    assert after_restart.summary()["new_files"] == 0 and after_restart.summary()["last_files"] == len(again)
    assert fetch(after_restart, "last") == again
    assert fetch(after_restart, "all") == again
    (d / "recordings" / STATE_NAME).write_text("{broken")         # unreadable: send more, never less
    assert fetch(store(unit)) == again


def test_file_deleted_while_downloading_does_not_spoil_the_archive(unit):
    rec, d = unit
    s = store(unit)
    rec.write_line(LINE)
    b = s.open("new")
    for p in raw_files(d / "recordings"):
        os.unlink(p)
    buf = io.BytesIO()
    b.write_to(buf)
    s.finish(b, "new", True)
    assert len(buf.getvalue()) == b.length


def test_one_download_at_a_time_and_bad_requests(unit):
    rec, _ = unit
    s = store(unit, busy_wait_s=0.05)
    rec.write_line(LINE)
    b = s.open("new")
    assert s.summary()["busy"]
    with pytest.raises(Busy):
        s.open("new")
    s.finish(b, "new", False)
    assert not s.summary()["busy"]
    with pytest.raises(ValueError):
        s.open("../../etc")
    assert not s.summary()["busy"]


def test_rotation_loses_no_line_while_the_receiver_is_writing(tmp_path):
    rec = RawSweepRecorder(tmp_path)
    rec.start()
    n = 4000

    def writer():
        for i in range(n):
            rec.write_line(str(i))

    t = threading.Thread(target=writer)
    t.start()
    while t.is_alive():
        rec.rotate()
    t.join()
    rec.stop()
    got = [int(x) for p in raw_files(tmp_path) for x in gzip.decompress(p.read_bytes()).split()]
    assert sorted(got) == list(range(n))


def test_dashboard_download_needs_the_token_and_streams_the_tar(unit, dash_factory):  # noqa: F811
    rec, _ = unit
    ctrl = FakeCtrl()
    ctrl.downloads = store(unit)
    rec.write_line(LINE)
    d, _ = dash_factory(token="secret", ctrl=ctrl)
    assert req(d, "POST", "/api/recordings", FORM, "which=new")[0] == 401
    assert req(d, "GET", "/api/recordings")[0] == 404
    auth = {**FORM, "Authorization": "Bearer secret"}
    code, head, body = req(d, "POST", "/api/recordings", auth, "which=new")
    assert code == 200 and int(head["Content-Length"]) == len(body)
    assert head["Content-Disposition"].startswith('attachment; filename="drone-recordings-')
    with tarfile.open(fileobj=io.BytesIO(body)) as t:
        assert any(m.name.startswith("recordings/raw_sweep_") for m in t)
    assert req(d, "POST", "/api/recordings", auth, "which=new")[0] == 409          # nothing new
    assert req(d, "POST", "/api/recordings", auth, "which=recent")[0] == 200
    assert req(d, "POST", "/api/recordings", auth, "which=last")[0] == 200
    assert req(d, "POST", "/api/recordings", auth, "which=x")[0] == 400


def test_next_request_waits_until_the_finished_download_is_noted(unit):
    rec, _ = unit
    s = store(unit)
    rec.write_line(LINE)
    b = s.open("new")
    t = threading.Timer(0.3, s.finish, (b, "new", True))          # slow SD card
    t.start()
    assert s.open("new") is None                                  # noted by then: nothing new, not "busy"
    t.join()


def test_last_30_minutes_leaves_the_counter_alone(unit):
    rec, d = unit
    s = store(unit)
    old = d / "recordings/raw_sweep_20261222_100000.csv.gz"
    old.write_bytes(gzip.compress(b"old"))
    os.utime(old, (time.time() - 31 * 60,) * 2)
    rec.write_line(LINE + ", now")
    got = fetch(s, "recent")
    assert len(recordings(got)) == 1 and f"recordings/{old.name}" not in got
    assert "now" in gzip.decompress(got[recordings(got)[0]]).decode()
    after = s.summary()
    assert after["last_at"] is None and after["last_files"] == 0 and after["recent_files"] >= 1
    assert len(recordings(fetch(s, "new"))) == 2                  # both are still new


def test_new_file_after_the_set_minutes(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("sources.raw_recorder.time.monotonic", lambda: now[0])
    rec = RawSweepRecorder(tmp_path, max_file_min=10)
    rec.start()
    for t in (0, 599, 600, 601):
        now[0] = 1000.0 + t
        rec.write_line(str(t))
    rec.stop()
    assert [gzip.decompress(p.read_bytes()).split() for p in raw_files(tmp_path)] == [[b"0", b"599", b"600"], [b"601"]]
