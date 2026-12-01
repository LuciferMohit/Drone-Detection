"""Single-page live dashboard served with the stdlib ``http.server``.

Endpoints::

    GET  /                 HTML page (polls /api/status every 500 ms)
    GET  /api/status       JSON snapshot
    POST /api/start        start sensors
    POST /api/stop         stop sensors
    POST /api/mute         toggle buzzer mute
    POST /api/inject/<k>   k in fhss | vtx | tello | wifi_noise | remote_id  (sim/hybrid only)
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol


class DashboardController(Protocol):
    def status(self) -> dict[str, Any]: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def toggle_mute(self) -> bool: ...
    def inject(self, kind: str) -> bool: ...


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drone Detector</title>
<style>
:root{--bg:#0f1216;--panel:#171b21;--line:#262c35;--fg:#e6e9ee;--mute:#8a93a0;
--red:#e5484d;--green:#30a46c;--amber:#f5a524;--blue:#3e7bfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:12px}
h1{font-size:16px;margin:0;font-weight:600;letter-spacing:.02em}
.meta{color:var(--mute);font-size:12px}
.meta b{color:var(--fg);font-weight:600}
#banner{border-radius:10px;padding:28px 16px;text-align:center;font-size:clamp(26px,5vw,44px);
font-weight:800;letter-spacing:.04em;transition:background .2s;margin-bottom:14px}
#banner.CLEAR{background:var(--green);color:#04150c}
#banner.CAL{background:var(--amber);color:#1d1300}
#banner.STOP{background:#2a2f38;color:var(--mute)}
#banner.OFF{background:#2a2f38;color:#ffb3b5;border:2px dashed var(--red)}
#banner.ALERT{background:var(--red);color:#fff;animation:pulse 1s infinite}
@keyframes pulse{50%{filter:brightness(1.25)}}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;align-items:center}
button{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:7px;
padding:9px 14px;font:600 13px system-ui,sans-serif;cursor:pointer}
button:hover{border-color:var(--mute)}
button.primary{background:var(--blue);border-color:var(--blue)}
button.danger{background:#3a1416;border-color:var(--red);color:#ffb3b5}
button.on{background:var(--amber);color:#1d1300;border-color:var(--amber)}
.label{color:var(--mute);font-size:12px;margin-right:4px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);margin:0 0 10px}
.tw{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mute);font-weight:500;font-size:12px}
td.src{font-weight:700}
.empty{color:var(--mute);padding:10px 8px}
.cal{display:flex;gap:16px;flex-wrap:wrap}
.bar{width:160px;height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:4px}
.bar i{display:block;height:100%;background:var(--amber)}
#log{font:12px ui-monospace,monospace;max-height:200px;overflow:auto;color:var(--mute)}
#log div.d{color:#ffb3b5}
#warn{background:#3a1416;border:1px solid var(--red);color:#ffb3b5;border-radius:8px;padding:10px 14px;margin-bottom:14px;font-size:13px}
#warn div+div{margin-top:4px}
.sens{display:flex;gap:18px;flex-wrap:wrap;color:var(--mute);font-size:12px}
.sens b{color:var(--fg);font-weight:600}
</style></head><body><main>
<header><h1>Dual-Sensor Drone Detector</h1>
<div class="meta">mode <b id="mode">-</b> · RF frames <b id="rf">-</b> · Wi-Fi pkts <b id="wf">-</b></div></header>
<div id="banner" class="STOP">CONNECTING…</div>
<div id="warn" hidden></div>
<div class="row">
<button class="primary" onclick="post('start')">START</button>
<button onclick="post('stop')">STOP</button>
<button id="mute" onclick="post('mute')">MUTE BUZZER</button>
</div>
<div class="row" id="sim" hidden>
<span class="label">Inject simulated:</span>
<button class="danger" onclick="post('inject/fhss')">FHSS drone</button>
<button class="danger" onclick="post('inject/vtx')">5.8 GHz VTX</button>
<button class="danger" onclick="post('inject/tello')">Tello Wi-Fi</button>
<button class="danger" onclick="post('inject/remote_id')">Remote ID</button>
<button onclick="post('inject/wifi_noise')">Wi-Fi noise</button>
</div>
<section><h2>Active detections</h2><div class="tw"><table>
<thead><tr><th>Source</th><th>Type</th><th>Freq / Channel</th><th>RSSI</th><th>Last seen</th><th>Hits</th></tr></thead>
<tbody id="det"></tbody></table></div></section>
<section id="calsec"><h2>RF baseline calibration</h2><div class="cal" id="cal"></div></section>
<section><h2>Sensors</h2><div class="sens" id="sens"></div></section>
<section><h2>Event log</h2><div id="log"></div></section>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function post(p){try{await fetch('/api/'+p,{method:'POST'});poll()}catch(e){}}
function cls(s){return s.startsWith('SENSORS')?'OFF':s.startsWith('DRONE')?'ALERT':s.startsWith('CLEAR')?'CLEAR':s.startsWith('CALIB')?'CAL':'STOP'}
async function poll(){
 let s;try{s=await (await fetch('/api/status')).json()}catch(e){$('banner').className='STOP';$('banner').textContent='DISCONNECTED';return}
 $('banner').className=cls(s.state);$('banner').textContent=s.state;
 $('mode').textContent=s.mode;$('wf').textContent=s.wifi_packets;
 $('rf').textContent=Object.entries(s.rf_frames||{}).map(([k,v])=>k+':'+v).join(' ')||'-';
 $('sim').hidden=!s.injectable;
 const m=$('mute');m.className=s.muted?'on':'';m.textContent=s.muted?'BUZZER MUTED':'MUTE BUZZER';
 const d=s.detections||[];
 $('det').innerHTML=d.length?d.map(x=>`<tr><td class="src">${esc(x.source)}</td><td>${esc(x.type)}</td><td>${esc(x.freq)}</td>`+
   `<td>${x.rssi_dbm==null?'-':x.rssi_dbm+' dBm'}</td><td>${x.age_s}s ago</td><td>${x.count}</td></tr>`).join('')
   :'<tr><td colspan="6" class="empty">No drones detected</td></tr>';
 const c=Object.entries(s.calibration||{});$('calsec').hidden=!c.length;
 $('cal').innerHTML=c.map(([b,p])=>`<div>${esc(b)} GHz · ${p>=1?'calibrated':Math.round(p*100)+'%'}<div class="bar"><i style="width:${p*100}%"></i></div></div>`).join('');
 const w=s.errors||[];$('warn').hidden=!w.length;$('warn').innerHTML=w.map(e=>`<div>⚠ ${esc(e)}</div>`).join('');
 $('sens').innerHTML=(s.sensors||[]).map(x=>{const kv=[];
   if(x.channel!=null)kv.push('ch '+x.channel);if(x.captured!=null)kv.push(x.captured+' pkts');
   if(x.dropped)kv.push(x.dropped+' dropped');if(x.pruned&&x.pruned.length)kv.push('pruned '+x.pruned.join(','));
   if(x.amp!=null)kv.push('amp '+(x.amp?'ON':'off')+' · LNA '+x.lna+' · VGA '+x.vga);if(x.bursts!=null)kv.push(x.bursts+' bursts');
   if(x.live_floor_db)kv.push('floor '+Object.entries(x.live_floor_db).map(([k,v])=>k+':'+v).join(' '));
   if(x.injected&&x.injected.length)kv.push('injected: '+x.injected.map(i=>i.label).join(', '));
   return `<div><b>${esc(x.source)}</b> ${esc(kv.join(' · ')||'running')}</div>`}).join('')||'—';
 $('log').innerHTML=(s.history||[]).map(h=>`<div class="${h.event==='DETECTED'?'d':''}">${new Date(h.t*1000).toLocaleTimeString()} ${esc(h.event)} [${esc(h.source)}] ${esc(h.type)} @ ${esc(h.freq)}</div>`).join('');
}
setInterval(poll,500);poll();
</script></body></html>
"""


def make_handler(ctrl: DashboardController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal clean
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(ctrl.status())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            p = self.path
            if p == "/api/start":
                ctrl.start()
                self._json({"ok": True})
            elif p == "/api/stop":
                ctrl.stop()
                self._json({"ok": True})
            elif p == "/api/mute":
                self._json({"ok": True, "muted": ctrl.toggle_mute()})
            elif p.startswith("/api/inject/"):
                ok = ctrl.inject(p.rsplit("/", 1)[-1])
                self._json({"ok": ok}, 200 if ok else 400)
            else:
                self._json({"error": "not found"}, 404)

    return Handler


class WebDashboard:
    def __init__(self, ctrl: DashboardController, host: str = "127.0.0.1", port: int = 8080):
        self.httpd = ThreadingHTTPServer((host, port), make_handler(ctrl))
        self.httpd.daemon_threads = True
        self.url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="dashboard", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
