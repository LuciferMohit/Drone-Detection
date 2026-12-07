"""Single-page live dashboard served with the stdlib ``http.server`` (no dependencies).

Endpoints::

    GET  /                  HTML page (polls /api/status every 500 ms)
    GET  /api/status        JSON snapshot (+ health telemetry, + whether this client is authorised)
    GET  /api/health        health telemetry only
    GET  /login             login form (only useful when a token is configured)
    POST /login             form field ``token`` -> session cookie (HttpOnly; SameSite=Strict)
    POST /logout            drop the session cookie
    POST /api/start         start sensors                      \
    POST /api/stop          stop sensors                        |  need auth when
    POST /api/recalibrate   re-learn the RF noise floor (~8 s)  |  dashboard.auth_token /
    POST /api/mute          toggle buzzer/relay mute            |  DRONE_DETECTOR_TOKEN
    POST /api/record        toggle raw sweep recording          |  is set
    POST /api/whitelist     add a friendly drone: {"key": <detection>} or {"kind", "value"}
    DELETE /api/whitelist   remove an entry {"kind", "value"}  /
    GET  /api/whitelist     current whitelist entries

Auth: ``Authorization: Bearer <token>`` (scripts, curl) or the session cookie set
by the login form (browsers).  The token itself never goes into the cookie: a
random session id does.  Read-only GETs stay open so a phone can always see the
banner.  With no token configured auth is off - fine on 127.0.0.1, and the app
prints a warning when the dashboard is exposed to the network that way.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Protocol
from urllib.parse import parse_qs

TOKEN_ENV = "DRONE_DETECTOR_TOKEN"
COOKIE = "dd_session"
MAX_FORM_BYTES = 4096


class DashboardController(Protocol):
    def status(self) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def toggle_mute(self) -> bool: ...
    def recalibrate(self) -> bool: ...
    def toggle_recording(self) -> Optional[bool]: ...
    def whitelist_entries(self) -> dict[str, Any]: ...
    def whitelist_add(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...
    def whitelist_remove(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]: ...


def resolve_token(configured: Optional[str]) -> str:
    """``DRONE_DETECTOR_TOKEN`` (if set) wins over ``dashboard.auth_token``; blank = auth off."""
    env = os.environ.get(TOKEN_ENV, "").strip()
    return env or (configured or "").strip()


class DashboardAuth:
    """Bearer-token / session-cookie check for the mutating endpoints."""

    def __init__(self, token: str, session_ttl_s: float = 12 * 3600, fail_delay_s: float = 0.5):
        self.token = token
        self.session_ttl_s = session_ttl_s
        self.fail_delay_s = fail_delay_s
        self._sessions: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def token_ok(self, candidate: Optional[str]) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode(), self.token.encode())

    def new_session(self) -> str:
        sid = secrets.token_urlsafe(32)
        with self._lock:
            now = time.time()
            self._sessions = {k: v for k, v in self._sessions.items() if v > now}
            self._sessions[sid] = now + self.session_ttl_s
        return sid

    def end_session(self, sid: Optional[str]) -> None:
        if sid:
            with self._lock:
                self._sessions.pop(sid, None)

    def session_ok(self, sid: Optional[str]) -> bool:
        if not sid:
            return False
        with self._lock:
            exp = self._sessions.get(sid)
            if exp is None:
                return False
            if exp < time.time():
                del self._sessions[sid]
                return False
            return True

    def authorised(self, headers) -> bool:
        if not self.enabled:
            return True
        h = headers.get("Authorization", "")
        if h[:7].lower() == "bearer " and self.token_ok(h[7:].strip()):
            return True
        return self.session_ok(cookie_value(headers, COOKIE))


def cookie_value(headers, name: str) -> Optional[str]:
    for part in headers.get("Cookie", "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == name:
            return v
    return None


LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Drone Detector - log in</title>
<style>body{margin:0;background:#0f1216;color:#e6e9ee;font:15px system-ui,sans-serif;display:grid;place-items:center;min-height:100vh}
form{background:#171b21;border:1px solid #262c35;border-radius:10px;padding:22px;width:min(340px,90vw)}
h1{font-size:16px;margin:0 0 14px}input{width:100%;box-sizing:border-box;padding:10px;border-radius:7px;border:1px solid #262c35;
background:#0f1216;color:#e6e9ee;font-size:15px;margin-bottom:12px}button{width:100%;padding:10px;border:0;border-radius:7px;
background:#3e7bfa;color:#fff;font-weight:600;font-size:14px}p{color:#ffb3b5;font-size:13px;margin:0 0 10px}a{color:#8a93a0;font-size:12px}</style>
</head><body><form method="post" action="/login"><h1>Drone Detector controls</h1>%MSG%
<input type="password" name="token" placeholder="Access token" autocomplete="current-password" autofocus required>
<button type="submit">Unlock controls</button><div style="margin-top:12px"><a href="/">View dashboard without logging in</a></div></form></body></html>"""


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
.weak{font-size:11px;padding:1px 6px;border-radius:4px;background:#f76b15;color:#1d0b00;margin-left:6px}
#banner.CLEAR{background:var(--green);color:#04150c}
#banner.CAL{background:var(--amber);color:#1d1300}
#banner.STOP{background:#2a2f38;color:var(--mute)}
#banner.OFF{background:#2a2f38;color:#ffb3b5;border:2px dashed var(--red)}
#banner.DEG{background:#2a2f38;color:var(--amber);border:2px dashed var(--amber)}
#banner.POSS{background:#f76b15;color:#1d0b00}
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
#health{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin:-4px 0 12px}
#health span b{color:var(--fg);font-weight:600}
#health span.bad,#health span.bad b{color:#ffb3b5}
#health span.bad{background:#3a1416;border:1px solid var(--red);border-radius:5px;padding:0 6px}
#auth{font-size:12px;color:var(--mute);margin-left:auto}
#auth a,#auth button{color:var(--fg);font-size:12px}
#auth button{padding:3px 8px}
button:disabled{opacity:.45;cursor:not-allowed}
button.rec{background:#3a1416;border-color:var(--red);color:#ffb3b5}
.friendly{font-size:11px;padding:1px 6px;border-radius:4px;background:var(--green);color:#04150c;margin-left:6px;font-weight:700}
tr.fr td{opacity:.75}
button.wl{padding:3px 9px;font-size:11px}
#wl div{display:flex;gap:8px;align-items:center;font-size:12px;padding:3px 0}
#wl code{background:var(--bg);padding:1px 6px;border-radius:4px}
#wl .k{color:var(--mute);width:80px}
</style></head><body><main>
<header><h1>Dual-Sensor Drone Detector</h1>
<div class="meta">RF frames <b id="rf">-</b> · Wi-Fi pkts <b id="wf">-</b></div></header>
<div id="health"></div>
<div id="banner" class="STOP">CONNECTING…</div>
<div id="warn" hidden></div>
<div class="row">
<button class="primary ctl" onclick="post('start')">START</button>
<button class="ctl" onclick="post('stop')">STOP</button>
<button class="ctl" id="recal" onclick="post('recalibrate')" title="Re-learn the RF noise floor (about 8 s)">RECALIBRATE (8s)</button>
<button class="ctl" id="mute" onclick="post('mute')">MUTE BUZZER</button>
<button class="ctl" id="rec" onclick="post('record')" hidden>START RECORDING</button>
<span id="auth"></span>
</div>
<section><h2>Active detections</h2><div class="tw"><table>
<thead><tr><th>Source</th><th>Type</th><th>Freq / Channel</th><th>RSSI</th><th>Last seen</th><th>Hits</th><th></th></tr></thead>
<tbody id="det"></tbody></table></div></section>
<section id="wlsec" hidden><h2>Friendly whitelist</h2><div id="wl"></div></section>
<section id="calsec"><h2>RF baseline calibration</h2><div class="cal" id="cal"></div></section>
<section><h2>Sensors</h2><div class="sens" id="sens"></div></section>
<section><h2>Event log</h2><div id="log"></div></section>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function post(p,body,method){try{const o={method:method||'POST',credentials:'same-origin'};
 if(body!==undefined){o.body=JSON.stringify(body);o.headers={'Content-Type':'application/json'}}
 const r=await fetch('/api/'+p,o);
 if(r.status===401){location.href='/login';return}
 if(!r.ok){try{const j=await r.json();alert(j.error||('error '+r.status))}catch(e){}}poll()}catch(e){}}
let locked=false;
document.addEventListener('click',ev=>{const b=ev.target.closest('button[data-wl-add],button[data-wl-del]');if(!b||locked)return;
 if(b.dataset.wlAdd!==undefined){if(confirm('Whitelist '+b.dataset.label+' as a FRIENDLY drone?\nIt will no longer raise the alarm (other drones still will).'))post('whitelist',{key:b.dataset.wlAdd})}
 else{post('whitelist',{kind:b.dataset.kind,value:JSON.parse(b.dataset.value)},'DELETE')}});
function cls(s){return s.startsWith('SENSORS')?'OFF':s.startsWith('DEGRADED')?'DEG':s.startsWith('DRONE')?'ALERT':s.startsWith('POSSIBLE')?'POSS':s.startsWith('CLEAR')?'CLEAR':s.startsWith('CALIB')?'CAL':'STOP'}
async function poll(){
 let s;try{s=await (await fetch('/api/status')).json()}catch(e){$('banner').className='STOP';$('banner').textContent='DISCONNECTED';return}
 $('banner').className=cls(s.state);$('banner').textContent=s.state;
 $('wf').textContent=s.wifi_packets;
 $('rf').textContent=Object.entries(s.rf_frames||{}).map(([k,v])=>k+':'+v).join(' ')||'-';
 const m=$('mute');m.className='ctl'+(s.muted?' on':'');m.textContent=s.muted?'UNMUTE BUZZER':'MUTE BUZZER';
 const rc=s.recording,rb=$('rec');rb.hidden=!rc;
 if(rc){rb.className='ctl'+(rc.recording?' rec':'');rb.textContent=rc.recording?'● STOP RECORDING':'START RECORDING';
   rb.title=rc.recording?(rc.file+' · '+rc.total_mb+' / '+rc.max_total_mb+' MB'):'Record raw hackrf_sweep output to '+rc.directory}
 const a=s.auth||{};locked=!!(a.required&&!a.ok);
 document.querySelectorAll('button.ctl,button.wl').forEach(b=>b.disabled=locked);
 $('auth').innerHTML=!a.required?'':locked?'🔒 controls locked · <a href="/login">log in</a>'
   :'🔓 <form method="post" action="/logout" style="display:inline"><button>log out</button></form>';
 const h=s.health||{},hp=[];
 if(h.rf_running){hp.push([h.rf_stale,'RF <b>'+(h.rf_fps??'-')+'</b> sweeps/s · last <b>'+(h.seconds_since_last_sweep==null?'never':h.seconds_since_last_sweep+' s')+'</b> ago'+(h.rf_stale?' · RF STALE':'')])}
 hp.push([h.cpu_temp_c!=null&&h.cpu_temp_c>=80,'CPU <b>'+esc(h.cpu_temp||'N/A')+'</b>']);
 hp.push([h.disk_low,'Disk <b>'+(h.disk_free_mb==null?'N/A':Math.round(h.disk_free_mb)+' MB ('+h.disk_free_pct+'%)')+'</b> free']);
 $('health').innerHTML=hp.map(([bad,t])=>`<span class="${bad?'bad':''}">${t}</span>`).join('');
 const d=s.detections||[];
 $('det').innerHTML=d.length?d.map(x=>{const dt=x.details||{},fr=dt.friendly;
   const badge=fr?` <span class="friendly" title="${esc(dt.friendly_reason)}">FRIENDLY</span>`:dt.indicator==='weak'?' <span class="weak">unconfirmed</span>':'';
   const btn=x.whitelistable?`<button class="wl" data-wl-add="${esc(x.key)}" data-label="${esc(x.type)}"${locked?' disabled':''}>Whitelist</button>`:'';
   return `<tr class="${fr?'fr':''}"><td class="src">${esc(x.source)}</td><td>${esc(x.type)}${badge}</td><td>${esc(x.freq)}</td>`+
   `<td>${x.rssi_dbm==null?'-':x.rssi_dbm+' dBm'}</td><td>${x.age_s}s ago</td><td>${x.count}</td><td>${btn}</td></tr>`}).join('')
   :'<tr><td colspan="7" class="empty">No drones detected</td></tr>';
 const W=s.whitelist||{},we=W.entries||{},rows=[];
 const lbl={macs:'MAC',ssids:'SSID',remote_ids:'Remote ID',rf_masks:'RF mask'};
 for(const k of ['macs','ssids','remote_ids','rf_masks'])for(const v of (we[k]||[])){
   const txt=k==='rf_masks'?`${v.band} GHz ${v.center_mhz} ± ${v.half_width_mhz} MHz${v.label?' · '+v.label:''}`:v;
   rows.push(`<div><span class="k">${lbl[k]}</span><code>${esc(txt)}</code><button class="wl" data-wl-del data-kind="${k}" data-value="${esc(JSON.stringify(v))}"${locked?' disabled':''} title="Remove from whitelist">✕ remove</button></div>`)}
 $('wlsec').hidden=!W.enabled;$('wl').innerHTML=rows.join('')||'<div class="k" style="width:auto">No friendly drones. Use the Whitelist button next to a detection.</div>';
 const c=Object.entries(s.calibration||{});$('calsec').hidden=!c.length;
 $('cal').innerHTML=c.map(([b,p])=>`<div>${esc(b)} GHz · ${p>=1?'calibrated':Math.round(p*100)+'%'}<div class="bar"><i style="width:${p*100}%"></i></div></div>`).join('');
 const w=s.errors||[];$('warn').hidden=!w.length;$('warn').innerHTML=w.map(e=>`<div>⚠ ${esc(e)}</div>`).join('');
 $('sens').innerHTML=(s.sensors||[]).map(x=>{const kv=[];
   if(x.channel!=null)kv.push('ch '+x.channel);if(x.captured!=null)kv.push(x.captured+' pkts');
   if(x.dropped)kv.push(x.dropped+' dropped');if(x.pruned&&x.pruned.length)kv.push('pruned '+x.pruned.join(','));
   if(x.amp!=null)kv.push('amp '+(x.amp?'ON':'off')+' · LNA '+x.lna+' · VGA '+x.vga);if(x.bursts!=null)kv.push(x.bursts+' bursts');
   if(x.live_floor_db)kv.push('floor '+Object.entries(x.live_floor_db).map(([k,v])=>k+':'+v).join(' '));
   return `<div><b>${esc(x.source)}</b> ${esc(kv.join(' · ')||'running')}</div>`}).join('')||'—';
 $('log').innerHTML=(s.history||[]).map(h=>`<div class="${h.event==='DETECTED'?'d':''}">${new Date(h.t*1000).toLocaleTimeString()} ${esc(h.event)} [${esc(h.source)}] ${esc(h.type)} @ ${esc(h.freq)}${h.details&&h.details.friendly?' (FRIENDLY)':h.details&&h.details.indicator==='weak'?' (unconfirmed)':''}</div>`).join('');
}
setInterval(poll,500);poll();
</script></body></html>
"""


def make_handler(ctrl: DashboardController, auth: DashboardAuth):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal clean
            pass

        def _send(self, code: int, body: bytes, ctype: str, headers: Optional[dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200, headers: Optional[dict[str, str]] = None) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json", headers)

        def _redirect(self, where: str, headers: Optional[dict[str, str]] = None) -> None:
            self._send(303, b"", "text/plain", {"Location": where, **(headers or {})})

        def _body(self) -> bytes:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            return self.rfile.read(min(max(n, 0), MAX_FORM_BYTES)) if n > 0 else b""

        def _json_body(self, body: bytes) -> Optional[dict[str, Any]]:
            try:
                obj = json.loads(body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, ValueError):
                return None
            return obj if isinstance(obj, dict) else None

        def _login_page(self, msg: str = "", code: int = 200) -> None:
            html = LOGIN_PAGE.replace("%MSG%", f"<p>{msg}</p>" if msg else "")
            self._send(code, html.encode(), "text/html; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/status":
                st = ctrl.status()
                st["auth"] = {"required": auth.enabled, "ok": auth.authorised(self.headers)}
                self._json(st)
            elif path == "/api/health":
                self._json(ctrl.health())
            elif path == "/api/whitelist":
                self._json(ctrl.whitelist_entries())
            elif path == "/login":
                if not auth.enabled:
                    self._redirect("/")
                else:
                    self._login_page()
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            body = self._body()
            if path == "/login":
                if not auth.enabled:
                    self._redirect("/")
                    return
                token = (parse_qs(body.decode("utf-8", "replace")).get("token") or [""])[0]
                if not auth.token_ok(token):
                    time.sleep(auth.fail_delay_s)   # slow down guessing
                    self._login_page("Wrong token.", 401)
                    return
                sid = auth.new_session()
                self._redirect("/", {"Set-Cookie": f"{COOKIE}={sid}; HttpOnly; SameSite=Strict; Path=/; "
                                                   f"Max-Age={int(auth.session_ttl_s)}"})
                return
            if path == "/logout":
                auth.end_session(cookie_value(self.headers, COOKIE))
                self._redirect("/", {"Set-Cookie": f"{COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"})
                return
            if not path.startswith("/api/"):
                self._json({"error": "not found"}, 404)
                return
            if not auth.authorised(self.headers):
                self._json({"error": "unauthorized", "login": "/login"}, 401,
                           {"WWW-Authenticate": 'Bearer realm="drone-detector"'})
                return
            if path == "/api/start":
                ctrl.start()
                self._json({"ok": True})
            elif path == "/api/stop":
                ctrl.stop()
                self._json({"ok": True})
            elif path == "/api/mute":
                self._json({"ok": True, "muted": ctrl.toggle_mute()})
            elif path == "/api/recalibrate":
                ok = ctrl.recalibrate()
                self._json({"ok": ok} if ok else {"ok": False, "error": "sensors are not running"},
                           200 if ok else 409)
            elif path == "/api/whitelist":
                payload = self._json_body(body)
                if payload is None:
                    self._json({"ok": False, "error": "body must be a JSON object"}, 400)
                else:
                    code, out = ctrl.whitelist_add(payload)
                    self._json(out, code)
            elif path == "/api/record":
                rec = ctrl.toggle_recording()
                self._json({"ok": rec is not None, "recording": rec} if rec is not None
                           else {"ok": False, "error": "RF sensor disabled - nothing to record"},
                           200 if rec is not None else 409)
            else:
                self._json({"error": "not found"}, 404)

        def do_DELETE(self):
            path = self.path.split("?", 1)[0]
            body = self._body()
            if path != "/api/whitelist":
                self._json({"error": "not found"}, 404)
                return
            if not auth.authorised(self.headers):
                self._json({"error": "unauthorized", "login": "/login"}, 401,
                           {"WWW-Authenticate": 'Bearer realm="drone-detector"'})
                return
            payload = self._json_body(body)
            if payload is None:
                self._json({"ok": False, "error": "body must be a JSON object"}, 400)
                return
            code, out = ctrl.whitelist_remove(payload)
            self._json(out, code)

    return Handler


LOOPBACK = ("127.0.0.1", "localhost", "::1")


class WebDashboard:
    def __init__(self, ctrl: DashboardController, host: str = "127.0.0.1", port: int = 8080,
                 auth_token: Optional[str] = None):
        self.host = host
        self.auth = DashboardAuth(resolve_token(auth_token))
        self.httpd = ThreadingHTTPServer((host, port), make_handler(ctrl, self.auth))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="dashboard", daemon=True)

    @property
    def exposed_without_auth(self) -> bool:
        """Reachable from other machines (not loopback) with no token set."""
        return self.host not in LOOPBACK and not self.auth.enabled

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
