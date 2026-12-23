"""Single-page live dashboard served with the stdlib ``http.server`` (no dependencies).

Endpoints::

    GET  /                  HTML page (polls /api/status every 500 ms)
    GET  /api/status        JSON snapshot (+ health telemetry, + whether this client is authorised)
    GET  /api/health        health telemetry only
    GET  /api/spectrum      latest peak power + learned floor per band (spectrum view)
    GET  /login             login form (only useful when a token is configured)
    POST /login             form field ``token`` -> session cookie (HttpOnly; SameSite=Strict)
    POST /logout            drop the session cookie
    POST /api/start         start sensors                      \
    POST /api/stop          stop sensors                        |  need auth when
    POST /api/recalibrate   re-learn the RF noise floor (~8 s)  |  dashboard.auth_token /
    POST /api/mute          toggle buzzer/relay mute            |  DRONE_DETECTOR_TOKEN
    POST /api/record        toggle raw sweep recording          |  is set
    POST /api/recordings    download recordings, logs and hunts as one tar; form field  |
                            ``which``: new (since the last download) | recent | last | all
    POST /api/mark          operator time mark {"label": ...} - open, like the read-only GETs,
                            so the person flying on site can tap it without the token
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

from core.downloads import Busy

TOKEN_ENV = "DRONE_DETECTOR_TOKEN"
DOWNLOAD_STALL_S = 60.0
COOKIE = "dd_session"
MAX_FORM_BYTES = 4096


class DashboardController(Protocol):
    downloads: Any                       # core.downloads.RecordingDownloads

    def status(self) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    def spectrum(self) -> dict[str, Any]: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def toggle_mute(self) -> bool: ...
    def recalibrate(self) -> bool: ...
    def toggle_recording(self) -> Optional[bool]: ...
    def mark(self, label: Any) -> dict[str, Any]: ...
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
--red:#e5484d;--green:#30a46c;--amber:#f5a524;--blue:#3e7bfa;--series:#338ced;--floor:#9c9c9c;--grid:#262c35}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:14px}
header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px}
h1{font-size:16px;margin:0;font-weight:600;letter-spacing:.02em}
.meta{color:var(--mute);font-size:12px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.meta b{color:var(--fg);font-weight:600;font-variant-numeric:tabular-nums}
.pill{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.04em;padding:2px 8px;border-radius:999px;border:1px solid var(--line);color:var(--mute)}
.pill.ok{color:#7fd6a8;border-color:#1f5c40}.pill.bad{color:#ffb3b5;border-color:var(--red);background:#3a1416}
.pill.warn{color:#ffd58a;border-color:#7a5410}.pill.site{color:#ffd58a;border-color:#7a5410}
#banner{border-radius:12px;padding:22px 16px 18px;text-align:center;transition:background .2s;margin-bottom:12px}
#state{font-size:clamp(26px,6vw,46px);font-weight:800;letter-spacing:.04em;line-height:1.1}
#sub{font-size:13px;font-weight:600;margin-top:8px;opacity:.85}
.weak{font-size:11px;padding:1px 6px;border-radius:4px;background:#f76b15;color:#1d0b00;margin-left:6px}
#banner.CLEAR{background:var(--green);color:#04150c}
#banner.CAL{background:var(--amber);color:#1d1300}
#banner.STOP{background:#2a2f38;color:var(--mute)}
#banner.OFF{background:#2a2f38;color:#ffb3b5;border:2px dashed var(--red)}
#banner.DEG{background:#2a2f38;color:var(--amber);border:2px dashed var(--amber)}
#banner.POSS{background:#f76b15;color:#1d0b00}
#banner.ALERT{background:var(--red);color:#fff;animation:pulse 1s infinite}
@keyframes pulse{50%{filter:brightness(1.25)}}
@media (prefers-reduced-motion:reduce){#banner.ALERT{animation:none}}
#warn{background:#3a1416;border:1px solid var(--red);color:#ffb3b5;border-radius:8px;padding:10px 14px;margin-bottom:12px;font-size:13px}
#warn div+div{margin-top:4px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;min-width:0}
.card.bad{border-color:var(--red)}
.card h3{margin:0 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);font-weight:600;display:flex;justify-content:space-between;align-items:center;gap:6px}
.card .big{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums}
.card .big small{font-size:12px;font-weight:500;color:var(--mute)}
.card .kv{font-size:12px;color:var(--mute);margin-top:2px;overflow-wrap:anywhere}
.card .kv b{color:var(--fg);font-weight:600;font-variant-numeric:tabular-nums}
.bar{height:5px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:5px}
.bar i{display:block;height:100%;background:var(--amber)}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;align-items:center}
button{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:8px;
padding:10px 14px;min-height:42px;font:600 13px system-ui,sans-serif;cursor:pointer}
button:hover{border-color:var(--mute)}
button:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
button.primary{background:var(--blue);border-color:var(--blue);color:#fff}
button.on{background:var(--amber);color:#1d1300;border-color:var(--amber)}
button.mark{flex:1 1 150px;min-height:48px;font-size:14px}
button.mark.go{border-color:#1f5c40;color:#7fd6a8}
button.mark.end{border-color:#7a5410;color:#ffd58a}
button:disabled{opacity:.45;cursor:not-allowed}
button.rec{background:#3a1416;border-color:var(--red);color:#ffb3b5}
input.txt{flex:2 1 180px;min-width:0;padding:10px;min-height:42px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--fg);font-size:14px}
.label{color:var(--mute);font-size:12px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:12px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);margin:0 0 10px;font-weight:600}
.tw{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mute);font-weight:500;font-size:12px}
td.src{font-weight:700}
.empty{color:var(--mute);padding:10px 8px}
#policy{font-size:12px;color:var(--mute);margin:-4px 0 12px}
#policy b{color:var(--fg);font-weight:600}
#log{font:12px ui-monospace,monospace;max-height:260px;overflow:auto;color:var(--mute)}
#log div{padding:1px 0}
#log div.d{color:#ffb3b5}
#log div.m{color:#9cc4ff}
#auth{font-size:12px;color:var(--mute);margin-left:auto}
#auth a,#auth button{color:var(--fg);font-size:12px}
#auth button{padding:3px 8px;min-height:0}
.friendly{font-size:11px;padding:1px 6px;border-radius:4px;background:var(--green);color:#04150c;margin-left:6px;font-weight:700}
tr.fr td{opacity:.75}
button.wl{padding:3px 9px;font-size:11px;min-height:0}
#wl div{display:flex;gap:8px;align-items:center;font-size:12px;padding:3px 0;flex-wrap:wrap}
#wl code{background:var(--bg);padding:1px 6px;border-radius:4px}
#wl .k{color:var(--mute);width:80px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin-bottom:6px;align-items:center}
.legend i{display:inline-block;width:22px;height:0;vertical-align:middle;margin-right:6px}
.legend i.s{border-top:2px solid var(--series)}
.legend i.f{border-top:2px dashed var(--floor)}
.spec{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.chart{position:relative;min-width:0}
.chart h4{margin:0 0 2px;font-size:12px;font-weight:600;color:var(--fg)}
.chart h4 span{font-weight:400;color:var(--mute)}
.chart svg{display:block;width:100%;touch-action:pan-y}
.chart text{fill:var(--mute);font:11px system-ui,sans-serif;font-variant-numeric:tabular-nums}
.tip{position:absolute;pointer-events:none;background:#0b0d10;border:1px solid var(--line);border-radius:6px;padding:5px 8px;font-size:11px;color:var(--fg);white-space:nowrap;font-variant-numeric:tabular-nums;z-index:2}
.tip span{color:var(--mute)}
</style></head><body><main>
<header><h1>Dual-Sensor Drone Detector</h1>
<div class="meta"><span id="prof" class="pill">-</span><span>Detector clock <b id="clk">-</b></span><span id="conn" class="pill">connecting</span></div></header>
<div id="banner" class="STOP" role="status" aria-live="polite"><div id="state">CONNECTING…</div><div id="sub"></div></div>
<div id="warn" hidden></div>
<div class="cards" id="health">
<div class="card" id="c-rf"><h3>RF sensor (HackRF) <span class="pill" id="rf-pill">-</span></h3><div class="big" id="rf-big">-</div><div class="kv" id="rf-kv"></div><div id="cal"></div></div>
<div class="card" id="c-wf"><h3>Wi-Fi sensor <span class="pill" id="wf-pill">-</span></h3><div class="big" id="wf-big">-</div><div class="kv" id="wf-kv"></div></div>
<div class="card" id="c-rec"><h3>Recording <span class="pill" id="rec-pill">-</span></h3><div class="big" id="rec-big">-</div><div class="kv" id="rec-kv"></div></div>
<div class="card" id="c-sys"><h3>Unit <span class="pill" id="sys-pill">-</span></h3><div class="big" id="sys-big">-</div><div class="kv" id="sys-kv"></div></div>
</div>
<div class="row" aria-label="Flight log">
<button class="mark go" onclick="mark('drone ON')">MARK: DRONE ON</button>
<button class="mark end" onclick="mark('drone OFF')">MARK: DRONE OFF</button>
<input class="txt" id="marktxt" maxlength="80" placeholder="note, e.g. Tello 50 m pass" aria-label="Flight note" onkeydown="if(event.key==='Enter')noteMark()">
<button onclick="noteMark()">MARK NOTE</button>
<span class="label" id="markmsg"></span></div>
<div class="row">
<button class="primary ctl" onclick="post('start')">START</button>
<button class="ctl" onclick="post('stop')">STOP</button>
<button class="ctl" id="recal" onclick="post('recalibrate')" title="Re-learn the RF noise floor (about 8 s). Do it with drones and controllers OFF.">RECALIBRATE (8s)</button>
<button class="ctl" id="mute" onclick="post('mute')">MUTE BUZZER</button>
<button class="ctl" id="rec" onclick="post('record')" hidden>START RECORDING</button>
<span id="auth"></span>
</div>
<form class="row" id="dlrow" method="post" action="/api/recordings" aria-label="Download recordings" hidden>
<button class="ctl" id="dl" name="which" value="new">DOWNLOAD NEW RECORDINGS</button>
<button class="ctl" id="dlrecent" name="which" value="recent" title="The recordings of the last 30 minutes (whole files, so a little more). Does not count as downloaded.">LAST 30 MIN</button>
<button class="ctl" id="dllast" name="which" value="last" title="The same files as in the last download, in case it got lost">LAST ONE AGAIN</button>
<button class="ctl" name="which" value="all" title="Every recording still on this unit">EVERYTHING</button>
<span class="label" id="dlmsg"></span></form>
<div id="policy"></div>
<section><h2>Active detections</h2><div class="tw"><table>
<thead><tr><th>Source</th><th>Type</th><th>Freq / Channel</th><th>Strength</th><th>Last seen</th><th>Hits</th><th></th></tr></thead>
<tbody id="det"></tbody></table></div></section>
<section id="specsec" hidden><h2>Live spectrum</h2>
<div class="legend"><span><i class="s"></i>Strongest signal, last <span id="specn">20</span> sweeps</span><span><i class="f"></i>Learned noise floor</span><span>dB, uncalibrated · hover or tap for values</span></div>
<div class="spec" id="spec"></div></section>
<section><h2>Event log</h2><div id="log"></div></section>
<section id="wlsec" hidden><h2>Friendly whitelist</h2><div id="wl"></div></section>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pill=(el,cls,txt)=>{el.className='pill '+cls;el.textContent=txt};
const dur=s=>{s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?h+' h '+m+' min':m?m+' min '+(s%60)+' s':s+' s'};
async function post(p,body,method){try{const o={method:method||'POST',credentials:'same-origin'};
 if(body!==undefined){o.body=JSON.stringify(body);o.headers={'Content-Type':'application/json'}}
 const r=await fetch('/api/'+p,o);
 if(r.status===401){location.href='/login';return}
 if(!r.ok){try{const j=await r.json();alert(j.error||('error '+r.status))}catch(e){}}poll()}catch(e){}}
async function mark(label){try{const r=await fetch('/api/mark',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({label})});
 const j=await r.json();$('markmsg').textContent=j.ok?('saved "'+j.label+'"'+(j.recording_offset_s!=null?' at recording +'+j.recording_offset_s+' s':' (not recording)')):'NOT saved';poll()}catch(e){$('markmsg').textContent='NOT saved (no connection)'}}
function noteMark(){mark($('marktxt').value||'mark');$('marktxt').value=''}
let locked=false,lastOk=0,S=null;
document.addEventListener('click',ev=>{const b=ev.target.closest('button[data-wl-add],button[data-wl-del]');if(!b||locked)return;
 if(b.dataset.wlAdd!==undefined){if(confirm('Whitelist '+b.dataset.label+' as a FRIENDLY drone?\nIt will no longer raise the alarm (other drones still will).'))post('whitelist',{key:b.dataset.wlAdd})}
 else{post('whitelist',{kind:b.dataset.kind,value:JSON.parse(b.dataset.value)},'DELETE')}});
function cls(s){return s.startsWith('SENSORS')?'OFF':s.startsWith('DEGRADED')?'DEG':s.startsWith('DRONE')?'ALERT':s.startsWith('POSSIBLE')?'POSS':s.startsWith('CLEAR')?'CLEAR':s.startsWith('CALIB')?'CAL':'STOP'}
function subline(s){const c=cls(s.state),en=s.sensors_enabled||{},both=[en.rf?'RF':'',en.wifi?'Wi-Fi':''].filter(Boolean).join(' + ')||'no sensor';
 return c==='ALERT'?(s.muted?'Buzzer muted until the area clears':'Buzzer sounding'):c==='POSS'?'Unconfirmed signal · buzzer silent':
 c==='CLEAR'?(s.state.includes('FRIENDLY')?'Only whitelisted drones in range':'No drone signals · '+both+' scanning'):
 c==='CAL'?'Learning the noise floor · keep drones and controllers OFF':c==='DEG'?'One sensor is not delivering data · the other still scans':
 c==='OFF'?'The detector is blind · check the HackRF and Wi-Fi adapter':'Sensors stopped · press START'}
async function poll(){
 let s;try{s=await (await fetch('/api/status',{cache:'no-store'})).json()}catch(e){tick();return}
 lastOk=Date.now();S=s;
 $('banner').className=cls(s.state);$('state').textContent=s.state;$('sub').textContent=subline(s);
 $('clk').textContent=s.clock||'-';
 const P=s.policy||{};pill($('prof'),P.profile==='site'?'site':'',(P.name||P.profile||'-').toUpperCase()+' PROFILE');
 const names={hopper:'frequency hoppers',analog_carrier:'analog video carrier',wideband_video:'wideband 5.8 GHz video',drone_wifi:'drone Wi-Fi / Remote ID',wifi_probe:'phones searching for a drone network'};
 const red=Object.keys(names).filter(k=>P[k]==='red').map(k=>names[k]),am=Object.keys(names).filter(k=>P[k]==='amber').map(k=>names[k]);
 $('policy').innerHTML='Buzzer sounds for: <b>'+esc(red.join(', ')||'nothing')+'</b>'+(am.length?' · amber only (silent): '+esc(am.join(', ')):'');
 const m=$('mute');m.className='ctl'+(s.muted?' on':'');m.textContent=s.muted?'UNMUTE BUZZER':'MUTE BUZZER';
 const rc=s.recording,rb=$('rec');rb.hidden=!rc;
 if(rc){rb.className='ctl'+(rc.recording?' rec':'');rb.textContent=rc.recording?'● STOP RECORDING':'START RECORDING'}
 const a=s.auth||{};locked=!!(a.required&&!a.ok);
 document.querySelectorAll('button.ctl,button.wl').forEach(b=>b.disabled=locked);
 const D=s.downloads;$('dlrow').hidden=!D;
 if(D){$('dl').textContent='DOWNLOAD NEW RECORDINGS'+(D.new_files?' ('+(D.new_mb||'under 0.1')+' MB)':'');
  if(D.busy)$('dlrow').querySelectorAll('button').forEach(b=>b.disabled=true);
  $('dlrecent').textContent='LAST 30 MIN'+(D.recent_files?' ('+(D.recent_mb||'under 0.1')+' MB)':'');if(!D.recent_files)$('dlrecent').disabled=true;
  if(!D.new_files)$('dl').disabled=true;if(!D.last_files)$('dllast').disabled=true;
  $('dlmsg').textContent=D.busy?'download running…':D.last_at?'last download '+new Date(D.last_at*1000).toLocaleString():'nothing downloaded yet'}
 $('auth').innerHTML=!a.required?'':locked?'🔒 controls locked · <a href="/login">log in</a>'
   :'🔓 <form method="post" action="/logout" style="display:inline"><button>log out</button></form>';
 const h=s.health||{},sens=s.sensors||[],en=s.sensors_enabled||{};
 // RF card
 const rf=sens.find(x=>x.source==='hackrf'),cal=Object.entries(s.calibration||{}),calib=cal.some(([b,p])=>p<1);
 if(!en.rf){pill($('rf-pill'),'','OFF');$('rf-big').textContent='disabled';$('rf-kv').textContent='';$('cal').innerHTML=''}
 else{const bad=h.rf_stale||(rf&&rf.error);$('c-rf').className='card'+(bad?' bad':'');
  pill($('rf-pill'),!s.running?'':bad?'bad':calib?'warn':'ok',!s.running?'STOPPED':h.rf_stale?'RF STALE':bad?'FAULT':calib?'CALIBRATING':'SCANNING');
  $('rf-big').innerHTML=(h.rf_fps??'-')+' <small>sweeps/s</small>';
  $('rf-kv').innerHTML='last sweep <b>'+(h.seconds_since_last_sweep==null?'never':h.seconds_since_last_sweep+' s')+'</b> ago · each band every <b>'+(h.band_revisit_s??'-')+' s</b><br>'+
   Object.entries(s.rf_frames||{}).map(([k,v])=>esc(k)+' GHz <b>'+v+'</b>').join(' · ')+(rf?'<br>gain LNA '+rf.lna+' / VGA '+rf.vga+' · amp '+(rf.amp?'ON':'off')+(rf.stalls?' · <b>'+rf.stalls+'</b> stalls recovered':''):'');
  $('cal').innerHTML=calib?cal.map(([b,p])=>`<div class="kv">${esc(b)} GHz floor ${p>=1?'learned':Math.round(p*100)+'%'}<div class="bar"><i style="width:${p*100}%"></i></div></div>`).join(''):''}
 // Wi-Fi card
 const wf=sens.find(x=>x.source==='wifi-live');
 if(!en.wifi){pill($('wf-pill'),'','OFF');$('wf-big').textContent='disabled';$('wf-kv').textContent=''}
 else if(!wf){pill($('wf-pill'),'','STOPPED');$('wf-big').textContent='-';$('wf-kv').textContent=''}
 else{const bad=!!wf.error||wf.ready===false,quiet=!!wf.warning;$('c-wf').className='card'+(bad?' bad':'');
  pill($('wf-pill'),bad?'bad':quiet?'warn':'ok',bad?'OFFLINE':quiet?'NO FRAMES':'SNIFFING');
  $('wf-big').innerHTML=(wf.captured??s.wifi_packets)+' <small>frames</small>';
  $('wf-kv').innerHTML='last frame <b>'+(wf.quiet_s==null?'-':wf.quiet_s+' s')+'</b> ago · channel <b>'+(wf.channel??'-')+'</b> of '+wf.channels+'<br>'+esc(wf.interface)+(wf.dropped?' · <b>'+wf.dropped+'</b> dropped':'')+' · 2.4 GHz'+((wf.pruned||[]).some(c=>c>14)?' only (adapter has no 5 GHz)':' + 5 GHz')}
 // Recording card
 if(!rc){pill($('rec-pill'),'','N/A');$('rec-big').textContent='-';$('rec-kv').textContent=''}
 else{pill($('rec-pill'),rc.recording?'bad':'',rc.recording?'● REC':'OFF');
  $('rec-big').innerHTML=rc.total_mb+' <small>/ '+Math.round(rc.max_total_mb)+' MB</small>';
  $('rec-kv').innerHTML=rc.recording?esc(rc.file||'')+'<br>running <b>'+(rc.first_line_epoch?dur(Date.now()/1000-rc.first_line_epoch):'-')+'</b>'+(rc.wifi_frames!=null?' · <b>'+rc.wifi_frames+'</b> Wi-Fi frames':''):'not recording · '+rc.files+' file'+(rc.files===1?'':'s')+' kept'}
 // Unit card
 const hot=h.cpu_temp_c!=null&&h.cpu_temp_c>=80,sb=hot||h.disk_low;$('c-sys').className='card'+(sb?' bad':'');
 pill($('sys-pill'),sb?'bad':'ok',hot?'HOT':h.disk_low?'DISK LOW':'OK');
 $('sys-big').innerHTML=esc(h.cpu_temp||'N/A')+' <small>CPU</small>';
 $('sys-kv').innerHTML='disk <b>'+(h.disk_free_mb==null?'N/A':(h.disk_free_mb/1024).toFixed(1)+' GB ('+h.disk_free_pct+'%)')+'</b> free<br>running for <b>'+dur(s.uptime_s||0)+'</b>';
 const d=s.detections||[];
 $('det').innerHTML=d.length?d.map(x=>{const dt=x.details||{},fr=dt.friendly;
   const badge=fr?` <span class="friendly" title="${esc(dt.friendly_reason)}">FRIENDLY</span>`:dt.indicator==='weak'?' <span class="weak">unconfirmed</span>':'';
   const btn=x.whitelistable?`<button class="wl" data-wl-add="${esc(x.key)}" data-label="${esc(x.type)}"${locked?' disabled':''}>Whitelist</button>`:'';
   return `<tr class="${fr?'fr':''}"><td class="src">${esc(x.source)}</td><td>${esc(x.type)}${badge}</td><td>${esc(x.freq)}</td>`+
   `<td>${x.rssi_dbm==null?'-':x.rssi_dbm+(x.source==='RF'?' dB':' dBm')}</td><td>${x.age_s}s ago</td><td>${x.count}</td><td>${btn}</td></tr>`}).join('')
   :'<tr><td colspan="7" class="empty">No drones detected</td></tr>';
 const W=s.whitelist||{},we=W.entries||{},rows=[];
 const lbl={macs:'MAC',ssids:'SSID',remote_ids:'Remote ID',rf_masks:'RF mask'};
 for(const k of ['macs','ssids','remote_ids','rf_masks'])for(const v of (we[k]||[])){
   const txt=k==='rf_masks'?`${v.band} GHz ${v.center_mhz} ± ${v.half_width_mhz} MHz${v.label?' · '+v.label:''}`:v;
   rows.push(`<div><span class="k">${lbl[k]}</span><code>${esc(txt)}</code><button class="wl" data-wl-del data-kind="${k}" data-value="${esc(JSON.stringify(v))}"${locked?' disabled':''} title="Remove from whitelist">✕ remove</button></div>`)}
 $('wlsec').hidden=!W.enabled;$('wl').innerHTML=rows.join('')||'<div class="k" style="width:auto">No friendly drones. Use the Whitelist button next to a detection.</div>';
 const w=s.errors||[];$('warn').hidden=!w.length;$('warn').innerHTML=w.map(e=>`<div>⚠ ${esc(e)}</div>`).join('');
 $('log').innerHTML=(s.history||[]).map(h=>`<div class="${h.event==='DETECTED'?'d':h.event==='MARK'?'m':''}">${new Date(h.t*1000).toLocaleTimeString()} ${esc(h.event)} [${esc(h.source)}] ${esc(h.type)} @ ${esc(h.freq)}${h.details&&h.details.friendly?' (FRIENDLY)':h.details&&h.details.indicator==='weak'?' (unconfirmed)':''}</div>`).join('')||'<div>No events yet</div>';
 tick();
}
function tick(){const age=lastOk?(Date.now()-lastOk)/1000:1e9;
 if(age>3){pill($('conn'),'bad',lastOk?'NO CONNECTION '+Math.round(age)+' s':'NO CONNECTION');
  $('banner').className='STOP';$('state').textContent='DISCONNECTED';$('sub').textContent='This page cannot reach the detector · the detector itself may still be running'}
 else pill($('conn'),'ok','LIVE')}
// ---- live spectrum: one small chart per band, shared legend, crosshair tooltip ----
let VW=600;const VH=180,ML=34,MR=8,MT=8,MB=20,charts={};
function niceStep(span){const per=VW/span;return per>3?20:per>1.2?50:100}
function drawBand(b){
 let c=charts[b.band];
 if(!c){const div=document.createElement('div');div.className='chart';
  div.innerHTML=`<h4>${esc(b.band)} GHz <span>${b.start_mhz}–${b.stop_mhz} MHz</span></h4><svg height="${VH}" role="img" aria-label="${esc(b.band)} GHz spectrum: strongest recent signal and learned noise floor"></svg><div class="tip" hidden></div>`;
  $('spec').appendChild(div);c=charts[b.band]={div,svg:div.querySelector('svg'),tip:div.querySelector('.tip'),hover:null};
  const mv=ev=>{const r=c.svg.getBoundingClientRect();c.hover=(ev.touches?ev.touches[0].clientX:ev.clientX)-r.left;drawBand(c.data)};
  c.svg.addEventListener('mousemove',mv);c.svg.addEventListener('touchstart',mv,{passive:true});c.svg.addEventListener('touchmove',mv,{passive:true});
  c.svg.addEventListener('mouseleave',()=>{c.hover=null;drawBand(c.data)})}
 VW=Math.max(260,Math.round(c.svg.getBoundingClientRect().width)||600);c.svg.setAttribute('viewBox','0 0 '+VW+' '+VH);
 c.data=b;const pk=b.peak||[],fl=b.floor||[],n=Math.max(pk.length,fl.length);if(!n){c.svg.innerHTML='';return}
 const vals=pk.concat(fl).filter(v=>v!=null);let lo=Math.floor((Math.min(...vals)-3)/10)*10,hi=Math.ceil((Math.max(...vals)+3)/10)*10;if(hi-lo<30)hi=lo+30;
 const X=i=>ML+(i+.5)/n*(VW-ML-MR),Y=v=>MT+(hi-v)/(hi-lo)*(VH-MT-MB);
 const path=a=>{let d='',pen=false;a.forEach((v,i)=>{if(v==null){pen=false;return}d+=(pen?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1);pen=true});return d};
 let g='';
 for(let v=lo;v<=hi;v+=10)g+=`<line x1="${ML}" x2="${VW-MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)" stroke-width="1"/><text x="${ML-5}" y="${Y(v)+3}" text-anchor="end">${v}</text>`;
 const st=niceStep(b.stop_mhz-b.start_mhz);
 for(let f=Math.ceil(b.start_mhz/st)*st;f<=b.stop_mhz;f+=st){const x=ML+(f-b.start_mhz)/(b.stop_mhz-b.start_mhz)*(VW-ML-MR);g+=`<text x="${x}" y="${VH-5}" text-anchor="middle">${f}</text>`}
 // active RF detections in this band: a marker at their centre (state colours, labelled in the table above)
 for(const d of ((S&&S.detections)||[])){const dt=d.details||{};if(d.source!=='RF'||String(dt.band)!==String(b.band)||dt.center_mhz==null)continue;
  const x=ML+(dt.center_mhz-b.start_mhz)/(b.stop_mhz-b.start_mhz)*(VW-ML-MR),col=dt.friendly?'var(--green)':dt.indicator==='weak'?'#f76b15':'var(--red)';
  g+=`<line x1="${x}" x2="${x}" y1="${MT}" y2="${VH-MB}" stroke="${col}" stroke-width="1.5" opacity=".8"/><path d="M${x-4} ${MT}h8l-4 6z" fill="${col}"/>`}
 g+=`<path d="${path(fl)}" fill="none" stroke="var(--floor)" stroke-width="1.5" stroke-dasharray="4 3" stroke-linejoin="round"/>`;
 g+=`<path d="${path(pk)}" fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
 if(c.hover!=null&&c.hover>=ML&&c.hover<=VW-MR){const i=Math.min(n-1,Math.max(0,Math.floor((c.hover-ML)/(VW-ML-MR)*n))),x=X(i);
  g+=`<line x1="${x}" x2="${x}" y1="${MT}" y2="${VH-MB}" stroke="var(--mute)" stroke-width="1"/>`;
  if(pk[i]!=null)g+=`<circle cx="${x}" cy="${Y(pk[i])}" r="4" fill="var(--series)" stroke="var(--panel)" stroke-width="2"/>`;
  const f=(b.start_mhz+(i+.5)*b.bin_mhz).toFixed(1),ex=pk[i]!=null&&fl[i]!=null?(pk[i]-fl[i]).toFixed(1):null;
  c.tip.hidden=false;c.tip.innerHTML=`<b>${f} MHz</b><br><span>signal</span> ${pk[i]??'-'} dB<br><span>floor</span> ${fl[i]??'-'} dB`+(ex!=null?`<br><span>above floor</span> ${ex>0?'+':''}${ex} dB`:'');
  const fx=x/VW*100;c.tip.style.top='22px';c.tip.style.left=fx<60?'calc('+fx+'% + 10px)':'';c.tip.style.right=fx<60?'':'calc('+(100-fx)+'% + 10px)'}
 else c.tip.hidden=true;
 c.svg.innerHTML=g}
async function pollSpec(){if(document.hidden)return;let j;try{j=await (await fetch('/api/spectrum',{cache:'no-store'})).json()}catch(e){return}
 const bs=(j.bands||[]).filter(b=>b.peak);$('specsec').hidden=!bs.length;if(bs.length)$('specn').textContent=bs[0].sweeps;bs.forEach(drawBand)}
setInterval(poll,500);setInterval(tick,1000);setInterval(pollSpec,1000);poll();pollSpec();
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
            elif path == "/api/spectrum":
                self._json(ctrl.spectrum())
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
            if path == "/api/mark":          # harmless, and the pilot on site has no token
                payload = self._json_body(body) or {}
                self._json(ctrl.mark(payload.get("label")))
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
            elif path == "/api/recordings":
                self._send_recordings((parse_qs(body.decode("utf-8", "replace")).get("which") or ["new"])[0])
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

        def _send_recordings(self, which: str) -> None:
            """Stream the bundle.  It counts as downloaded only if all of it was sent."""
            store = ctrl.downloads
            try:
                bundle = store.open(which)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            except Busy as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            if bundle is None:
                self._json({"ok": False, "error": "nothing to download"}, 409)
                return
            sent = False
            try:
                self.connection.settimeout(DOWNLOAD_STALL_S)     # a vanished phone must not block the next try
                self.send_response(200)
                self.send_header("Content-Type", "application/x-tar")
                self.send_header("Content-Length", str(bundle.length))
                self.send_header("Content-Disposition", f'attachment; filename="{bundle.name}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                bundle.write_to(self.wfile)
                self.wfile.flush()
                sent = True
            except OSError as exc:
                self.close_connection = True
                print(f"[download] not completed, will be offered again: {exc}", flush=True)
            finally:
                store.finish(bundle, which, sent)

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
