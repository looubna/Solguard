"""B4 real annotation workflow: two independent HUMAN annotators label 100 random points of a site orthophoto; a
reviewer resolves the disagreements; the B4 validator then compares SOLGUARD's material maps with the result.

  cd engine && .venv/bin/python ../tools/twinval/b4_annotate.py site-8f0a-july-replay      -> http://127.0.0.1:8771

Runs on this computer only (127.0.0.1). Session folder engine/data/eval/b4/<site>/ holds product/ (links to the site's
ortho.tif, materials_auto.tif, materials.tif), points.json (fixed seed), annotations/<name>.json, resolutions.json,
results/. Independence: an annotator only ever receives the image chips and their own labels, in their own random
order; the map's prediction is never shown; nobody sees another annotator's labels until both have submitted, and
then only the reviewer (who must be a third person) sees the disagreements. Every label keeps its time and history;
after 'Submit' an annotator's labels are locked. All files say "simulated": false.
"""
import hashlib
import json
import random
import re
import sys
import datetime as dt
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))
from twinval import b4_materials as B, common as C  # noqa: E402

NAME = re.compile(r'^[A-Za-z][A-Za-z0-9 ._-]{0,39}$')
CHIP_M = 6.0           # chip width on the ground (metres); a second, wider view gives context
SITE = SESSION = None


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def key(name):
    return name.strip().lower().replace(' ', '_')


def setup(site: str) -> Path:
    src = ROOT / 'engine' / 'data' / 'analyses' / site
    ses = ROOT / 'engine' / 'data' / 'eval' / 'b4' / site
    prod = ses / 'product'
    prod.mkdir(parents=True, exist_ok=True)
    for f in ('ortho.tif', 'materials_auto.tif', 'materials.tif'):
        if not (src / f).exists():
            raise SystemExit(f'{src / f} missing')
        if not (prod / f).exists():
            (prod / f).symlink_to(src / f)
    if not (ses / 'points.json').exists():
        cfg = C.DEFAULTS['b4']
        pts = B.sample_points(prod, cfg['n_points'], cfg['seed'])
        (ses / 'points.json').write_text(json.dumps(pts, indent=1))
        (ses / 'session.json').write_text(json.dumps({'site': site, 'created': now(), 'n_points': cfg['n_points'], 'seed': cfg['seed'],
                                                      'classes': B.TEST_CLASSES, 'validation_type': 'real-world'}, indent=1))
    (ses / 'annotations').mkdir(exist_ok=True)
    return ses


def points():
    return json.loads((SESSION / 'points.json').read_text())


def ann_file(name):
    return SESSION / 'annotations' / f'{key(name)}.json'


def load(name):
    f = ann_file(name)
    return json.loads(f.read_text()) if f.exists() else {'annotator': name, 'simulated': False, 'submitted_at': None,
                                                          'labels': {}, 'history': []}


def save(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def all_anns():
    return [json.loads(f.read_text()) for f in sorted((SESSION / 'annotations').glob('*.json'))]


def order(name):
    ids = [p['id'] for p in points()]
    random.Random(int(hashlib.sha256(key(name).encode()).hexdigest()[:12], 16)).shuffle(ids)
    return ids


def chip(pid: str, wide: bool) -> bytes:
    import cv2
    import rasterio
    from rasterio.windows import from_bounds
    p = next(q for q in points() if q['id'] == pid)
    half = CHIP_M * (4 if wide else 1) / 2
    with rasterio.open(SESSION / 'product' / 'ortho.tif') as s:
        w = from_bounds(p['E'] - half, p['N'] - half, p['E'] + half, p['N'] + half, s.transform)
        a = s.read([1, 2, 3], window=w, boundless=True, fill_value=0, out_shape=(3, 320, 320))
    img = np.ascontiguousarray(a.transpose(1, 2, 0)[:, :, ::-1])
    c = 160
    col = (0, 255, 255)
    r = 10 if not wide else 4
    cv2.circle(img, (c, c), r, (0, 0, 0), 3)
    cv2.circle(img, (c, c), r, col, 1)
    for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.line(img, (c + d[0] * (r + 4), c + d[1] * (r + 4)), (c + d[0] * (r + 16), c + d[1] * (r + 16)), col, 2)
    return cv2.imencode('.png', img)[1].tobytes()


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOLGUARD B4 annotation</title><style>
:root{--bg:#0f1115;--card:#181b22;--fg:#e8eaed;--mut:#9aa0a6;--acc:#f5a623;--line:#2a2f3a}
body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}main{max-width:900px;margin:auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0}
button{background:#232833;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px 14px;font:inherit;cursor:pointer;margin:4px}
button.on{background:var(--acc);color:#111;border-color:var(--acc)}button:disabled{opacity:.4;cursor:default}
input{background:#232833;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px;font:inherit}
.imgs{display:flex;gap:12px;flex-wrap:wrap}.imgs img{width:320px;max-width:100%;border-radius:8px}.mut{color:var(--mut)}
.bar{height:6px;background:var(--line);border-radius:3px}.bar i{display:block;height:6px;background:var(--acc);border-radius:3px}
</style></head><body><main id=app></main><script>
const C=%CLASSES%, app=document.getElementById('app'), q=new URLSearchParams(location.search);
const who=q.get('who'), mode=q.get('mode')||'label';
const j=(u,b)=>fetch(u,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{}).then(r=>r.json());
function start(){app.innerHTML=`<h2>B4 material annotation</h2><div class=card><p>Real-world reference labels for SOLGUARD's material map.
Label what the surface under the yellow circle is. Work alone: do not discuss points with the other annotator.</p>
<p><input id=n placeholder="Your name"> <button onclick="go('label')">Annotate</button> <button onclick="go('review')">Review disagreements</button></p>
<p class=mut id=st></p></div>`;j('/api/status').then(s=>st.textContent=s.text)}
function go(m){const n=document.getElementById('n').value.trim();if(n)location.search='?who='+encodeURIComponent(n)+'&mode='+m}
let S,i=0;
async function label(){S=await j('/api/mine?who='+encodeURIComponent(who));if(S.error){app.innerHTML='<p>'+S.error+'</p>';return}
 i=Math.max(0,S.order.findIndex(p=>!S.labels[p]));if(i<0)i=0;show()}
function show(){const pid=S.order[i],done=Object.keys(S.labels).length,lock=!!S.submitted_at;
 app.innerHTML=`<h3>${who} — point ${i+1} of ${S.order.length} <span class=mut>(${done} labelled${lock?', submitted and locked':''})</span></h3>
 <div class=bar><i style="width:${100*done/S.order.length}%"></i></div><div class=card><div class=imgs>
 <img src="/chip/${pid}.png" alt="close view"><img src="/chip/${pid}.png?wide=1" alt="wider view"></div>
 <p class=mut>Left: ${%CHIP%} m across. Right: 4 × wider, for context.</p>
 <div>${C.map(c=>`<button ${lock?'disabled':''} class="${S.labels[pid]==c?'on':''}" onclick="put('${pid}','${c}')">${c}</button>`).join('')}</div>
 <p><button onclick="mv(-1)">← Back</button><button onclick="mv(1)">Next →</button>
 ${done==S.order.length&&!lock?'<button class=on onclick="sub()">Submit all labels (locks them)</button>':''}</p></div>`}
function mv(d){i=Math.min(S.order.length-1,Math.max(0,i+d));show()}
async function put(pid,c){const r=await j('/api/label',{who,pid,label:c});if(r.error){alert(r.error);return}S.labels[pid]=c;
 if(i<S.order.length-1)i++;show()}
async function sub(){const r=await j('/api/submit',{who});if(r.error){app.insertAdjacentHTML('beforeend','<p>'+r.error+'</p>');return}S.submitted_at=r.submitted_at;show()}
async function review(){const R=await j('/api/disputes?who='+encodeURIComponent(who));if(R.error){app.innerHTML='<div class=card>'+R.error+'</div>';return}
 app.innerHTML=`<h3>Review — ${R.items.length} disagreements between ${R.annotators.join(' and ')}</h3>`+R.items.map(d=>`<div class=card>
 <div class=imgs><img src="/chip/${d.id}.png"><img src="/chip/${d.id}.png?wide=1"></div>
 <p>${R.annotators[0]}: <b>${d.a}</b> · ${R.annotators[1]}: <b>${d.b}</b></p>
 <div>${C.map(c=>`<button class="${d.res==c?'on':''}" onclick="res('${d.id}','${c}',this)">${c}</button>`).join('')}</div></div>`).join('')
 +`<div class=card><button class=on onclick="run()">Run B4 validation</button><pre id=out class=mut></pre></div>`}
async function res(id,c,b){const r=await j('/api/resolve',{who,pid:id,label:c});if(r.error){alert(r.error);return}
 [...b.parentNode.children].forEach(x=>x.classList.toggle('on',x==b))}
async function run(){const r=await j('/api/run',{who});out.textContent=JSON.stringify(r,null,1)}
!who?start():mode=='review'?review():label();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == '/':
            page = PAGE.replace('%CLASSES%', json.dumps(B.TEST_CLASSES)).replace('${%CHIP%}', f'{CHIP_M:g}')
            return self._send(200, page.encode(), 'text/html; charset=utf-8')
        m = re.match(r'^/chip/(P\d{3})\.png$', u.path)
        if m:
            return self._send(200, chip(m.group(1), qs.get('wide') == '1'), 'image/png')
        if u.path == '/api/status':
            a = all_anns()
            txt = f'{SITE}: {len(points())} points. ' + ('; '.join(f"{x['annotator']}: {len(x['labels'])} labelled"
                                                                   f"{' (submitted)' if x.get('submitted_at') else ''}" for x in a) or 'no annotations yet')
            return self._send(200, {'text': txt})          # counts only, never labels
        if u.path == '/api/mine':
            who = qs.get('who', '')
            if not NAME.match(who):
                return self._send(400, {'error': 'name: letters, digits, space . _ - (max 40)'})
            a = load(who)
            return self._send(200, {'order': order(who), 'labels': {k: v['label'] for k, v in a['labels'].items()},
                                    'submitted_at': a.get('submitted_at')})
        if u.path == '/api/disputes':
            who = qs.get('who', '')
            sub = [a for a in all_anns() if a.get('submitted_at')]
            if len(sub) < 2:
                return self._send(200, {'error': 'Review opens when two annotators have submitted.'})
            A, Bb = sub[0], sub[1]
            if key(who) in (key(A['annotator']), key(Bb['annotator'])):
                return self._send(200, {'error': 'The reviewer must be a third person, not one of the annotators.'})
            res = self._res()
            items = [{'id': p['id'], 'a': A['labels'][p['id']]['label'], 'b': Bb['labels'][p['id']]['label'],
                      'res': res.get(p['id'], {}).get('label')} for p in points()
                     if p['id'] in A['labels'] and p['id'] in Bb['labels'] and A['labels'][p['id']]['label'] != Bb['labels'][p['id']]['label']]
            return self._send(200, {'annotators': [A['annotator'], Bb['annotator']], 'items': items})
        return self._send(404, {'error': 'not found'})

    def _res(self):
        f = SESSION / 'resolutions.json'
        return json.loads(f.read_text()) if f.exists() else {}

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
        who = str(b.get('who', ''))
        if not NAME.match(who):
            return self._send(400, {'error': 'bad name'})
        ids = {p['id'] for p in points()}
        if self.path == '/api/label':
            if b.get('pid') not in ids or b.get('label') not in B.TEST_CLASSES:
                return self._send(400, {'error': 'unknown point or class'})
            a = load(who)
            if a.get('submitted_at'):
                return self._send(409, {'error': 'already submitted: labels are locked'})
            t = now()
            old = a['labels'].get(b['pid'])
            a['history'].append({'pid': b['pid'], 'from': old['label'] if old else None, 'to': b['label'], 'at': t})
            a['labels'][b['pid']] = {'label': b['label'], 'at': t}
            save(ann_file(who), a)
            return self._send(200, {'ok': True})
        if self.path == '/api/submit':
            a = load(who)
            if len(a['labels']) < len(ids):
                return self._send(409, {'error': f"{len(ids) - len(a['labels'])} points still unlabelled"})
            a['submitted_at'] = a.get('submitted_at') or now()
            save(ann_file(who), a)
            return self._send(200, {'submitted_at': a['submitted_at']})
        if self.path == '/api/resolve':
            sub = [x for x in all_anns() if x.get('submitted_at')]
            if len(sub) < 2 or key(who) in (key(sub[0]['annotator']), key(sub[1]['annotator'])):
                return self._send(403, {'error': 'review needs two submitted annotators and a third-person reviewer'})
            if b.get('pid') not in ids or b.get('label') not in B.TEST_CLASSES:
                return self._send(400, {'error': 'unknown point or class'})
            res = self._res()
            res[b['pid']] = {'label': b['label'], 'reviewer': who, 'simulated': False, 'at': now()}
            save(SESSION / 'resolutions.json', res)
            return self._send(200, {'ok': True})
        if self.path == '/api/run':
            run = B.run(SESSION, {'id': f'{SITE}-b4', 'site': SITE, 'validation_type': 'real-world'})
            f = C.save_run(run, SESSION / 'results')
            return self._send(200, {'verdict': run['verdict'], 'rules': [(r['rule'], r['status'], r['why']) for r in run['rules']],
                                    'saved': str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), 'warnings': run['warnings']})
        return self._send(404, {'error': 'not found'})


if __name__ == '__main__':
    SITE = sys.argv[1] if len(sys.argv) > 1 else 'site-8f0a-july-replay'
    SESSION = setup(SITE)
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8771
    print(f'B4 annotation for {SITE}: http://127.0.0.1:{port}  (this computer only)')
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
