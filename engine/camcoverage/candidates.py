"""Where a camera could be mounted (Kim et al. 2019 Eq. 5: an installable spot needs a structure, power and a data
link). Spots come from the digital twin (building walls and roofs, poles and masts already standing), from the site fence
line (new poles) and from spots the supervisor adds (poles, site cabins, crane masts) with what is known about them.
Existing cameras are not spots: they are assets of the inventory (inventory.py) that the optimizer keeps or re-aims.
A spot without confirmed power and network is an UNVERIFIED candidate: it is shown, never presented as installable.
"""
import json

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform as stx

PROTECTION = 'outdoor housing (IP66 or better) with sun shield: dust and heat'


def _feas(structure: str, power='unknown', network='unknown', access='unknown') -> dict:
    ok = structure in ('yes', 'existing camera') and power == 'yes' and network == 'yes'
    return {'structure': structure, 'power': power, 'network': network, 'access': access,
            'status': 'verified' if ok else 'unverified', 'protection': PROTECTION}


def existing_cameras(folder, site) -> list[dict]:  # kept for the camera page of Agent 1; the coverage plan uses inventory.py
    """Auto-calibrated cameras (workload/cameras.json, method 'auto'): position, view direction and lens from the pose."""
    p = folder / 'workload' / 'cameras.json'
    cams = json.loads(p.read_text()) if p.exists() else {}
    scene = folder / 'workload' / 'scene_points.npz'
    origin = np.load(scene, allow_pickle=False)['origin'] if scene.exists() else np.zeros(3)
    out = []
    for cid, c in cams.items():
        if c.get('method') != 'auto' or 'pose' not in c:
            continue
        pose = c['pose']
        R, t, K = np.array(pose['R'], float), np.array(pose['t'], float), np.array(pose['K'], float)
        C = -R.T @ t + origin
        w, h = (c.get('size') or pose.get('size') or [1920, 1080])[:2]
        fwd, right, down = R[2], R[0], R[1]  # OpenCV camera axes in site coordinates
        out.append({'id': cid, 'xyz': C.tolist(), 'axes': np.stack([fwd, right, -down]),
                    'lens': {'key': 'calibrated', 'name': f'{cid} (calibrated)', 'width_px': int(w), 'height_px': int(h),
                             'hfov': float(np.degrees(2 * np.arctan(w / (2 * K[0, 0])))), 'vfov': float(np.degrees(2 * np.arctan(h / (2 * K[1, 1])))),
                             'price': 0}})
    return out


def generate(site, cfg, mounts: list | None = None, zones: dict | None = None) -> list[dict]:
    x0, y0, res, (nx, ny) = site.ground_xy
    g, s = site.space.ground, site.surface
    lo, hi = cfg['mount_min_h'], cfg['mount_max_h']
    spots = []

    def add(x, y, z_ground, h, kind, feas, label, group=None):
        spots.append({'x': float(x), 'y': float(y), 'z': float(z_ground + h), 'heightM': round(float(h), 1), 'kind': kind,
                      'cost': float(cfg['cost'].get(kind, 0)), 'feasibility': feas, 'label': label, 'group': group})

    # building walls / roof edges: outside next to a building cell, at roof height + 1 m (capped at mount_max_h)
    b = site.building
    edge = b & ~(np.roll(b, 1, 0) & np.roll(b, -1, 0) & np.roll(b, 1, 1) & np.roll(b, -1, 1))
    taken = set()
    for i, j in np.argwhere(edge):
        key = (int((x0 + i * res) // cfg['structure_spacing_m']), int((y0 + j * res) // cfg['structure_spacing_m']))
        if key in taken:
            continue
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, c = i + di, j + dj
            if 0 <= a < nx and 0 <= c < ny and not b[a, c]:
                h = min(s[i, j] - g[a, c] + 1.0, hi)
                if h >= lo:
                    taken.add(key)
                    add(x0 + (a + 0.5 - 0.5 * di) * res, y0 + (c + 0.5 - 0.5 * dj) * res, g[a, c], h, 'structure',
                        _feas('yes'), 'building wall / roof edge')
                break
    # fence line: new poles along the site boundary
    ring = site.boundary.exterior
    for k, d in enumerate(np.arange(0, ring.length, cfg['fence_spacing_m'])):
        p = ring.interpolate(d)
        zg = float(site.space.ground_at(p.x, p.y))
        for h in cfg['pole_heights_m']:
            add(p.x, p.y, zg, h, 'pole', _feas('new pole needed'), f'new pole on the site fence ({h:g} m)', group=f'fence-{k}')
    # poles / masts / lamp posts already standing: tall, thin objects of the surface model (not a building, not a tree)
    from scipy import ndimage
    tall = ((s - g) >= cfg['pole_min_h']) & ~b
    if getattr(site, 'trees', None) is not None:
        tall &= ~site.trees
    lab, k = ndimage.label(tall)
    for i in range(1, k + 1):
        m = lab == i
        if m.sum() * res * res > cfg['pole_max_m2']:
            continue
        ii, jj = np.argwhere(m).T
        top = int(np.argmax(s[ii, jj]))
        a, c = ii[top], jj[top]
        h = min(float(s[a, c] - g[a, c]) - 0.5, hi)
        if h >= lo:
            add(x0 + (a + 0.5) * res, y0 + (c + 0.5) * res, g[a, c], h, 'mast', _feas('likely (from the 3D model)'),
                f'pole or mast in the 3D model ({h:.0f} m): check it can carry a camera')
    # only structures on or next to the site (a neighbour's building is not ours to drill)
    near = site.boundary.buffer(cfg['structure_outside_m'])
    spots = [p for p in spots if p['kind'] == 'pole' or near.contains(Point(p['x'], p['y']))]
    # spots added by the supervisor
    if mounts:
        to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
        for m in mounts:
            x, y = to.transform(m['lon'], m['lat'])
            kind = 'crane' if m.get('kind') == 'crane' else 'user'  # a spot the supervisor adds already exists: mounting cost only
            add(x, y, float(site.space.ground_at(x, y)), float(m.get('heightM') or 6), kind,
                _feas('yes', m.get('power', 'unknown'), m.get('network', 'unknown'), m.get('access', 'unknown')), m.get('name') or 'added spot')
            spots[-1]['userId'] = m.get('id')
    # keep-out zones (machinery, crane swing): no spot closer than keepout_m
    if zones:
        to = Transformer.from_crs('EPSG:4326', site.crs, always_xy=True)
        keep = [stx(lambda x, y, z=None: to.transform(x, y), shape(z['geometry'])).buffer(cfg['keepout_m'])
                for z in zones.get('zones') or [] if z.get('class') == 'keepout']
        spots = [p for p in spots if not any(k.contains(Point(p['x'], p['y'])) for k in keep)]
    if cfg['verified_only']:
        spots = [p for p in spots if p['feasibility']['status'] == 'verified']
    for i, p in enumerate(spots):
        p['id'] = i
    return spots
