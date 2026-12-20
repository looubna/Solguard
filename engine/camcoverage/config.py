"""Camera Coverage Optimization: settings, camera lenses, weights. Every number here is configurable per run (the
dashboard sends overrides); defaults say where they come from.
"""
from copy import deepcopy

# Typical fixed outdoor IP cameras. These are typical datasheet values, not a recommendation of a product: check the
# real camera's datasheet (resolution and horizontal / vertical field of view) and edit them.
LENSES = {
    'wide-4mp':   {'type': 'fixed', 'name': '4 MP, 2.8 mm (wide)',  'width_px': 2560, 'height_px': 1440, 'hfov': 100.0, 'vfov': 54.0, 'price': 350, 'night': 'yes'},
    'mid-4mp':    {'type': 'fixed', 'name': '4 MP, 4 mm',           'width_px': 2560, 'height_px': 1440, 'hfov': 84.0,  'vfov': 45.0, 'price': 350, 'night': 'yes'},
    'mid-8mp':    {'type': 'fixed', 'name': '8 MP (4K), 4 mm',      'width_px': 3840, 'height_px': 2160, 'hfov': 86.0,  'vfov': 46.0, 'price': 550, 'night': 'yes'},
    'tele-4mp':   {'type': 'fixed', 'name': '4 MP, 6 mm',           'width_px': 2560, 'height_px': 1440, 'hfov': 54.0,  'vfov': 30.0, 'price': 380, 'night': 'yes'},
    'tele-8mp':   {'type': 'fixed', 'name': '8 MP (4K), 8 mm',      'width_px': 3840, 'height_px': 2160, 'hfov': 45.0,  'vfov': 25.0, 'price': 600, 'night': 'yes'},
    # PTZ: one preset at a time (no patrol is counted as coverage). Optical zoom z narrows the view: tan(fov/2) / z.
    'ptz-4mp-25x': {'type': 'ptz', 'name': 'PTZ 4 MP, 25x optical zoom', 'width_px': 2560, 'height_px': 1440, 'hfov': 58.0, 'vfov': 34.0,
                    'zoom': 25, 'zoom_steps': [1, 2, 4], 'price': 1800, 'night': 'yes'},
    # panoramic: several sensors stitched to one cylindrical image (pixels spread evenly over the angle)
    'pano-180-16mp': {'type': 'panoramic', 'projection': 'cylindrical', 'name': 'Panoramic 180°, 16 MP (4 sensors)', 'width_px': 7680,
                      'height_px': 2160, 'hfov': 180.0, 'vfov': 50.0, 'price': 1500, 'night': 'yes'},
}
PRICE_NOTE = 'Typical list prices (USD) and installation costs, not quotes: replace them with your supplier\'s.'

DEFAULTS = {
    'lens': 'mid-8mp',
    # camera types the optimizer may install (keys of LENSES)
    'lenses': ['wide-4mp', 'mid-8mp', 'tele-8mp', 'ptz-4mp-25x', 'pano-180-16mp'],
    # pixel density on a person (IEC 62676-4 "DORI": detection 25 px/m, observation 62.5 px/m). Detection = a worker
    # can be found; observation is used here as the minimum for recognizing what the worker is doing. Estimates, not
    # tested with SOLGUARD's own detector on site footage.
    'detect_ppm': 25.0,
    'recognize_ppm': 62.5,
    # activity recognition (Agent 1 runs a top-down pose model on each worker): whole body in view at the observation
    # density (62.5 px/m: about 106 px for a 1.7 m worker; RTMPose kept its COCO keypoint accuracy down to ~64 px tall
    # people, measured on Agent 1's own evaluation) and a view not steeper than this below the horizon (looking straight
    # down hides arms and legs behind head and shoulders). The angle is an estimate, not measured on site footage.
    'activity_max_depression_deg': 60.0,
    'max_range_m': 120.0,          # geometric limit of a view (beyond: never counted)
    # target grid: a worker standing on each cell; ankle, torso, head heights above the terrain
    'cell_m': 1.0,
    'person_heights_m': [0.2, 1.0, 1.6],
    'voxel_m': 1.0,                # obstacle grid (point cloud / surface model)
    'trees_block': True,
    'roof_targets': False,         # also targets on roofs / slabs (workers on structures)
    # candidate mounting spots
    'mount_min_h': 3.0, 'mount_max_h': 25.0,
    'structure_spacing_m': 10.0, 'structure_outside_m': 10.0, 'fence_spacing_m': 15.0, 'pole_heights_m': [6.0, 9.0],
    'pan_step_deg': 15.0, 'tilts_deg': [15.0, 25.0, 35.0],
    'verified_only': False,
    'keepout_m': 5.0,              # spots this close to a drawn machinery / keep-out zone are dropped
    # cost (Kim et al. 2019 Eq. 2: unit price x number + installation cost per spot)
    'cost': {'existing': 0, 'structure': 150, 'crane': 300, 'pole': 800, 'user': 150, 'mast': 200},
    'reorient_cost': 80,           # technician visit to re-aim an existing camera on its bracket (motorized PTZ: 0)
    'budget': None,                # Kim Eq. 3 (None = no limit): new cameras + installation + re-aiming
    'max_cameras': None,           # at most this many NEW cameras (None = as many as the requirements need)
    # what each priority class must get (share of its weight): high = heat + workers -> activity recognizable for Agent 1
    'requirements': {'high': {'level': 'recognize', 'share': 0.95}, 'medium': {'level': 'detect', 'share': 0.80}},
    'pole_min_h': 4.0,             # existing poles / masts found in the 3D model: at least this tall, at most pole_max_m2
    'pole_max_m2': 4.0,
    # MILP (scipy / HiGHS): time limit per phase, relative gap; tie-break cost per camera and overlap weight
    'solver': {'time_limit_s': 120, 'mip_rel_gap': 0.0, 'count_cost': 1.0, 'cost_slack': 0.0, 'overlap_weight': 0.1,
               'baselines': True, 'phase4_stride': 3, 'coverage_slack': 0.01},
    'min_critical_coverage': None, # Kim Eq. 4 style minimum, on high-priority zones only (0..1)
    # priority (weights per class; layers are separate inputs)
    'class_weight': {'high': 5.0, 'medium': 2.0, 'normal': 1.0},
    'heat_utci_c': 32.0,           # UTCI "strong heat stress" lower bound
    'heat_hours_share': 0.3,       # a cell is heat-exposed when this share of work hours is at or above heat_utci_c
    'work_hours': [7, 18],
    'heavy_met': 4.0,              # MET at or above: heavy work (workload layer)
    'presence_min': 0.05,          # normalized presence above which workers are "often there"
    'poi_sigma_m': 8.0,            # Kim et al. 2019: Gaussian weight around points of interest
    # confirmed site work areas (areas.py): monitoring priority per kind (high | medium | normal)
    'area_priority': {'excavation': 'high', 'loading': 'high', 'work': 'medium', 'storage': 'medium', 'road': 'medium'},
    # objective J = a*Cw - b*N - g*O - d*K - l*B (+ m*double coverage on high zones, SOLGUARD addition)
    'objective': {'alpha': 1.0, 'beta': 0.02, 'gamma': 0.1, 'delta': 0.05, 'lambda': 0.5, 'mu': 0.05},
    'coverage_level': 'detect',    # which level counts in Cw: geometric | detect | recognize
    # genetic algorithm (Kim et al. 2019): 5 % elite, 80 % crossover / 20 % mutation, stop after 50 unchanged or 100 generations
    'ga': {'population': 60, 'elite': 0.05, 'crossover': 0.8, 'generations': 100, 'stall': 50, 'seeds': [1, 2, 3]},
}


def merged(over: dict | None = None) -> dict:
    """Defaults with a run's overrides (one level deep for the nested dicts)."""
    c = deepcopy(DEFAULTS)
    for k, v in (over or {}).items():
        if k not in c:
            continue
        if isinstance(c[k], dict) and isinstance(v, dict):
            c[k].update({kk: vv for kk, vv in v.items() if kk in c[k]})
        else:
            c[k] = v
    return c


def lens(cfg: dict, key: str | None = None) -> dict:
    k = key or cfg['lens']
    return {'key': k, **LENSES[k]} if k in LENSES else {'key': 'custom', **k} if isinstance(k, dict) else {'key': cfg['lens'], **LENSES[cfg['lens']]}


def zoomed(ln: dict, z: float) -> dict:
    """The same camera at optical zoom z (pinhole: the focal length is z times longer)."""
    if z == 1:
        return dict(ln)
    import math
    f = lambda a: math.degrees(2 * math.atan(math.tan(math.radians(a) / 2) / z))
    return {**ln, 'key': f"{ln.get('key', 'cam')}@{z:g}x", 'name': f"{ln['name']} at {z:g}x", 'hfov': round(f(ln['hfov']), 2),
            'vfov': round(f(ln['vfov']), 2), 'zoomAt': z}
