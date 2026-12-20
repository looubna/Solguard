"""Let 'UMEP for processing' 3.0 load in the official macOS QGIS app.

The signed QGIS app refuses compiled libraries signed by others (numba/llvmlite, pydantic-core), so the plugin's
start-up check (`import supy, numba, ...`) and its URock / SUEWS modules fail, and the whole UMEP provider with them.
This patch only makes those optional parts skip themselves; SOLWEIG, Sky View Factor, Wall Height and Aspect, DSM
Generator and the other tools are unchanged. Idempotent; re-run after updating the plugin.
Usage: python3 tools/patch_umep.py
"""
import os
import re
from pathlib import Path

PLUGIN = Path(os.environ.get('UMEP_PLUGIN_DIR', Path.home() / 'Library/Application Support/QGIS/QGIS4/profiles/default/python/plugins/processing_umep'))
MARK = '# patched by site-heat-dashboard tools/patch_umep.py'
OPTIONAL = ('urock', 'suews', 'copernicusera5', 'uwg', 'target')  # modules needing the blocked or extra libraries


def patch_init():
    p = PLUGIN / '__init__.py'
    s = p.read_text()
    if MARK in s:
        return False
    s = re.sub(r'^import (supy as sp|numba|jaydebeapi|rioxarray|yaml|pydantic)\s*$',
               lambda m: f'try:\n    import {m.group(1)}\nexcept Exception:  {MARK}\n    pass', s, flags=re.M)
    p.write_text(s)
    return True


def patch_provider():
    p = PLUGIN / 'processing_umep_provider.py'
    s = p.read_text()
    if MARK in s:
        return False
    out = []
    for line in s.splitlines():
        m = re.match(r'^from \.(\w+)\.(\w+) import (\w+)\s*$', line)
        if m and any(k in m.group(2).lower() for k in OPTIONAL):
            out += ['try:', f'    {line.strip()}', f'except Exception:  {MARK}', f'    {m.group(3)} = None']
            continue
        m = re.match(r'^(\s*)self\.addAlgorithm\((\w+)\(\)\)\s*$', line)
        if m:
            out.append(f'{m.group(1)}if {m.group(2)} is not None: self.addAlgorithm({m.group(2)}())')
            continue
        out.append(line)
    p.write_text('\n'.join(out) + '\n')
    return True


# NumPy 2.5 (shipped with QGIS 4) no longer turns a one-element array into a number on assignment; UMEP's sun
# position returns one-element arrays. file -> [(old, new)], each applied once.
SCALARS = {
    'util/SEBESOLWEIGCommonFiles/Solweig_v2015_metdata_noload.py': [
        ('altmax[0, i] = sunmaximum', 'altmax[0, i] = np.ravel(sunmaximum)[0]'),
        ("altitude[0, i] = 90. - sun['zenith']", "altitude[0, i] = np.ravel(90. - sun['zenith'])[0]"),
        ("zen[0, i] = sun['zenith'] * (np.pi/180.)", "zen[0, i] = np.ravel(sun['zenith'] * (np.pi/180.))[0]"),
        ("azimuth[0, i] = sun['azimuth']", "azimuth[0, i] = np.ravel(sun['azimuth'])[0]"),
    ],
    # UMEP bug: the SOLWEIG dialog reads "Activity (W)" from the Weight field, so PET at points of interest used the
    # body weight (kg) as the metabolic rate (W). Read the Activity field, as the label says.
    'processor/solweig_algorithm.py': [
        ("solweig_parameters['PET_settings']['Value']['Activity'] = self.parameterAsDouble(parameters, self.WEIGHT, context)",
         "solweig_parameters['PET_settings']['Value']['Activity'] = self.parameterAsDouble(parameters, self.ACTIVITY, context)"),
    ],
}


def patch_scalars():
    done = []
    for rel, pairs in SCALARS.items():
        p = PLUGIN / rel
        s = p.read_text()
        n = s
        for old, new in pairs:
            if new not in n:
                n = n.replace(old, new)
        if n != s:
            p.write_text(n)
            done.append(rel)
    return done


if __name__ == '__main__':
    print('numpy 2.5 + PET activity fixes:', patch_scalars() or 'already applied')
    print('init patched' if patch_init() else 'init already patched')
    print('provider patched' if patch_provider() else 'provider already patched')
