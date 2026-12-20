"""Launch the QGIS step (pipeline/qgis_site.py) in QGIS's own Python, headless.

QGIS comes from the conda-forge environment `qgis-umep` (QGIS 4.2 with NumPy 2.2, which UMEP's SOLWEIG supports; the
signed macOS QGIS app ships NumPy 2.5, which UMEP's SOLWEIG does not run on). Override with QGIS_ENV and QGIS_USER_PLUGINS
(the Docker image sets both; see docker/engine/Dockerfile).
"""
import fcntl
import json
import os
import subprocess
import threading
from pathlib import Path

QGIS_ENV = Path(os.environ.get('QGIS_ENV', Path.home() / 'micromamba/envs/qgis-umep'))
SCRIPT = Path(__file__).with_name('qgis_site.py')
LOCK = Path(os.environ.get('SOLWEIG_LOCK', Path.home() / '.cache' / 'site-heat-dashboard' / 'solweig.lock'))
_slot_lock = threading.Lock()
USER_PLUGINS = Path(os.environ.get('QGIS_USER_PLUGINS', Path.home() / 'Library/Application Support/QGIS/QGIS4/profiles/default/python/plugins'))


def env() -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'VIRTUAL_ENV', 'CONDA'))}
    e.update(QT_QPA_PLATFORM='offscreen', QGIS_PREFIX_PATH=str(QGIS_ENV), PROJ_DATA=str(QGIS_ENV / 'share/proj'),
             GDAL_DATA=str(QGIS_ENV / 'share/gdal'), QGIS_BUILTIN_PLUGINS=str(QGIS_ENV / 'share/qgis/python/plugins'),
             QGIS_USER_PLUGINS=str(USER_PLUGINS), PATH=f"{QGIS_ENV / 'bin'}:{os.environ.get('PATH', '')}",
             PYTHONPATH=f"{QGIS_ENV / 'share/qgis/python'}:{QGIS_ENV / 'share/qgis/python/plugins'}",  # as conda's qgis-activate.sh
             QT_PLUGIN_PATH=str(QGIS_ENV / 'plugins'))
    return e


SLOTS = int(os.environ.get('SOLWEIG_SLOTS', '2'))  # SOLWEIG runs at once on this machine (1 per container in the cloud)
SLOT_DIR = Path(os.environ.get('SOLWEIG_SLOT_DIR', LOCK.parent / 'umep-slots'))


def _slot_plugins(i: int) -> Path:
    """Plugins folder for slot i. UMEP SOLWEIG unpacks the sky view factor files into a temp folder inside its own
    plugin folder, so two runs from one plugin folder overwrite each other's grids. Slot 0 is the installed plugin;
    other slots get their own copy (kept in step with the installed one, patches included)."""
    if i == 0:
        return USER_PLUGINS
    src = USER_PLUGINS / 'processing_umep'
    dst = SLOT_DIR / f'slot{i}' / 'processing_umep'
    stamp = str(max((p.stat().st_mtime for p in src.rglob('*.py')), default=0))
    current = (dst / '.stamp').read_text() if (dst / '.stamp').exists() else None
    if current != stamp:
        import shutil
        tmp = dst.with_name('.processing_umep.tmp')
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp, ignore=shutil.ignore_patterns('temp', '__pycache__'))
        (tmp / '.stamp').write_text(stamp)
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)
    return dst.parent


def run_site_model(job: dict, log=lambda line: None, name: str = 'job.json') -> dict:
    """Write the job file (job.json, or `name` for side runs such as Agent 5's trials) in the analysis folder and run the
    QGIS script in a free SOLWEIG slot (waiting for one if all are busy); returns its final JSON line."""
    py = QGIS_ENV / 'bin/python3.12'
    if not py.exists():
        raise RuntimeError(f'QGIS environment not found at {QGIS_ENV} (see docs: conda create -n qgis-umep -c conda-forge qgis "numpy<2.3").')
    jp = Path(job['folder']) / name
    if 'landcover' not in job:   # this site's material table for SOLWEIG (heatsim/materials.solweig_classes)
        from heatsim import materials
        mj = Path(job['folder']) / 'materials.json'
        shares = json.loads(mj.read_text()).get('shares') if mj.exists() else None
        job = {**job, 'landcover': materials.solweig_classes(shares)}
    jp.write_text(json.dumps(job))
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    locks = [open(LOCK if i == 0 else LOCK.with_name(f'{LOCK.stem}.{i}{LOCK.suffix}'), 'w') for i in range(max(1, SLOTS))]
    try:
        while True:
            for i, lk in enumerate(locks):
                try:
                    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                with _slot_lock:
                    plugins = _slot_plugins(i)
                return _run(py, jp, log, plugins)
            log('[qgis] waiting for a free SOLWEIG slot')
            fcntl.flock(locks[0], fcntl.LOCK_EX)  # all busy: queue on slot 0
            fcntl.flock(locks[0], fcntl.LOCK_UN)
    finally:
        for lk in locks:
            lk.close()  # releases the slot


def _busy(lk) -> bool:
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lk, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True


def _run(py: Path, jp: Path, log, plugins: Path = USER_PLUGINS) -> dict:
    p = subprocess.Popen([str(py), str(SCRIPT), str(jp)], env={**env(), 'QGIS_USER_PLUGINS': str(plugins)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last, tail = None, []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-40:]
        if line.startswith('[qgis]') or line.startswith('{'):
            log(line)
        if line.startswith('{'):
            last = line
    if p.wait() != 0 or not last:
        raise RuntimeError('QGIS step failed:\n' + '\n'.join(tail))
    return json.loads(last)
