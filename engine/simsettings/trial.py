"""Agent 5 trial runs: SOLWEIG only, on a site model that was already built (walls and sky view factor kept), with
other settings, into a side folder. The analysis' own results are never touched."""
import json
import shutil
from pathlib import Path

from pipeline import qgis_runner


def solweig_only(folder: Path, settings: dict, out: str = 'agent5_trial', extra: dict | None = None, log=lambda l: None) -> Path:
    """Run SOLWEIG on `folder`'s saved model with `settings` (qgis_site.DEFAULTS keys); returns the output folder."""
    folder = Path(folder).resolve()
    base = json.loads((folder / 'job.json').read_text())
    job = {'folder': str(folder), 'boundary': base['boundary'], 'met': base['met'], 'utc': base['utc'],
           'settings': settings, 'solweigOnly': out, **(extra or {})}
    qgis_runner.run_site_model(job, log=log, name=f'job_{out}.json')  # one job file per trial: trials may run at once
    return folder / out


def discard(out: Path):
    """Remove a trial's output folder and its job file once its numbers are read: trial maps are never shown, and each
    run is ~50–300 MB (hourly rasters), so keeping them fills the disk."""
    out = Path(out)
    if out.name in ('solweig', 'model') or not out.parent.is_dir():
        return  # never the site's own run or model
    shutil.rmtree(out, ignore_errors=True)
    (out.parent / f'job_{out.name}.json').unlink(missing_ok=True)
