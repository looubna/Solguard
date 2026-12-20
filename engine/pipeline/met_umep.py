"""Hourly weather -> UMEP meteorological text file (the forcing file UMEP SOLWEIG reads).

Columns as in UMEP's met files: iy id it imin Q* QH QE Qs Qf Wind RH Td press rain Kdn snow ldown fcld wuh xsmd lai_hr
Kdiff Kdir Wd, -999 where unknown. Td is air temperature (°C), press in kPa, Kdn global horizontal radiation (W/m²).
A row labelled hh:00 is the mean of the hour ending then (UMEP convention).
"""
import datetime as dt
from pathlib import Path

HEADER = ('%iy  id  it imin   Q*      QH      QE      Qs      Qf    Wind    RH     Td     press   rain    Kdn    snow    '
          'ldown   fcld    wuh     xsmd    lai_hr  Kdiff   Kdir    Wd')


def write(hours: list[dict], path: Path) -> Path:
    """hours: [{'time': 'YYYY-MM-DDTHH:MM', 'ta', 'rh', 'ghi', 'ws', 'pressure' (hPa), optional 'dif'/'dni': measured
    diffuse horizontal and direct radiation (W/m²) -> Kdiff/Kdir, so SOLWEIG need not estimate them from GHI}]."""
    lines = [HEADER]
    for h in hours:
        t = dt.datetime.fromisoformat(h['time'])
        vals = [t.year, t.timetuple().tm_yday, t.hour, t.minute, -999, -999, -999, -999, -999,
                max(float(h['ws']), 0.1), float(h['rh']), float(h['ta']), float(h.get('pressure') or 1013.25) / 10,
                -999, max(float(h['ghi']), 0.0), -999, -999, -999, -999, -999, -999,
                max(float(h['dif']), 0.0) if h.get('dif') is not None else -999, max(float(h['dni']), 0.0) if h.get('dni') is not None else -999, -999]
        lines.append(' '.join(f'{v:d}' if isinstance(v, int) else f'{v:.2f}' for v in vals))
    path.write_text('\n'.join(lines) + '\n')
    return path
