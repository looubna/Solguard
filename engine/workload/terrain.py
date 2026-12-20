"""Slope where a worker walks, from the site's terrain model (ground heights without buildings or piles).

The analysis keeps the ground model as model/dem.tif (WebODM's DTM, or the ground estimated from the surface model),
in the same projected metres as the camera's ground plane (geometry.Ground with lon/lat calibration points). The slope
of a minute is the height change between where the worker started and ended it, over the distance walked; shorter
than MIN_RUN_M it is not measured (raster noise over a few metres is larger than the slope).
"""
from pathlib import Path

import numpy as np

MIN_RUN_M = 3.0
MAX_ABS_PCT = 40.0  # steeper is not walking on ground (a ramp edge, a pile, a raster artefact)


class Terrain:
    def __init__(self, path: str | Path):
        import rasterio
        self.path = str(path)
        with rasterio.open(self.path) as s:
            self.z = s.read(1, masked=True).filled(np.nan).astype(float)
            self.inv = ~s.transform
            self.crs = s.crs

    def height(self, x: float, y: float) -> float:
        if not (np.isfinite(x) and np.isfinite(y)):
            return np.nan
        c, r = self.inv * (x, y)
        r, c = int(np.floor(r)), int(np.floor(c))
        if 0 <= r < self.z.shape[0] and 0 <= c < self.z.shape[1]:
            v = self.z[r, c]
            return float(v) if np.isfinite(v) else np.nan
        return np.nan

    def slope_pct(self, start_xy, end_xy) -> float | None:
        """Percent grade from start to end (uphill positive); None when too short, off the model, or implausible."""
        if start_xy is None or end_xy is None:
            return None
        d = float(np.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]))
        if not np.isfinite(d) or d < MIN_RUN_M:
            return None
        z0, z1 = self.height(*start_xy), self.height(*end_xy)
        if not (np.isfinite(z0) and np.isfinite(z1)):
            return None
        g = 100.0 * (z1 - z0) / d
        return float(g) if abs(g) <= MAX_ABS_PCT else None


def for_site(model_dir: Path) -> Terrain | None:
    """The site's ground model: dem.tif (ground), else dtm.tif; None when neither exists."""
    for n in ('dem.tif', 'dtm.tif'):
        p = Path(model_dir) / n
        if p.exists():
            return Terrain(p)
    return None
