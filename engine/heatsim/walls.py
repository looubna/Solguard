"""Wall raster from the DSM by Canny edge detection, as in Kim & Ham (2024) Section 3.1 / Fig. 2.

A cell is a wall when it lies on (or next to) a Canny edge of the DSM and stands at least WALL_MIN_M above
its lowest neighbour within about a metre; the wall height is that drop. Used for the wall class of the material
map; SOLWEIG's own wall height/aspect rasters come from UMEP "Wall Height and Aspect" in QGIS.
"""
import numpy as np
from scipy.ndimage import binary_dilation, minimum_filter
from skimage.feature import canny

WALL_MIN_M = 1.0
CANNY_SIGMA_M = 1.0
CANNY_LOW_M, CANNY_HIGH_M = 1.0, 2.0  # Sobel response for a height step (m) over ~1 m, hysteresis thresholds


def wall_mask(dsm: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(is_wall, drop m): Canny edge cells on the high side of a step of at least WALL_MIN_M."""
    dsm = np.nan_to_num(np.asarray(dsm, np.float32))
    win = max(3, int(round(1.0 / cell)) | 1)
    edges = canny(dsm, sigma=max(CANNY_SIGMA_M / cell, 1.0), low_threshold=CANNY_LOW_M * cell, high_threshold=CANNY_HIGH_M * cell)
    drop = dsm - minimum_filter(dsm, size=win, mode='nearest')
    return binary_dilation(edges, iterations=max(1, win // 2)) & (drop >= WALL_MIN_M), drop

