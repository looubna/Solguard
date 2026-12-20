"""Camera image -> site ground plane (metres): one homography per camera from 4+ ground points.

A worker's ground point is the midpoint of the ankles (or the bottom centre of the box when the feet are hidden).
On the site plane, speeds are in m/s (ISO 8996 / ACSM walking equations need them), distances between hands and
objects are real (Kikuta & Chun 2024 note that pixel distances have no depth), and positions land on the
SOLWEIG heat maps (shared with Agent 2). Site coordinates are the analysis' UTM metres when the ground points are
given as longitude/latitude.
"""
import numpy as np
import cv2


class Ground:
    def __init__(self, image_pts, ground_pts):
        """image_pts: [[u, v], ...] pixels; ground_pts: [[x, y], ...] metres (>= 4 points, not collinear)."""
        self.img = np.asarray(image_pts, np.float64)
        self.gnd = np.asarray(ground_pts, np.float64)
        if len(self.img) < 4 or len(self.img) != len(self.gnd):
            raise ValueError('need at least 4 matching image and ground points')
        self.H, _ = cv2.findHomography(self.img, self.gnd, 0)
        if self.H is None:
            raise ValueError('ground points are degenerate (collinear?)')

    def to_ground(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, np.float64))
        p = np.c_[uv, np.ones(len(uv))] @ self.H.T
        return p[:, :2] / p[:, 2:3]

    def reprojection_error_m(self) -> float:
        return float(np.sqrt(((self.to_ground(self.img) - self.gnd) ** 2).sum(1)).mean())

    def metres_per_pixel(self, uv) -> float:
        """Local scale at an image point (for converting pixel motion to metres near it)."""
        a, b = self.to_ground([uv, [uv[0] + 1, uv[1]]])
        return float(np.linalg.norm(b - a))


def lonlat_to_utm(points_lonlat, crs) -> np.ndarray:
    from pyproj import Transformer
    t = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    return np.array([t.transform(lon, lat) for lon, lat in points_lonlat])


def ground_speed(xy: np.ndarray, t: np.ndarray, smooth_s: float = 1.0) -> np.ndarray:
    """Speed (m/s) of a ground track, smoothed over about smooth_s seconds (foot points jitter frame to frame)."""
    if len(xy) < 2:
        return np.zeros(len(xy))
    dt = np.median(np.diff(t)) or 1 / 15
    k = max(1, int(round(smooth_s / dt)))
    pad = np.pad(xy, ((k, k), (0, 0)), mode='edge')
    sm = np.array([pad[i:i + 2 * k + 1].mean(0) for i in range(len(xy))])
    v = np.gradient(sm, t, axis=0)
    return np.linalg.norm(v, axis=1)
