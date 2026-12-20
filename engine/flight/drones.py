"""Drones and cameras the planner knows, from the manufacturers' published specifications (checked 14 Nov 2026).

Each entry keeps its source. The camera is described the way DJI publishes it (diagonal field of view + image size),
which gives the ground pixel size (GSD) without the physical focal length; a camera typed in by hand can instead give
the sensor width and focal length.

`apps` says how a mission reaches the drone:
  pilot2   DJI Pilot 2 imports the KMZ file officially ("Import Route"); enterprise drones.
  dji_fly  DJI Fly flies a KMZ only when it replaces a mission file the app made itself. This is not a DJI feature and
           a DJI Fly update can stop it working (Dronelink and Litchi guides).
  mavlink  QGroundControl .plan (PX4 / ArduPilot drones).
  litchi   Litchi CSV.
Every drone can also take the plain KML/GeoJSON of the area and lines.
"""
import math
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Camera:
    width_px: int
    height_px: int
    diag_fov_deg: float | None = None     # as DJI publishes it
    sensor_w_mm: float | None = None      # or the physical sensor width + focal length
    focal_mm: float | None = None
    mechanical: bool = False              # a mechanical (global) shutter: no rolling-shutter smear while moving
    min_interval_s: float = 2.0           # shortest time between two photos

    def half_tan(self) -> tuple[float, float]:
        """tan(half field of view) across the image width and height."""
        if self.sensor_w_mm and self.focal_mm:
            tw = self.sensor_w_mm / (2 * self.focal_mm)
        elif self.diag_fov_deg:
            td = math.tan(math.radians(self.diag_fov_deg) / 2)
            tw = td * self.width_px / math.hypot(self.width_px, self.height_px)
        else:
            raise ValueError('camera needs a diagonal field of view, or a sensor width and a focal length')
        return tw, tw * self.height_px / self.width_px

    def gsd(self, height_m: float) -> float:
        """Ground pixel size (m) looking straight down from height_m."""
        return 2 * height_m * self.half_tan()[0] / self.width_px

    def height_for_gsd(self, gsd_m: float) -> float:
        return gsd_m * self.width_px / (2 * self.half_tan()[0])

    def footprint(self, height_m: float) -> tuple[float, float]:
        """Ground size (m) of one straight-down photo: across the image width, along the image height."""
        tw, th = self.half_tan()
        return 2 * height_m * tw, 2 * height_m * th


@dataclass(frozen=True)
class Drone:
    id: str
    name: str
    maker: str
    camera: Camera
    max_speed: float          # m/s mission cap: normal-mode speed, never above the published maximum
    max_wind: float           # m/s, the published wind resistance
    flight_min: float         # published maximum flight time (no wind, new battery)
    temp_min: float           # operating temperature (°C)
    temp_max: float
    rtk: str                  # 'built-in' | 'optional' | 'no'
    apps: tuple[str, ...]
    dji_enum: tuple[int, int, int] | None = None   # WPML droneEnumValue, droneSubEnumValue, payloadEnumValue
    max_waypoints: int = 99   # per mission file; cautious where the limit is not published
    water: bool = False       # an IP rating against rain
    notes: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    custom: bool = False

    def public(self) -> dict:
        d = asdict(self)
        d['camera']['gsd100'] = round(self.camera.gsd(100) * 100, 2)   # cm at 100 m, for the screen
        return d


DJI_FLY_ENUM = (68, 0, 0)   # what HOT Drone-TM writes in DJI Fly missions it flies on the Mini 4 Pro (drone_flightplan/output/dji.py)

DRONES: dict[str, Drone] = {d.id: d for d in [
    Drone('m3e', 'DJI Mavic 3 Enterprise (M3E)', 'DJI',
          Camera(5280, 3956, diag_fov_deg=84, mechanical=True, min_interval_s=0.7),
          max_speed=15, max_wind=12, flight_min=45, temp_min=-10, temp_max=40, rtk='optional',
          apps=('pilot2',), dji_enum=(77, 0, 66), max_waypoints=65535,
          sources=('https://enterprise.dji.com/mavic-3-enterprise/specs',
                   'https://github.com/dji-sdk/Cloud-API-Doc (WPML common elements: drone 77-0, payload 66)')),
    Drone('m4e', 'DJI Matrice 4E', 'DJI',
          Camera(5280, 3956, diag_fov_deg=84, mechanical=True, min_interval_s=0.5),
          max_speed=15, max_wind=12, flight_min=49, temp_min=-10, temp_max=40, rtk='built-in',
          apps=(), dji_enum=None,
          notes=('dji_codes_unpublished',),
          sources=('https://enterprise.dji.com/matrice-4-series/specs',)),
    Drone('m350p1', 'DJI Matrice 350 RTK + Zenmuse P1 (35 mm)', 'DJI',
          Camera(8192, 5460, diag_fov_deg=63.5, sensor_w_mm=35.9, focal_mm=35, mechanical=True, min_interval_s=0.7),
          max_speed=15, max_wind=12, flight_min=55, temp_min=-20, temp_max=50, rtk='built-in',
          apps=(), dji_enum=None, water=True,
          notes=('flight_time_without_payload', 'dji_codes_unpublished'),
          sources=('https://enterprise.dji.com/matrice-350-rtk/specs', 'https://enterprise.dji.com/zenmuse-p1/specs')),
    Drone('mini4pro', 'DJI Mini 4 Pro', 'DJI',
          Camera(4032, 3024, diag_fov_deg=82.1, mechanical=False, min_interval_s=2),
          max_speed=12, max_wind=10.7, flight_min=34, temp_min=-10, temp_max=40, rtk='no',
          apps=('dji_fly', 'litchi'), dji_enum=DJI_FLY_ENUM,
          notes=('dji_fly_unofficial',),
          sources=('https://www.dji.com/mini-4-pro/specs',)),
    Drone('air3', 'DJI Air 3', 'DJI',
          Camera(4032, 3024, diag_fov_deg=82, mechanical=False, min_interval_s=2),
          max_speed=12, max_wind=12, flight_min=46, temp_min=-10, temp_max=40, rtk='no',
          apps=('dji_fly',), dji_enum=DJI_FLY_ENUM,
          notes=('dji_fly_unofficial', 'dji_fly_untested_model'),
          sources=('https://www.dji.com/air-3/specs', 'https://dronespec.dronedesk.io/dji-air-3')),
]}
# M4E and M350: Pilot 2 needs the drone and camera codes inside the KMZ, and DJI's published WPML tables (Nov 2024)
# list neither the Matrice 4E nor the Zenmuse P1. Until they are confirmed, these two get the KML area (Pilot 2 can
# build its own mapping route from it) and the other files, not a Pilot 2 KMZ.


def custom(name: str, width_px: int, height_px: int, *, diag_fov_deg: float | None = None, sensor_w_mm: float | None = None,
           focal_mm: float | None = None, mechanical: bool = False, min_interval_s: float = 2.0, max_speed: float = 10.0,
           max_wind: float = 10.0, flight_min: float = 25.0, temp_min: float = 0.0, temp_max: float = 40.0,
           apps: tuple[str, ...] = ('mavlink', 'litchi')) -> Drone:
    """A drone typed in by hand. Unknown limits take cautious values, and the checks say which were assumed."""
    cam = Camera(width_px, height_px, diag_fov_deg=diag_fov_deg, sensor_w_mm=sensor_w_mm, focal_mm=focal_mm,
                 mechanical=mechanical, min_interval_s=min_interval_s)
    cam.half_tan()   # refuses a camera with no field of view
    return Drone('custom', name or 'Other drone', '', cam, max_speed=max_speed, max_wind=max_wind, flight_min=flight_min,
                 temp_min=temp_min, temp_max=temp_max, rtk='no', apps=apps, custom=True)


def get(drone_id: str, spec: dict | None = None) -> Drone:
    if drone_id == 'custom':
        if not spec:
            raise ValueError('a custom drone needs its camera')
        return custom(**spec)
    if drone_id not in DRONES:
        raise KeyError(drone_id)
    return DRONES[drone_id]
