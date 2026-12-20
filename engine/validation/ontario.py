"""Site geometry from Ontario's open LiDAR elevation (Ontario DSM / DTM Lidar-Derived, 0.5 m image services,
Open Government Licence - Ontario) with OpenStreetMap building outlines to tell buildings from trees."""
import hashlib
import io
import json
import urllib.parse
import urllib.request

import httpx
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shp_transform

from heatsim.geo import LC, SiteGrid

from .common import DATA

SERVICE = 'https://ws.geoservices.lrc.gov.on.ca/arcgis5/rest/services/Elevation/{}/ImageServer/exportImage'
OVERPASS = ['https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter',
            'https://overpass.private.coffee/api/interpreter']


def _bounds_3857(g: SiteGrid, pad=5.0):
    inv = Transformer.from_crs(g.crs, 'EPSG:3857', always_xy=True)
    x0, y1 = g.transform.c - pad, g.transform.f + pad
    x1, y0 = x0 + g.cols * g.cell + 2 * pad, y1 - g.rows * g.cell - 2 * pad
    xs, ys = inv.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return min(xs), min(ys), max(xs), max(ys)


def _export(name: str, g: SiteGrid) -> np.ndarray:
    xmin, ymin, xmax, ymax = _bounds_3857(g)
    w, h = int((xmax - xmin) / 0.5), int((ymax - ymin) / 0.5)
    q = {'bbox': f'{xmin},{ymin},{xmax},{ymax}', 'bboxSR': 3857, 'imageSR': 3857, 'size': f'{w},{h}', 'format': 'tiff',
         'pixelType': 'F32', 'noData': -9999, 'interpolation': 'RSP_BilinearInterpolation', 'f': 'image'}
    url = SERVICE.format(name) + '?' + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    out = np.full((g.rows, g.cols), np.nan, np.float32)
    with rasterio.MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
        reproject(rasterio.band(src, 1), out, src_nodata=-9999, dst_transform=g.transform, dst_crs=g.crs,
                  dst_nodata=np.nan, resampling=Resampling.average)
    return out


def osm_buildings(g: SiteGrid) -> list[Polygon]:
    inv = Transformer.from_crs(g.crs, 'EPSG:4326', always_xy=True)
    x0, y1 = g.transform.c, g.transform.f
    lon0, lat0 = inv.transform(x0, y1 - g.rows * g.cell)
    lon1, lat1 = inv.transform(x0 + g.cols * g.cell, y1)
    ql = f'[out:json][timeout:60];way["building"]({lat0},{lon0},{lat1},{lon1});out geom;'
    cache = DATA / 'osm' / f'{hashlib.sha1(ql.encode()).hexdigest()[:12]}.json'
    if cache.exists():
        return _polys(json.loads(cache.read_text()), g)
    for url in OVERPASS * 2:
        try:
            js = httpx.post(url, data={'data': ql}, timeout=90, headers={'User-Agent': 'site-heat-dashboard validation'}).json()
            break
        except Exception as e:  # next mirror
            last = e
    else:
        raise RuntimeError(f'OpenStreetMap servers unavailable: {last}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(js))
    return _polys(js, g)


def _polys(js: dict, g: SiteGrid) -> list[Polygon]:
    fwd = Transformer.from_crs('EPSG:4326', g.crs, always_xy=True)
    polys = []
    for el in js.get('elements', []):
        ring = [(p['lon'], p['lat']) for p in el.get('geometry', [])]
        if len(ring) >= 4:
            polys.append(shp_transform(lambda x, y, z=None: fwd.transform(x, y), Polygon(ring)))
    return polys


def apply(g: SiteGrid, grass: np.ndarray | None = None) -> dict:
    """DSM (buildings), CDSM (canopy), obstacle and land cover onto the grid."""
    dsm, dtm = _export('Ontario_DSM_LidarDerived', g), _export('Ontario_DTM_LidarDerived', g)
    nd = np.clip(np.nan_to_num(dsm - dtm), 0, None)
    polys = osm_buildings(g)
    bmask = rasterize([(mapping(p), 1) for p in polys], (g.rows, g.cols), transform=g.transform, fill=0, dtype='uint8').astype(bool)
    bld = np.where(bmask & (nd >= 1.0), nd, 0)
    veg = np.where(~bmask & (nd >= 1.5), nd, 0)
    g.dsm, g.cdsm = bld.astype(np.float32), veg.astype(np.float32)
    g.obstacle = (g.dsm >= 1.0).astype(np.uint8)
    lc = np.full((g.rows, g.cols), LC['concrete'], np.int32)
    if grass is not None:
        lc[grass] = LC['grass']
    lc[g.obstacle == 1] = LC['building']
    g.land_cover = lc
    g.sources['geometry'] = ['Ontario DSM/DTM (LiDAR-derived)', 'OpenStreetMap buildings']
    return {'buildings': len(polys), 'buildingCells': int(bld.astype(bool).sum()), 'canopyCells': int(veg.astype(bool).sum()),
            'maxBuildingM': round(float(bld.max()), 1), 'maxCanopyM': round(float(veg.max()), 1)}


def esri_green(g: SiteGrid, exg_min: float = 0.04) -> np.ndarray:
    """Vegetated ground from Esri World Imagery (RGB excess green), for lawn vs paving where no near-infrared image exists."""
    xmin, ymin, xmax, ymax = _bounds_3857(g)
    w, h = int((xmax - xmin) / 1.0), int((ymax - ymin) / 1.0)
    url = ('https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?'
           f'bbox={xmin},{ymin},{xmax},{ymax}&bboxSR=3857&imageSR=3857&size={w},{h}&format=png&f=image')
    from PIL import Image
    with urllib.request.urlopen(url, timeout=120) as r:
        rgb = np.asarray(Image.open(io.BytesIO(r.read())).convert('RGB')).astype(np.float32)
    tr = rasterio.transform.from_bounds(xmin, ymin, xmax, ymax, rgb.shape[1], rgb.shape[0])
    s = rgb.sum(2)
    exg = np.where(s > 0, (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / np.maximum(s, 1), 0).astype(np.float32)
    out = np.full((g.rows, g.cols), np.nan, np.float32)
    reproject(exg, out, src_transform=tr, src_crs='EPSG:3857', dst_transform=g.transform, dst_crs=g.crs,
              dst_nodata=np.nan, resampling=Resampling.average)
    return np.nan_to_num(out) > exg_min
