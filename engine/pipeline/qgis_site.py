"""QGIS step of the pipeline: build the SOLWEIG site model from WebODM outputs and run UMEP SOLWEIG.

Runs inside QGIS's own Python (see pipeline/qgis.py, which launches it):
    <QGIS>/Contents/MacOS/python3.12 qgis_site.py job.json
job.json: {"folder": analysis folder with dsm.tif, dtm.tif, ortho.tif, materials.tif (+ optional buildings.geojson
from CAD/DXF or OpenStreetMap with a "height" field), "boundary": GeoJSON polygon (WGS84), "met": UMEP met file,
"utc": hours, "cell": 1.0, "margin": 40}

Steps (all QGIS / GDAL / UMEP processing algorithms except the small raster algebra, done with numpy in QGIS's Python):
 1. clip DSM / DTM / material map to the boundary + margin, resample to `cell` m (gdal:warpreproject)
 2. split heights with the material map: trees -> vegetation canopy DSM (CDSM), everything else solid -> building DSM
 3. CAD/DXF and OSM buildings burned in with heights (UMEP Spatial Data: DSM Generator), where given
 4. UMEP land cover grid from the material map (1 paved, 2 building, 5 grass, 6 bare soil, 7 water)
 5. UMEP Urban Geometry: Wall Height and Aspect;  UMEP Urban Geometry: Sky View Factor (153 patches, anisotropic)
 6. UMEP Outdoor Thermal Comfort: SOLWEIG -> hourly Tmrt, K↓, K↑, L↑, shadow
 7. a QGIS project (site_model.qgz) with every layer, for inspection in QGIS
"""
import json
import sys
from pathlib import Path

from osgeo import gdal, ogr, osr
from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsLayerTreeGroup, QgsProject, QgsRasterLayer,
                       QgsVectorLayer)

# material ids (heatsim/materials.py CLASSES) -> UMEP land cover classes
MAT_TO_LC = {1: 1, 2: 1, 3: 6, 4: 1, 5: 2, 6: 5, 7: 5, 8: 7, 9: 6, 10: 6, 11: 1, 12: 2}
TREE, SHADECLOTH, RAISED_M = 7, 9, 1.0
TREE_MAX_M, TREE_CAP_M = 15.0, 25.0   # m: a tree object with a median height above 15 m, or any "tree" cell above 25 m, is solid
ABS_K, ABS_L = 0.70, 0.97  # human body absorptivities, as in Kim & Ham (2024) Eq. 2-3


def start_qgis():
    app = QgsApplication([], False)
    app.initQgis()
    import os
    sys.path.append(os.environ.get('QGIS_BUILTIN_PLUGINS', str(Path(QgsApplication.pkgDataPath()) / 'python' / 'plugins')))  # processing
    sys.path.append(os.environ.get('QGIS_USER_PLUGINS', str(Path.home() / 'Library/Application Support/QGIS/QGIS4/profiles/default/python/plugins')))  # UMEP
    import processing  # noqa: F401
    from processing.core.Processing import Processing
    Processing.initialize()
    from processing_umep.processing_umep_provider import ProcessingUMEPProvider  # UMEP for processing (user profile)
    global UMEP_PROVIDER  # keep a Python reference, or the provider is garbage-collected and its algorithms vanish
    UMEP_PROVIDER = ProcessingUMEPProvider()
    QgsApplication.processingRegistry().addProvider(UMEP_PROVIDER)
    return app


def run(alg, params):
    import processing
    print(f'[qgis] {alg}', flush=True)
    return processing.run(alg, params)


def read(path):
    ds = gdal.Open(str(path))
    a = ds.GetRasterBand(1).ReadAsArray().astype('float32')
    nd = ds.GetRasterBand(1).GetNoDataValue()
    if nd is not None:
        a[a == nd] = float('nan')
    return a, ds.GetGeoTransform(), ds.GetProjection()


def write(path, a, gt, proj, dtype=gdal.GDT_Float32, nodata=None):
    drv = gdal.GetDriverByName('GTiff')
    ds = drv.Create(str(path), a.shape[1], a.shape[0], 1, dtype, ['COMPRESS=DEFLATE'])
    ds.SetGeoTransform(gt)
    ds.SetProjection(proj)
    b = ds.GetRasterBand(1)
    if nodata is not None:
        b.SetNoDataValue(nodata)
    b.WriteArray(a)
    ds = None
    return str(path)


def extent_utm(boundary, dsm_path, margin):
    """Boundary bounding box + margin in the DSM's projected CRS: (xmin, ymin, xmax, ymax), wkt."""
    src = gdal.Open(str(dsm_path))
    target = osr.SpatialReference(wkt=src.GetProjection())
    geom = ogr.CreateGeometryFromJson(json.dumps(boundary.get('geometry', boundary)))
    wgs = osr.SpatialReference()
    wgs.ImportFromEPSG(4326)
    wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    geom.Transform(osr.CoordinateTransformation(wgs, target))
    xmin, xmax, ymin, ymax = geom.GetEnvelope()
    return (xmin - margin, ymin - margin, xmax + margin, ymax + margin), src.GetProjection()


# Every SOLWEIG choice, with the values used before Agent 5 (engine/simsettings) existed, so a job without "settings"
# gives the same result as before. Agent 5 sends its choices in job["settings"] (same keys).
DEFAULTS = {
    'TRANS_VEG': 3, 'LEAF_START': 97, 'LEAF_END': 300, 'CONIFER_TREES': False, 'INPUT_THEIGHT': 25.0,
    'ALBEDO_WALLS': 0.20, 'EMIS_WALLS': 0.90, 'ALBEDO_GROUND': 0.15, 'EMIS_GROUND': 0.95, 'LANDCOVER': True,
    'ABS_S': ABS_K, 'ABS_L': ABS_L, 'POSTURE': 0, 'CYL': True, 'ONLYGLOBAL': True, 'ANISO': True, 'WALL_LIMIT': RAISED_M,
}


def settings(job) -> dict:
    s = {**DEFAULTS, **job.get('settings', {})}
    ground = job.get('ground', {})  # older form: {"landcover": false, "albedo": .., "emissivity": ..} (validation runs)
    if 'landcover' in ground:
        s['LANDCOVER'] = bool(ground['landcover'])
    if 'albedo' in ground:
        s['ALBEDO_GROUND'] = float(ground['albedo'])
    if 'emissivity' in ground:
        s['EMIS_GROUND'] = float(ground['emissivity'])
    return s


def write_pois(job, m, dsm_p):
    """Points of interest (rest areas, the weather station, work areas) as a GeoPackage in the model's CRS: SOLWEIG
    writes Tmrt, PET and UTCI for each one (POI_<id>.txt). Returns the path, or None."""
    pois = job.get('pois') or []
    if not pois:
        return None
    ds = gdal.Open(str(dsm_p))
    dst = osr.SpatialReference(wkt=ds.GetProjection()); dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    src = osr.SpatialReference(); src.ImportFromEPSG(4326); src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = osr.CoordinateTransformation(src, dst)
    path = m / 'pois.gpkg'
    if path.exists():
        path.unlink()
    out = ogr.GetDriverByName('GPKG').CreateDataSource(str(path))
    lyr = out.CreateLayer('pois', dst, ogr.wkbPoint)
    lyr.CreateField(ogr.FieldDefn('poi_id', ogr.OFTInteger))
    for p in pois:
        x, y, _ = tr.TransformPoint(float(p['lng']), float(p['lat']))
        ft = ogr.Feature(lyr.GetLayerDefn())
        ft.SetField('poi_id', int(p['id']))
        pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(x, y)
        ft.SetGeometry(pt)
        lyr.CreateFeature(ft)
    out = None
    return path


class _SiteClasses:
    """Stands in for the `json` module inside UMEP's SOLWEIG algorithm: when it loads its property table
    (parametersforsolweig.json), this site's material classes are added, so each material keeps its own albedo,
    emissivity and heating values. The installed plugin files are not changed."""

    def __init__(self, classes):
        self.classes = classes

    def __getattr__(self, k):
        return getattr(json, k)

    def load(self, fh, *a, **kw):
        d = json.load(fh, *a, **kw)
        if str(getattr(fh, 'name', '')).endswith('parametersforsolweig.json') and self.classes:
            for code, c in self.classes.items():
                n = c['name']
                d['Names']['Value'][str(code)] = n
                d['Code']['Value'][n] = int(code)
                d['Albedo']['Effective']['Value'][n] = c['albedo']
                d['Emissivity']['Value'][n] = c['emissivity']
                for k in ('Ts_deg', 'Tstart', 'TmaxLST'):
                    d[k]['Value'][n] = c[k]
        return d


def solweig(job, f, m, bdsm_p, cdsm_p, lc_p, wall_h, wall_a, svf_dir, sol, classes=None):
    """UMEP SOLWEIG for the hours of the met file, into folder `sol` (emptied first: never mix runs). `classes`: the
    land-cover table the land-cover grid was made with (None: UMEP's own codes)."""
    s = settings(job)
    from processing_umep.processor import solweig_algorithm as umep_solweig
    umep_solweig.json = _SiteClasses(classes) if classes else json
    sol.mkdir(exist_ok=True)  # SOLWEIG writes its config file there before creating anything
    for old in sol.glob('*'):
        if old.is_file():
            old.unlink()
    poi = write_pois(job, m, bdsm_p)
    person = job.get('person') or {}
    run('umep:Outdoor Thermal Comfort: SOLWEIG', {
        'INPUT_DSM': str(bdsm_p), 'INPUT_SVF': str(svf_dir / 'svfs.zip'), 'INPUT_HEIGHT': str(wall_h),
        'INPUT_ASPECT': str(wall_a), 'INPUT_CDSM': str(cdsm_p), 'TRANS_VEG': int(round(s['TRANS_VEG'])),
        'LEAF_START': int(s['LEAF_START']), 'LEAF_END': int(s['LEAF_END']), 'CONIFER_TREES': bool(s['CONIFER_TREES']),
        'INPUT_THEIGHT': float(s['INPUT_THEIGHT']), 'USE_LC_BUILD': False,
        **({'INPUT_LC': str(lc_p)} if s['LANDCOVER'] else {}),
        'INPUT_DEM': str(m / 'dem.tif'), 'SAVE_BUILD': False, **({'INPUT_ANISO': str(svf_dir / 'shadowmats.npz')} if s['ANISO'] else {}),
        'ALBEDO_WALLS': float(s['ALBEDO_WALLS']), 'ALBEDO_GROUND': float(s['ALBEDO_GROUND']),
        'EMIS_WALLS': float(s['EMIS_WALLS']), 'EMIS_GROUND': float(s['EMIS_GROUND']),
        'ABS_S': float(s['ABS_S']), 'ABS_L': float(s['ABS_L']),
        'POSTURE': int(s['POSTURE']), 'CYL': bool(s['CYL']), 'INPUTMET': job['met'], 'ONLYGLOBAL': bool(s['ONLYGLOBAL']), 'UTC': float(job['utc']),
        **({'POI_FILE': str(poi), 'POI_FIELD': 'poi_id', 'AGE': float(person.get('age', 35)), 'ACTIVITY': float(person.get('activity', 80)),
            'CLO': float(person.get('clo', 0.6)), 'WEIGHT': float(person.get('weight', 75)), 'HEIGHT': float(person.get('height', 175)),
            'SEX': int(person.get('sex', 0)), 'SENSOR_HEIGHT': float(person.get('windHeight', 10))} if poi else {}),
        'OUTPUT_TMRT': True, 'OUTPUT_KDOWN': True, 'OUTPUT_KUP': True, 'OUTPUT_LDOWN': False, 'OUTPUT_LUP': True,
        'OUTPUT_SH': True, 'OUTPUT_TREEPLANTER': False, 'OUTPUT_DIR': str(sol)})
    (sol / 'settings_used.json').write_text(json.dumps(s))  # what this run used (Agent 5 reads it back)


def main_now(job, out='solweig_now'):
    """SOLWEIG only, on the site model, walls and sky view factor saved by the last full run (they depend on the site,
    not the weather): the live simulation (solweig_now/) and Agent 5's setting trials (job["solweigOnly"] = folder)."""
    f = Path(job['folder'])
    m = f / 'model'
    need = [m / n for n in ('dsm.tif', 'cdsm.tif', 'dem.tif', 'landcover.tif', 'wall_height.tif', 'wall_aspect.tif', 'svf/svfs.zip')]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise RuntimeError(f'No saved site model for a live run (missing {", ".join(missing)}): run the analysis once first.')
    lcj = m / 'landcover_classes.json'   # the table landcover.tif was made with (older runs: UMEP's own codes)
    classes = json.loads(lcj.read_text())['classes'] if lcj.exists() else None
    solweig(job, f, m, m / 'dsm.tif', m / 'cdsm.tif', m / 'landcover.tif', m / 'wall_height.tif', m / 'wall_aspect.tif', m / 'svf', f / out, classes)
    print(json.dumps({'ok': True, 'tmrt': len(list((f / out).glob('Tmrt_*.tif')))}), flush=True)


def main(job_path):
    import numpy as np
    job = json.loads(Path(job_path).read_text())
    if job.get('now'):
        return main_now(job)
    if job.get('solweigOnly'):
        return main_now(job, job['solweigOnly'])
    f = Path(job['folder'])
    m = f / 'model'
    m.mkdir(exist_ok=True)
    cell, margin = float(job.get('cell', 1.0)), float(job.get('margin', 40))
    (xmin, ymin, xmax, ymax), wkt = extent_utm(job['boundary'], f / 'dsm.tif', margin)
    crs = QgsCoordinateReferenceSystem.fromWkt(wkt)
    extent = f'{xmin},{xmax},{ymin},{ymax} [{crs.authid() or "EPSG:4326"}]'

    # 1. clip + resample
    def warp(name, src, method):
        return run('gdal:warpreproject', {'INPUT': str(f / src), 'TARGET_CRS': crs, 'RESAMPLING': method, 'TARGET_RESOLUTION': cell,
                                          'TARGET_EXTENT': extent, 'TARGET_EXTENT_CRS': crs, 'NODATA': -9999,
                                          'DATA_TYPE': 6 if method != 6 else 1, 'OUTPUT': str(m / name)})['OUTPUT']
    dsm_p, dem_p = warp('dsm_raw.tif', 'dsm.tif', 5), warp('dem.tif', 'dtm.tif', 5)  # 5 = average
    mat_p = warp('materials.tif', 'materials.tif', 6)                                 # 6 = mode
    dsm, gt, proj = read(dsm_p)
    dem, _, _ = read(dem_p)
    mat, _, _ = read(mat_p)
    dem = np.where(np.isnan(dem), np.nanmedian(dem), dem)
    dsm = np.where(np.isnan(dsm), dem, dsm)
    nd = np.clip(dsm - dem, 0, None)

    # 2. buildings vs trees (shade cloth is handled as a recommendation input, not ground)
    tall = nd >= RAISED_M
    trees = tall & (mat == TREE)
    # The material map calls anything green and raised a tree (colour only): a green roof, a painted crane or a building
    # edge can be "a tree" 40 m tall. A tree object much taller than a site's trees is made solid (full shade, walls).
    from scipy import ndimage
    lab, n = ndimage.label(trees)
    fake = np.zeros_like(trees)
    if n:
        med = np.asarray(ndimage.median(nd, lab, index=np.arange(1, n + 1)))
        tall_obj = np.concatenate([[False], med > TREE_MAX_M])
        fake = trees & (tall_obj[lab] | (nd > TREE_CAP_M))
        trees = trees & ~fake
    (m / 'tree_check.json').write_text(json.dumps({'treeCells': int(trees.sum()), 'madeSolidCells': int(fake.sum()),
                                                    'rule': f'tree objects with median height > {TREE_MAX_M} m, or any tree cell > {TREE_CAP_M} m'}))
    solid = tall & ~trees & (mat != SHADECLOTH)
    bdsm = np.where(solid, dsm, dem).astype('float32')
    cdsm = np.where(trees, nd, 0).astype('float32')
    # shade sails accepted in the dashboard: a canopy at their height in SOLWEIG's vegetation layer (light transmission
    # TRANS_VEG %, open trunk zone underneath), the usual way to put an elevated shade into SOLWEIG
    for sh in job.get('shades', []):
        src = osr.SpatialReference(); src.ImportFromEPSG(4326); src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        dst = osr.SpatialReference(wkt=proj); dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        x, y, _ = osr.CoordinateTransformation(src, dst).TransformPoint(sh['lng'], sh['lat'])
        half = sh.get('sizeM', 10) / 2
        c0, r0 = int((x - half - gt[0]) / gt[1]), int((y + half - gt[3]) / gt[5])
        c1, r1 = int((x + half - gt[0]) / gt[1]), int((y - half - gt[3]) / gt[5])
        sl = (slice(max(r0, 0), max(r1, 0)), slice(max(c0, 0), max(c1, 0)))
        cdsm[sl] = np.maximum(cdsm[sl], float(sh.get('heightM', 4)))
    write(m / 'dem.tif', dem.astype('float32'), gt, proj)
    bdsm_p = write(m / 'dsm.tif', bdsm, gt, proj)
    cdsm_p = write(m / 'cdsm.tif', cdsm, gt, proj)

    # 3. CAD / OSM buildings with heights (UMEP DSM Generator burns polygons onto the DEM; keep the higher surface)
    if (f / 'buildings.geojson').exists():
        out = run('umep:Spatial Data: DSM Generator', {'INPUT_DEM': str(m / 'dem.tif'), 'INPUT_POLYGONLAYER': str(f / 'buildings.geojson'),
                                                        'INPUT_FIELD': 'height', 'USE_OSM': False, 'BUILDING_LEVEL': 3.1,
                                                        'EXTENT': extent, 'PIXEL_RESOLUTION': cell, 'OUTPUT_DSM': str(m / 'dsm_cad.tif')})
        cad, _, _ = read(out['OUTPUT_DSM'])
        bdsm = np.fmax(bdsm, np.where(np.isnan(cad), bdsm, cad)).astype('float32')
        bdsm_p = write(m / 'dsm.tif', bdsm, gt, proj)

    # 4. UMEP land cover
    table = job.get('landcover')   # this site's materials -> SOLWEIG codes, each with its own values
    to_lc = {int(k): v for k, v in table['byMaterial'].items()} if table else MAT_TO_LC
    fallback = to_lc.get(10, 6)   # no material: as "unknown"
    lc = np.vectorize(lambda v: to_lc.get(int(v), fallback) if v == v else fallback)(mat).astype('float32')
    lc[bdsm - dem >= RAISED_M] = 2
    lc_p = write(m / 'landcover.tif', lc, gt, proj)
    lcj = m / 'landcover_classes.json'
    if table:
        lcj.write_text(json.dumps(table, indent=1))
    else:
        lcj.unlink(missing_ok=True)

    # 5. walls and sky view factor
    st = settings(job)
    walls = run('umep:Urban Geometry: Wall Height and Aspect', {'INPUT': bdsm_p, 'INPUT_LIMIT': float(st['WALL_LIMIT']),
                                                                 'OUTPUT_HEIGHT': str(m / 'wall_height.tif'),
                                                                 'OUTPUT_ASPECT': str(m / 'wall_aspect.tif')})
    svf_dir = m / 'svf'
    # the same light-through-trees value as SOLWEIG (the two must match, UMEP manual), anisotropic shadow maps if used
    run('umep:Urban Geometry: Sky View Factor', {'INPUT_DSM': bdsm_p, 'INPUT_CDSM': cdsm_p, 'TRANS_VEG': int(round(st['TRANS_VEG'])), 'ANISO': bool(st['ANISO']),
                                                  'WALL_SCHEME': False, 'OUTPUT_DIR': str(svf_dir), 'OUTPUT_FILE': str(m / 'svf.tif')})

    # 6. SOLWEIG (not when only the digital twin is being built: the heat simulation is run later, from its settings)
    sol = f / 'solweig'
    if job.get('prepOnly'):
        print(json.dumps({'ok': True, 'tmrt': 0, 'grid': list(bdsm.shape), 'prepOnly': True}), flush=True)
        return
    solweig(job, f, m, bdsm_p, cdsm_p, lc_p, walls['OUTPUT_HEIGHT'], walls['OUTPUT_ASPECT'], svf_dir, sol, table['classes'] if table else None)

    # 7. QGIS project for inspection
    proj_q = QgsProject.instance()
    proj_q.setCrs(crs)
    root = proj_q.layerTreeRoot()
    for name, p in (('Orthophoto (WebODM)', f / 'ortho.tif'), ('DSM: buildings + ground', m / 'dsm.tif'), ('Trees (CDSM)', m / 'cdsm.tif'),
                    ('Land cover (UMEP)', m / 'landcover.tif'), ('Wall height', m / 'wall_height.tif'), ('Sky view factor', m / 'svf.tif')):
        if Path(p).exists():
            proj_q.addMapLayer(QgsRasterLayer(str(p), name))
    if (f / 'boundary.geojson').exists():
        proj_q.addMapLayer(QgsVectorLayer(str(f / 'boundary.geojson'), 'Site boundary', 'ogr'))
    grp: QgsLayerTreeGroup = root.addGroup('SOLWEIG Tmrt by hour')
    for p in sorted(sol.glob('Tmrt_*.tif')):
        lyr = QgsRasterLayer(str(p), p.stem)
        proj_q.addMapLayer(lyr, False)
        grp.addLayer(lyr)
    proj_q.write(str(f / 'site_model.qgz'))
    print(json.dumps({'ok': True, 'tmrt': len(list(sol.glob('Tmrt_*.tif'))), 'grid': list(bdsm.shape)}), flush=True)


if __name__ == '__main__':
    app = start_qgis()
    try:
        main(sys.argv[1])
    finally:
        app.exitQgis()
