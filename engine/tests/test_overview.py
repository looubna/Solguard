"""Data the Overview page reads that no other route gives: radiant temperature (Tmrt) over the day."""
import json

from chain import site as S
from heatsim import analysis_api as A


def test_tmrt_series_covers_open_ground_inside_the_site_only(tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'ROOT', tmp_path)
    f = S.build(tmp_path / 'ov-site', '2026-07-01', sun_wbgt=31.0, shade_wbgt=27.0, ta=38.0, rh=40.0)
    res = json.loads((f / 'risk' / 'result.json').read_text())
    res['times'] = [h['time'] for h in res['hours']]
    (f / 'risk' / 'result.json').write_text(json.dumps(res))
    ring = S._ring(slice(0, 100), slice(0, 100))
    (f / 'boundary.geojson').write_text(json.dumps({'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [ring]}}))
    out = A.tmrt_series('ov-site')
    assert len(out) == 24 and out[0]['time'] == '00:00'
    assert out[12]['max'] == 65.0                       # sunny ground
    assert 38.0 < out[12]['mean'] < 65.0                 # with the shaded rest area; the building roof is left out
    assert (f / 'risk' / 'tmrt_series.json').exists() and A.tmrt_series('ov-site') == out   # cached
