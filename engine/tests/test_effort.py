"""Effort (M, W) from the camera, pose model and wristband IMU (workload/effort.py, workload/terrain.py)."""
import numpy as np
import pytest

from workload import effort as E

WALK_IT = {'speed_mps': 1.3, 'motion_energy': 0.2, 'repetition_per_min': 0, 'trunk_flexion_pct': 5}


def gait(speed_hz=0.9):
    t = np.arange(600) / 10
    hip = 20 + 15 * np.sin(2 * np.pi * speed_hz * t)
    knee = 25 + 25 * np.clip(np.sin(2 * np.pi * speed_hz * t), 0, None)
    return E.gait_features(hip, knee)


def test_formulas():
    assert E.pandolf(75, 0, 1.25, 0) == pytest.approx(288.3, abs=0.1)
    assert E.pandolf(75, 0, 1.25, -5) == E.pandolf(75, 0, 1.25, 0)  # downhill counts as level
    # Garg worked example (effort-tests-and-benchmark.md, section 8): 219 W without load, 283 W with 10 kg
    assert E.garg_lift(75, 6, 0.10, 0.80) == pytest.approx(219, abs=1)
    assert E.garg_lift(75, 6, 0.10, 0.80, load=10) == pytest.approx(283, abs=1)


def test_gait_features_need_enough_frames():
    assert E.gait_features(np.full(5, 10.0), np.full(5, 10.0)) is None
    g = gait()
    assert set(E.GAIT) <= set(g) and 50 < g['cadence'] < 60  # 0.9 Hz -> 54 cycles/min


def test_hierarchy_side_on_and_slope():
    body = {'mass': 75, 'height': 1.75}
    side = E.minute({'walk': 1.0}, WALK_IT, body, gait(), 0.0, side_on=0.3, pose_conf=0.8)
    front = E.minute({'walk': 1.0}, WALK_IT, body, gait(), 0.0, side_on=0.9, pose_conf=0.8)
    assert side['method'] == 'pose_speed_model' and front['method'] == 'pandolf'
    up = E.minute({'walk': 1.0}, WALK_IT, body, gait(), 5.0, side_on=0.3, pose_conf=0.8)
    assert up['metabolic_w'] - side['metabolic_w'] == pytest.approx(75 * 0.35 * 1.3 * 5, abs=1)
    nos = E.minute({'walk': 1.0}, WALK_IT, body, None, None)
    assert 'slope unknown (level assumed)' in nos['notes']


def test_no_assumed_load_and_mix():
    body = {'mass': 75}
    carry = E.minute({'carry': 1.0}, WALK_IT, body, None, 0.0)
    assert carry['method'] == 'pandolf' and 'load not known (load term not used)' in carry['notes']
    assert carry['metabolic_w'] == round(E.pandolf(75, 0, 1.3, 0))
    lift = E.minute({'lift_lower': 0.7, 'walk': 0.3}, {**WALK_IT, 'repetition_per_min': 6, 'lift_h1_m': 0.1, 'lift_h2_m': 0.8}, body)
    assert lift['method'] == 'garg' and lift['methods'] == {'garg': 0.7, 'pandolf': 0.3}
    tool = E.minute({'hand_tool': 1.0}, WALK_IT, body)
    assert tool['method'] == 'activity_table' and 2.5 * 1.163 * 75 <= tool['metabolic_w'] <= 6.3 * 1.163 * 75
    assert 'body mass 70 kg (not registered)' in E.minute({'idle': 1.0}, {}, {})['notes']


def test_implausible_speed_not_used():
    r = E.minute({'walk': 1.0}, {**WALK_IT, 'speed_mps': 8.1}, {'mass': 70})
    assert r['method'] == 'activity_table' and any('not plausible' in n for n in r['notes']) and r['metabolic_w'] < 500


def test_lift_heights_from_body_heights():
    e_in = {'lift_h1_bh': 0.06, 'lift_h2_bh': 0.46}
    r = E.from_inputs({'lift_lower': 1.0}, {'repetition_per_min': 6}, e_in, {'mass': 75, 'height': 1.75})
    assert r['metabolic_w'] == round(E.garg_lift(75, 6, 0.06 * 1.75, 0.46 * 1.75))


def test_wrist_needs_all_movement_columns():
    full = {'enmo': 0.02, 'mag_sd': 0.03, 'mag_p10': 0.97, 'mag_p90': 1.04, 'sd_x': 0.02, 'sd_y': 0.02, 'sd_z': 0.02,
            'cadence': 0.0, 'cadence_power': 0.0}
    r = E.wrist_minute(full, {'mass': 70})
    assert r['method'] == 'wrist_model' and 40 < r['metabolic_w'] < 250
    assert E.wrist_minute({**full, 'sd_z': None}, {'mass': 70}) is None


def test_models_have_cards_with_tested_error():
    ps, wr = E.model_card('pose_speed'), E.model_card('wrist')
    assert ps['inputs'] == E.POSE_SPEED_INPUTS and ps['mape_pct'] < 12 and ps['licence'] == 'MIT use agreement'
    assert wr['inputs'] == E.WRIST_INPUTS and wr['licence'] == 'CC BY 4.0'


def test_terrain_slope(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from workload.terrain import Terrain
    z = np.tile(np.arange(100, dtype='float32') * 0.05, (100, 1))  # rises 5 cm per metre eastwards: 5 %
    p = tmp_path / 'dem.tif'
    with rasterio.open(p, 'w', driver='GTiff', width=100, height=100, count=1, dtype='float32', crs='EPSG:32631',
                       transform=from_origin(500000, 4000100, 1, 1)) as dst:
        dst.write(z, 1)
    t = Terrain(p)
    assert t.slope_pct((500010.5, 4000050), (500030.5, 4000050)) == pytest.approx(5.0, abs=0.01)
    assert t.slope_pct((500030.5, 4000050), (500010.5, 4000050)) == pytest.approx(-5.0, abs=0.01)
    assert t.slope_pct((500010.5, 4000050), (500011.5, 4000050)) is None  # under 3 m: not measured
    assert t.slope_pct((400000, 4000050), (400020, 4000050)) is None       # off the model
    assert t.slope_pct((float('nan'), 4000050), (500030.5, 4000050)) is None  # position not known


def test_class_from_watts():
    from workload.workload import class_from_watts
    assert [class_from_watts(w) for w in (100, 211, 300, 420, 600)] == ['rest', 'light', 'moderate', 'heavy', 'very_heavy']


def test_poor_view_drops_pose_and_widens_range():
    """Camera view confidence below 0.3: no pose-based input (lift heights), same activity table, error x1.5, flagged."""
    from workload import effort as EF
    probs, it, body = {'lift_lower': 1.0}, {'repetition_per_min': 6, 'lift_h1_m': 0.2, 'lift_h2_m': 0.9}, {'mass': 80}
    good = EF.minute(probs, it, body, view_conf=0.8)
    poor = EF.minute(probs, it, body, view_conf=0.1)
    assert good['method'] == 'garg' and not good['poor_view']
    assert poor['method'] == 'activity_table' and poor['poor_view']
    table = EF.minute(probs, {'repetition_per_min': 6}, body)
    assert poor['metabolic_w'] == table['metabolic_w']
    assert poor['sd_w'] == round(table['sd_w'] * EF.POOR_VIEW_SD_X, 0) or abs(poor['sd_w'] - table['sd_w'] * EF.POOR_VIEW_SD_X) <= 1
    assert any('poor camera view' in n for n in poor['notes'])
    # older messages carry the view confidence only in their quality block
    msg = {'activity': {'probs': probs}, 'intensity': {'repetition_per_min': 6}, 'quality': {'confidence': 0.1},
           'effort': {'inputs': {'lift_h1_bh': 0.1, 'lift_h2_bh': 0.5}}}
    assert EF.from_message(msg, body)['poor_view']
